//! Tool calls and stop strings in generated text. Rank 0 only: this is the server's text path,
//! it sees sampled tokens after the step and never touches a collective.
//!
//! Inkling 2's assistant turn is a list of blocks, each closed by `<|end_message|>` (format from
//! the GGUF chat template, matching llama.cpp `common/parsers/inkling.cpp`):
//!
//! ```text
//! <|message_model|><|content_thinking|>REASONING<|end_message|>
//! <|message_model|><|content_text|>ANSWER<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
//! <|content_model_end_sampling|>            (EOS)
//! ```
//!
//! Tool calls are the last blocks of a turn; several in a row are parallel calls. `NAME` after the
//! header is plain text, every marker is one special token.

use serde_json::Value;

pub const MESSAGE_MODEL: u32 = 200001;
pub const CONTENT_TEXT: u32 = 200004;
pub const CONTENT_THINKING: u32 = 200008;
pub const END_MESSAGE: u32 = 200010;
pub const INVOKE_TOOL_JSON: u32 = 200049;
/// Declared in the vocabulary but never rendered by the template; treated like the JSON form
/// (a body that is not a JSON call comes back as text).
pub const INVOKE_TOOL_TEXT: u32 = 200057;

/// Longest tool name kept from a header. A longer header is not a tool call.
const MAX_HEADER: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The call's `args` object as a compact JSON string (OpenAI `function.arguments`).
    pub arguments: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Out {
    Reasoning(String),
    Content(String),
    Call(ToolCall),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Thinking,
    Text,
    /// Between blocks, or after a marker the client does not see. Text here is dropped.
    Hidden,
    /// After `<|message_model|>` with tool parsing on: collects a possible tool name.
    Header,
    /// Inside `<|content_invoke_tool_json|>` ... `<|end_message|>`.
    ToolJson,
}

/// What a request allows for tool-call blocks.
#[derive(Clone, Debug, PartialEq)]
pub enum Tools {
    /// No tools in the request: tool blocks stay hidden, exactly as before tool support.
    Off,
    /// Parse calls to these declared functions.
    Parse(Vec<String>),
    /// `tool_choice: "none"`: a tool block the model emits anyway comes back as text.
    AsText,
}

/// Holds back answer text that might be the start of a stop string, and cuts at the first one.
/// Holds back only the longest suffix that is a proper prefix of some stop string.
#[derive(Default)]
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
    pub stopped: bool,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> StopFilter {
        StopFilter { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: String::new(), stopped: false }
    }

    /// Text that is safe to emit now. Empty after a stop string was seen.
    pub fn push(&mut self, piece: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }
        self.held.push_str(piece);
        // Text already emitted had no complete match and no possible start outside `held`, so a
        // search of `held` finds the earliest stop string in the whole answer.
        if let Some(pos) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            let out = self.held[..pos].to_string();
            self.held.clear();
            self.stopped = true;
            return out;
        }
        let cut = self.held.len() - self.partial_suffix();
        let out = self.held[..cut].to_string();
        self.held.drain(..cut);
        out
    }

    /// Bytes at the end of `held` that some stop string starts with (char boundary).
    fn partial_suffix(&self) -> usize {
        let h = self.held.as_bytes();
        let mut best = 0;
        for s in &self.stops {
            let max = (s.len() - 1).min(h.len());
            for k in (best + 1..=max).rev() {
                let start = h.len() - k;
                if self.held.is_char_boundary(start) && s.as_bytes().starts_with(&h[start..]) {
                    best = k;
                    break;
                }
            }
        }
        best
    }

    /// End of generation: what was held back did not become a stop string.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// Streaming parser of one job's sampled tokens. Feed every token through [`OutParser::special`]
/// (special tokens) or [`OutParser::text`] (decoded text), in order, then [`OutParser::finish`].
pub struct OutParser {
    mode: Mode,
    tools: Tools,
    /// Stop after the first complete tool call (`parallel_tool_calls: false`).
    single_call: bool,
    header: String,
    name: String,
    body: String,
    n_calls: usize,
    id_prefix: String,
    stop: StopFilter,
    /// Generation should end now (stop string, or the single allowed call is complete).
    done: bool,
    /// w26 `--tool-undeclared`: a well-formed call to a name the request did not declare is
    /// returned as a tool call too (the name exactly as the model wrote it), not as text.
    undeclared: bool,
}

impl OutParser {
    /// `chat` starts hidden until the model opens a block; a raw completion starts in text.
    pub fn new(chat: bool, tools: Tools, single_call: bool, stops: Vec<String>, id_prefix: String) -> OutParser {
        OutParser {
            mode: if chat { Mode::Hidden } else { Mode::Text },
            tools,
            single_call,
            header: String::new(),
            name: String::new(),
            body: String::new(),
            n_calls: 0,
            id_prefix,
            stop: StopFilter::new(stops),
            done: false,
            undeclared: false,
        }
    }

    /// Return well-formed calls to undeclared tool names as calls (`--tool-undeclared on`).
    /// Only with tool parsing on (the request declared tools and did not say `none`).
    pub fn allow_undeclared(&mut self) {
        self.undeclared = true;
    }

    /// Start inside a call whose opening the prompt already holds (named `tool_choice`).
    pub fn forced(&mut self, name: &str) {
        self.mode = Mode::ToolJson;
        self.name = name.to_string();
        self.body.clear();
    }

    /// The job should finish now (`finish_reason` stop / tool_calls).
    pub fn done(&self) -> bool {
        self.done
    }

    /// Inside a reasoning block (`<|content_thinking|>` .. `<|end_message|>`): what the server
    /// counts as `completion_tokens_details.reasoning_tokens`.
    pub fn in_reasoning(&self) -> bool {
        self.mode == Mode::Thinking
    }

    /// Whether decoded text is used in the current mode. The server skips the UTF-8 assembly of
    /// hidden tokens, as it always did, so plain output does not change.
    pub fn wants_text(&self) -> bool {
        self.mode != Mode::Hidden && !self.done
    }

    fn parsing(&self) -> bool {
        self.tools != Tools::Off
    }

    pub fn special(&mut self, tok: u32, out: &mut Vec<Out>) {
        if self.done {
            return;
        }
        if self.mode == Mode::ToolJson {
            // Any marker ends the call body; END_MESSAGE is the normal close.
            self.close_call(out);
            if self.done {
                return;
            }
        }
        if self.n_calls > 0 && matches!(tok, CONTENT_TEXT | CONTENT_THINKING) {
            // Tool calls are the last blocks of a turn (llama.cpp's grammar enforces it). A text
            // or reasoning block after a call is off-format: end the turn with the calls made.
            self.done = true;
            return;
        }
        match tok {
            CONTENT_TEXT => self.mode = Mode::Text,
            CONTENT_THINKING => self.mode = Mode::Thinking,
            MESSAGE_MODEL if self.parsing() => {
                self.mode = Mode::Header;
                self.header.clear();
            }
            END_MESSAGE | MESSAGE_MODEL => self.mode = Mode::Hidden,
            INVOKE_TOOL_JSON | INVOKE_TOOL_TEXT if self.parsing() => {
                self.name = if self.mode == Mode::Header { self.header.trim().to_string() } else { String::new() };
                self.body.clear();
                self.mode = Mode::ToolJson;
            }
            _ => {}
        }
    }

    pub fn text(&mut self, piece: &str, out: &mut Vec<Out>) {
        if self.done {
            return;
        }
        match self.mode {
            Mode::Thinking => out.push(Out::Reasoning(piece.to_string())),
            Mode::Text => self.content(piece, out),
            Mode::Hidden => {}
            Mode::Header => {
                self.header.push_str(piece);
                if self.header.len() > MAX_HEADER {
                    self.mode = Mode::Hidden;
                }
            }
            Mode::ToolJson => self.body.push_str(piece),
        }
    }

    /// End of generation (EOS, length, stop): close an open call, release held-back text.
    pub fn finish(&mut self, out: &mut Vec<Out>) {
        if self.mode == Mode::ToolJson && !self.done {
            self.close_call(out);
        }
        self.mode = Mode::Hidden;
        let rest = self.stop.flush();
        if !rest.is_empty() {
            out.push(Out::Content(rest));
        }
    }

    fn content(&mut self, piece: &str, out: &mut Vec<Out>) {
        let s = self.stop.push(piece);
        if !s.is_empty() {
            out.push(Out::Content(s));
        }
        if self.stop.stopped {
            self.done = true;
        }
    }

    fn close_call(&mut self, out: &mut Vec<Out>) {
        self.mode = Mode::Hidden;
        let body = std::mem::take(&mut self.body);
        let name = std::mem::take(&mut self.name);
        let parsed = match &self.tools {
            Tools::Parse(declared) => parse_call(&name, &body, declared).or_else(|| if self.undeclared { parse_call_any(&name, &body) } else { None }),
            _ => None,
        };
        match parsed {
            Some((name, arguments)) => {
                let id = format!("{}_{}", self.id_prefix, self.n_calls);
                self.n_calls += 1;
                out.push(Out::Call(ToolCall { id, name, arguments }));
                if self.single_call {
                    self.done = true;
                }
            }
            // Malformed, undeclared, or calls not allowed: the client gets the raw body as text.
            None => {
                if !body.trim().is_empty() {
                    self.content(&body, out);
                }
            }
        }
    }
}

/// `{"name":"NAME","args":{...}}` -> (name, compact args JSON). The header name and the JSON name
/// must agree when both are present, and the name must be a declared tool.
pub fn parse_call(header: &str, body: &str, declared: &[String]) -> Option<(String, String)> {
    parse_call_with(header, body, Some(declared))
}

/// [`parse_call`] for any tool name (w26 `--tool-undeclared`). The name must still look like a
/// function name (OpenAI's `^[a-zA-Z0-9_-]{1,64}$`, plus `.`), so a client gets nothing it could
/// not have declared.
pub fn parse_call_any(header: &str, body: &str) -> Option<(String, String)> {
    let (name, args) = parse_call_with(header, body, None)?;
    let ok = !name.is_empty() && name.len() <= 64 && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
    ok.then_some((name, args))
}

fn parse_call_with(header: &str, body: &str, declared: Option<&[String]>) -> Option<(String, String)> {
    let v: Value = serde_json::from_str(body.trim()).ok()?;
    let obj = v.as_object()?;
    let json_name = match obj.get("name") {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(_) => return None,
        None => None,
    };
    let name = match (header.is_empty(), json_name) {
        (false, Some(j)) if j != header => return None,
        (_, Some(j)) => j.to_string(),
        (false, None) => header.to_string(),
        (true, None) => return None,
    };
    if declared.is_some_and(|d| !d.iter().any(|d| *d == name)) {
        return None;
    }
    let args = match obj.get("args").or_else(|| obj.get("arguments")) {
        None | Some(Value::Null) => Value::Object(Default::default()),
        Some(a @ Value::Object(_)) => a.clone(),
        Some(_) => return None,
    };
    Some((name, args.to_string()))
}

/// OpenAI `tool_choice` mapped onto what the template and this server can honour.
#[derive(Clone, Debug, PartialEq)]
pub enum Choice {
    Auto,
    None,
    /// Forced: the prompt ends with this call's opening, the model writes the arguments.
    Named(String),
}

/// Map `tool_choice` against the declared tool names. Errors are client errors (HTTP 400).
pub fn tool_choice(v: Option<&Value>, names: &[String]) -> Result<Choice, String> {
    let named = |n: &str| -> Result<Choice, String> {
        if names.iter().any(|d| d == n) {
            Ok(Choice::Named(n.to_string()))
        } else {
            Err(format!("tool_choice names \"{n}\", which is not in tools"))
        }
    };
    match v {
        None | Some(Value::Null) => Ok(Choice::Auto),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(Choice::Auto),
            "none" => Ok(Choice::None),
            "required" | "any" => {
                if names.len() == 1 {
                    named(&names[0])
                } else if names.is_empty() {
                    Err("tool_choice \"required\" needs tools".into())
                } else {
                    // No constrained decoding here: with several tools nothing can make the model
                    // pick one. Saying so beats silently treating it as "auto".
                    Err("tool_choice \"required\" is supported only with exactly one tool (this server has no constrained decoding); name the tool or use \"auto\"".into())
                }
            }
            other => Err(format!("unsupported tool_choice \"{other}\"")),
        },
        Some(Value::Object(o)) => {
            let n = o.get("function").and_then(|f| f.get("name")).or_else(|| o.get("name")).and_then(|n| n.as_str());
            match n {
                Some(n) => named(n),
                None => Err("tool_choice object needs function.name".into()),
            }
        }
        Some(_) => Err("tool_choice must be a string or an object".into()),
    }
}

/// Declared function names from an OpenAI `tools` array (`{type, function: {name, ...}}`, or a
/// bare `{name, ...}`, which the template also accepts).
pub fn tool_names(tools: &Value) -> Result<Vec<String>, String> {
    let arr = tools.as_array().ok_or("tools must be an array")?;
    let mut names = Vec::with_capacity(arr.len());
    for (i, t) in arr.iter().enumerate() {
        let f = t.get("function").unwrap_or(t);
        match f.get("name").and_then(|n| n.as_str()) {
            Some(n) if !n.is_empty() => names.push(n.to_string()),
            _ => return Err(format!("tools[{i}] has no function name")),
        }
    }
    Ok(names)
}

/// The prompt suffix that opens a forced call, as the template renders an assistant tool call.
/// It ends at the special token, so the model writes the whole JSON body from a clean token
/// boundary (ending inside the JSON would split a BPE merge the model never sees there); the
/// parser then requires the JSON name to match.
pub fn forced_opening(name: &str) -> String {
    format!("<|message_model|>{name}<|content_invoke_tool_json|>")
}

/// `stop`: a string or an array of strings. Empty strings are ignored.
pub fn stop_strings(v: Option<&Value>) -> Result<Vec<String>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(if s.is_empty() { Vec::new() } else { vec![s.clone()] }),
        Some(Value::Array(a)) => {
            let mut out = Vec::new();
            for x in a {
                match x.as_str() {
                    Some(s) if !s.is_empty() => out.push(s.to_string()),
                    Some(_) => {}
                    None => return Err("stop must be a string or an array of strings".into()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("stop must be a string or an array of strings".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Token stream items for tests: a special token id or a text piece.
    enum T<'a> {
        S(u32),
        X(&'a str),
    }
    use T::{S, X};

    fn run(p: &mut OutParser, items: &[T]) -> Vec<Out> {
        let mut out = Vec::new();
        for it in items {
            match it {
                S(t) => p.special(*t, &mut out),
                X(s) => p.text(s, &mut out),
            }
            if p.done() {
                break;
            }
        }
        p.finish(&mut out);
        out
    }

    fn joined(out: &[Out]) -> (String, String, Vec<ToolCall>) {
        let (mut r, mut c, mut calls) = (String::new(), String::new(), Vec::new());
        for o in out {
            match o {
                Out::Reasoning(s) => r.push_str(s),
                Out::Content(s) => c.push_str(s),
                Out::Call(t) => calls.push(t.clone()),
            }
        }
        (r, c, calls)
    }

    fn tools() -> Tools {
        Tools::Parse(vec!["get_weather".into(), "read_file".into()])
    }

    #[test]
    fn well_formed_call_after_thinking() {
        let mut p = OutParser::new(true, tools(), false, vec![], "call_x".into());
        let out = run(
            &mut p,
            &[
                S(MESSAGE_MODEL),
                S(CONTENT_THINKING),
                X("need weather"),
                S(END_MESSAGE),
                S(MESSAGE_MODEL),
                X("get"),
                X("_weather"),
                S(INVOKE_TOOL_JSON),
                X("{\"name\":\"get_weather\",\"args\":{\"city\":\"Pa"),
                X("ris\",\"units\":\"C\"}}"),
                S(END_MESSAGE),
            ],
        );
        let (r, c, calls) = joined(&out);
        assert_eq!(r, "need weather");
        assert_eq!(c, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].id, "call_x_0");
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, serde_json::json!({"city": "Paris", "units": "C"}));
    }

    /// w26 `--tool-undeclared`: the soak's undeclared `bash` call comes back as a tool call (the
    /// name the model wrote) only when the option is on; off, it stays text as before. Malformed
    /// bodies and names a client could not have declared stay text either way.
    #[test]
    fn undeclared_tool_call_is_opt_in() {
        let call = |on: bool, header: &str, body: &str| {
            let mut p = OutParser::new(true, tools(), false, vec![], "u".into());
            if on {
                p.allow_undeclared();
            }
            joined(&run(&mut p, &[S(MESSAGE_MODEL), X(header), S(INVOKE_TOOL_JSON), X(body), S(END_MESSAGE)]))
        };
        let bash = "{\"name\":\"bash\",\"args\":{\"command\":\"cat shoplib/stats.py\"}}";
        let (_, text, calls) = call(false, "bash", bash);
        assert!(calls.is_empty());
        assert_eq!(text, bash, "off: the body is text, as before");
        let (_, text, calls) = call(true, "bash", bash);
        assert_eq!(text, "");
        assert_eq!(calls.len(), 1);
        assert_eq!((calls[0].name.as_str(), calls[0].id.as_str()), ("bash", "u_0"));
        assert_eq!(calls[0].arguments, "{\"command\":\"cat shoplib/stats.py\"}");
        // Declared names parse the same either way.
        let w = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}";
        assert_eq!(call(true, "get_weather", w).2, call(false, "get_weather", w).2);
        // Still text with the option on: header/name disagree, not JSON, a name no client could
        // declare, or args that are not an object.
        for (h, b) in [("bash", "{\"name\":\"sh\",\"args\":{}}"), ("bash", "{oops"), ("rm -rf", "{\"args\":{}}"), ("bash", "{\"name\":\"bash\",\"args\":[1]}")] {
            let (_, text, calls) = call(true, h, b);
            assert!(calls.is_empty(), "{h} {b}");
            assert_eq!(text, b);
        }
        // No tools in the request: tool blocks stay hidden whatever the option says.
        let mut p = OutParser::new(true, Tools::Off, false, vec![], "u".into());
        p.allow_undeclared();
        let (_, text, calls) = joined(&run(&mut p, &[S(MESSAGE_MODEL), X("bash"), S(INVOKE_TOOL_JSON), X(bash), S(END_MESSAGE)]));
        assert!(calls.is_empty() && text.is_empty());
    }

    #[test]
    fn multiple_calls_and_text_before() {
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        let out = run(
            &mut p,
            &[
                S(MESSAGE_MODEL),
                S(CONTENT_TEXT),
                X("Checking both."),
                S(END_MESSAGE),
                S(MESSAGE_MODEL),
                X("get_weather"),
                S(INVOKE_TOOL_JSON),
                X("{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"),
                S(END_MESSAGE),
                S(MESSAGE_MODEL),
                X("read_file"),
                S(INVOKE_TOOL_JSON),
                X("{\"name\":\"read_file\",\"args\":{\"path\":\"a.txt\"}}"),
                S(END_MESSAGE),
            ],
        );
        let (_, c, calls) = joined(&out);
        assert_eq!(c, "Checking both.");
        assert_eq!(calls.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(), ["get_weather", "read_file"]);
        assert_eq!(calls[1].id, "c_1");
        assert_eq!(calls[1].arguments, "{\"path\":\"a.txt\"}");
    }

    #[test]
    fn a_block_after_tool_calls_ends_the_turn() {
        // Seen on the Mac smoke with a forced call: the model added a call, then began reasoning.
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        let mut out = Vec::new();
        for (t, x) in [(MESSAGE_MODEL, "read_file"), (INVOKE_TOOL_JSON, "{\"name\":\"read_file\",\"args\":{}}"), (END_MESSAGE, ""), (MESSAGE_MODEL, "")] {
            p.special(t, &mut out);
            if !x.is_empty() {
                p.text(x, &mut out);
            }
        }
        assert!(!p.done());
        p.special(CONTENT_THINKING, &mut out);
        assert!(p.done());
        p.text("more thoughts", &mut out);
        p.finish(&mut out);
        let (r, c, calls) = joined(&out);
        assert_eq!((r.as_str(), c.as_str(), calls.len()), ("", "", 1));
    }

    #[test]
    fn single_call_ends_generation() {
        let mut p = OutParser::new(true, tools(), true, vec![], "c".into());
        let mut out = Vec::new();
        p.special(MESSAGE_MODEL, &mut out);
        p.text("read_file", &mut out);
        p.special(INVOKE_TOOL_JSON, &mut out);
        p.text("{\"name\":\"read_file\",\"args\":{}}", &mut out);
        assert!(!p.done());
        p.special(END_MESSAGE, &mut out);
        assert!(p.done());
        assert_eq!(joined(&out).2[0].arguments, "{}");
    }

    #[test]
    fn malformed_calls_come_back_as_text() {
        // Bad JSON, undeclared name, header/JSON name mismatch, args not an object, truncated.
        let cases: [(&str, &str); 5] = [
            ("get_weather", "{\"name\":\"get_weather\",\"args\":{\"city\":"),
            ("rm_rf", "{\"name\":\"rm_rf\",\"args\":{}}"),
            ("get_weather", "{\"name\":\"read_file\",\"args\":{}}"),
            ("get_weather", "{\"name\":\"get_weather\",\"args\":[1]}"),
            ("get_weather", "not json at all"),
        ];
        for (name, body) in cases {
            let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
            let out = run(&mut p, &[S(MESSAGE_MODEL), X(name), S(INVOKE_TOOL_JSON), X(body), S(END_MESSAGE)]);
            let (_, c, calls) = joined(&out);
            assert!(calls.is_empty(), "{body}");
            assert_eq!(c, body);
        }
        // Cut off by max_tokens inside the body: text, no call.
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        let out = run(&mut p, &[S(MESSAGE_MODEL), X("get_weather"), S(INVOKE_TOOL_JSON), X("{\"name\":\"get_weather\",\"ar")]);
        assert_eq!(joined(&out).1, "{\"name\":\"get_weather\",\"ar");
    }

    #[test]
    fn tools_off_keeps_tool_blocks_hidden_as_before() {
        let items = [S(MESSAGE_MODEL), S(CONTENT_TEXT), X("hi"), S(END_MESSAGE), S(MESSAGE_MODEL), X("get_weather"), S(INVOKE_TOOL_JSON), X("{}"), S(END_MESSAGE)];
        let mut p = OutParser::new(true, Tools::Off, false, vec![], "c".into());
        assert_eq!(joined(&run(&mut p, &items)), (String::new(), "hi".to_string(), vec![]));
        // tool_choice none: the block is shown as text instead of being dropped.
        let mut p = OutParser::new(true, Tools::AsText, false, vec![], "c".into());
        assert_eq!(joined(&run(&mut p, &items)).1, "hi{}");
    }

    #[test]
    fn forced_call_starts_inside_the_body() {
        assert_eq!(forced_opening("get_weather"), "<|message_model|>get_weather<|content_invoke_tool_json|>");
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        p.forced("get_weather");
        let out = run(&mut p, &[X("{\"name\":\"get_weather\",\"args\":"), X("{\"city\":\"Rome\"}}"), S(END_MESSAGE)]);
        let calls = joined(&out).2;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, "{\"city\":\"Rome\"}");
        // The forced name is binding: a body naming another tool is not that call.
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        p.forced("get_weather");
        let out = run(&mut p, &[X("{\"name\":\"read_file\",\"args\":{}}"), S(END_MESSAGE)]);
        assert!(joined(&out).2.is_empty());
    }

    #[test]
    fn streaming_split_at_every_byte_gives_the_same_result() {
        let body = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Zürich\"}}";
        let whole = {
            let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
            run(&mut p, &[S(MESSAGE_MODEL), X("get_weather"), S(INVOKE_TOOL_JSON), X(body), S(END_MESSAGE)])
        };
        let chars: Vec<String> = body.chars().map(|c| c.to_string()).collect();
        let mut items = vec![S(MESSAGE_MODEL), X("get_"), X("weather"), S(INVOKE_TOOL_JSON)];
        items.extend(chars.iter().map(|c| X(c.as_str())));
        items.push(S(END_MESSAGE));
        let mut p = OutParser::new(true, tools(), false, vec![], "c".into());
        assert_eq!(run(&mut p, &items), whole);
    }

    #[test]
    fn stop_string_split_across_chunks() {
        let text = "one, two, three, four";
        let stops = vec!["three".to_string(), "xyz".to_string()];
        // Every split point of the text into two chunks, and one char at a time.
        for cut in 0..=text.len() {
            let mut f = StopFilter::new(stops.clone());
            let mut got = f.push(&text[..cut]);
            got.push_str(&f.push(&text[cut..]));
            assert!(f.stopped, "cut {cut}");
            assert_eq!(got, "one, two, ", "cut {cut}");
        }
        let mut f = StopFilter::new(stops.clone());
        let mut got = String::new();
        let mut max_held = 0;
        for c in text.chars() {
            got.push_str(&f.push(&c.to_string()));
            max_held = max_held.max(f.held.len());
        }
        assert_eq!(got, "one, two, ");
        // Never holds more than the longest stop string minus one.
        assert!(max_held <= 4, "held {max_held}");
    }

    #[test]
    fn stop_holds_back_only_a_possible_prefix() {
        let mut f = StopFilter::new(vec!["END".into()]);
        assert_eq!(f.push("abc E"), "abc ");
        assert_eq!(f.push("x"), "Ex");
        assert_eq!(f.push("EN"), "");
        assert_eq!(f.flush(), "EN");
        assert!(!f.stopped);
        // Earliest match wins when two stop strings occur.
        let mut f = StopFilter::new(vec!["world".into(), "lo w".into()]);
        assert_eq!(f.push("hello world"), "hel");
        // Multi-byte text next to a partial match.
        let mut f = StopFilter::new(vec!["ée".into()]);
        assert_eq!(f.push("café"), "caf");
        assert_eq!(f.push("s"), "és");
    }

    #[test]
    fn stop_applies_to_answer_not_reasoning() {
        let mut p = OutParser::new(true, Tools::Off, false, vec!["STOP".into()], "c".into());
        let out = run(&mut p, &[S(MESSAGE_MODEL), S(CONTENT_THINKING), X("I could say STOP here"), S(END_MESSAGE), S(MESSAGE_MODEL), S(CONTENT_TEXT), X("go go ST"), X("OP more")]);
        let (r, c, _) = joined(&out);
        assert_eq!(r, "I could say STOP here");
        assert_eq!(c, "go go ");
        assert!(p.done());
    }

    #[test]
    fn tool_choice_mapping() {
        let names = vec!["a".to_string(), "b".to_string()];
        assert_eq!(tool_choice(None, &names), Ok(Choice::Auto));
        assert_eq!(tool_choice(Some(&"none".into()), &names), Ok(Choice::None));
        assert_eq!(tool_choice(Some(&serde_json::json!({"type": "function", "function": {"name": "b"}})), &names), Ok(Choice::Named("b".into())));
        assert!(tool_choice(Some(&serde_json::json!({"type": "function", "function": {"name": "zz"}})), &names).is_err());
        assert!(tool_choice(Some(&"required".into()), &names).is_err());
        assert_eq!(tool_choice(Some(&"required".into()), &names[..1]), Ok(Choice::Named("a".into())));
        assert_eq!(stop_strings(Some(&serde_json::json!(["x", "", "yy"]))), Ok(vec!["x".to_string(), "yy".to_string()]));
        assert!(stop_strings(Some(&serde_json::json!([1]))).is_err());
        assert_eq!(tool_names(&serde_json::json!([{"type": "function", "function": {"name": "f"}}, {"name": "g"}])), Ok(vec!["f".to_string(), "g".to_string()]));
    }
}
