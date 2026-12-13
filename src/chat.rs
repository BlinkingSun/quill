//! Chat template rendering (the model's own Jinja template from the GGUF) and output parsing.

use anyhow::{Context, Result};
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};

pub struct ChatTemplate {
    env: Environment<'static>,
}

/// `tojson` with the keyword arguments HF templates use (sort_keys, separators, indent).
fn tojson(v: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let sort_keys: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let seps: Option<Vec<String>> = kwargs.get("separators")?;
    let _indent: Option<Value> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let j: serde_json::Value = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let j = if sort_keys { sort(j) } else { j };
    let (item, key) = match &seps {
        Some(s) if s.len() == 2 => (s[0].clone(), s[1].clone()),
        _ => (", ".to_string(), ": ".to_string()),
    };
    Ok(Value::from_safe_string(write(&j, &item, &key)))
}

fn sort(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(m) => {
            let mut keys: Vec<_> = m.into_iter().collect();
            keys.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = serde_json::Map::new();
            for (k, v) in keys {
                out.insert(k, sort(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(a) => serde_json::Value::Array(a.into_iter().map(sort).collect()),
        x => x,
    }
}

fn write(v: &serde_json::Value, item: &str, key: &str) -> String {
    match v {
        serde_json::Value::Object(m) => {
            let parts: Vec<String> = m.iter().map(|(k, v)| format!("{}{}{}", serde_json::to_string(k).unwrap(), key, write(v, item, key))).collect();
            format!("{{{}}}", parts.join(item))
        }
        serde_json::Value::Array(a) => format!("[{}]", a.iter().map(|v| write(v, item, key)).collect::<Vec<_>>().join(item)),
        x => serde_json::to_string(x).unwrap(),
    }
}

impl ChatTemplate {
    pub fn new(src: &str) -> Result<ChatTemplate> {
        // HF-only training-mask tags carry no output
        let src = src.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "").replace("{% generation %}", "").replace("{% endgeneration %}", "");
        let mut env = Environment::new();
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_template_owned("chat", src).context("parse chat template")?;
        Ok(ChatTemplate { env })
    }

    /// Render a conversation. `extra` holds template variables such as tools / reasoning_effort.
    pub fn render(&self, messages: &serde_json::Value, extra: &serde_json::Value) -> Result<String> {
        let t = self.env.get_template("chat")?;
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), messages.clone());
        ctx.insert("add_generation_prompt".into(), true.into());
        if let serde_json::Value::Object(m) = extra {
            for (k, v) in m {
                ctx.insert(k.clone(), v.clone());
            }
        }
        Ok(t.render(Value::from_serialize(&serde_json::Value::Object(ctx)))?)
    }
}

/// Bring OpenAI chat messages into the shape the Inkling template renders. Errors are client
/// errors (HTTP 400) with the offending path in the message.
///
/// - `role: "developer"` (newer OpenAI clients) is a system message.
/// - Assistant `tool_calls[].function.arguments` arrive as a JSON string; the template wants the
///   parsed object (it raises on a string: "canonicalize upstream"). An empty string is `{}`.
/// - `content` may be a string, null, or an array of parts. Text parts render through the
///   template (one block per part, as the template does). Image and audio parts are refused:
///   this server has no vision or audio input, and the template would emit a placeholder token.
pub fn normalize_messages(messages: &serde_json::Value) -> std::result::Result<serde_json::Value, String> {
    use serde_json::Value as J;
    let arr = messages.as_array().ok_or("messages must be an array")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let mut m = m.clone();
        let obj = m.as_object_mut().ok_or_else(|| format!("messages[{i}] must be an object"))?;
        if obj.get("role").and_then(|r| r.as_str()) == Some("developer") {
            obj.insert("role".into(), J::String("system".into()));
        }
        if let Some(J::Array(parts)) = obj.get("content") {
            for (k, p) in parts.iter().enumerate() {
                let ty = p.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                if !p.is_string() && !matches!(ty, "text" | "input_text") {
                    return Err(format!("messages[{i}].content[{k}]: content part type \"{ty}\" is not supported (text only)"));
                }
            }
        }
        if let Some(J::Array(calls)) = obj.get_mut("tool_calls") {
            for (k, tc) in calls.iter_mut().enumerate() {
                let Some(f) = tc.get_mut("function").and_then(|f| f.as_object_mut()) else {
                    return Err(format!("messages[{i}].tool_calls[{k}] has no function"));
                };
                let parsed = match f.get("arguments") {
                    Some(J::String(s)) if s.trim().is_empty() => J::Object(Default::default()),
                    Some(J::String(s)) => match serde_json::from_str::<J>(s) {
                        Ok(v @ J::Object(_)) => v,
                        _ => return Err(format!("messages[{i}].tool_calls[{k}].function.arguments is not a JSON object")),
                    },
                    Some(J::Null) | None => J::Object(Default::default()),
                    Some(v @ J::Object(_)) => v.clone(),
                    Some(_) => return Err(format!("messages[{i}].tool_calls[{k}].function.arguments must be a JSON object")),
                };
                f.insert("arguments".into(), parsed);
            }
        }
        out.push(m);
    }
    Ok(J::Array(out))
}

/// End of the block a rendered prompt shares with other conversations of the same client
/// (w26): the run of leading system messages, as a token count. The template renders the tool
/// declarations, every leading system / developer message and the thinking-effort line before
/// the first other message, each as `<|message_system|>` .. `<|end_message|>` (one special
/// token each), so the first user message starts right after this run. 0 when the prompt does
/// not start with a system message, or is nothing but system messages (the prompt end is
/// checkpointed anyway). Works on token ids, so a client that renders the template itself and
/// sends a raw prompt gets the same boundary.
pub fn shared_prefix_end(prompt: &[u32], sys: u32, end: u32) -> usize {
    let mut i = 0;
    while i < prompt.len() && prompt[i] == sys {
        match prompt[i + 1..].iter().position(|&t| t == end) {
            Some(k) => i += k + 2,
            None => return 0,
        }
    }
    if i >= prompt.len() {
        0
    } else {
        i
    }
}

/// Split generated text into (reasoning, answer) using the model's content markers.
pub fn split_output(raw: &str) -> (String, String) {
    let mut thinking = String::new();
    let mut text = String::new();
    let mut rest = raw;
    let mut mode = 1; // 0 = thinking, 1 = text (default if no marker yet)
    loop {
        let next = ["<|content_thinking|>", "<|content_text|>", "<|end_message|>", "<|message_model|>", "<|content_model_end_sampling|>"]
            .iter()
            .filter_map(|m| rest.find(m).map(|p| (p, *m)))
            .min_by_key(|x| x.0);
        let (seg, marker) = match next {
            Some((p, m)) => (&rest[..p], Some((p, m))),
            None => (rest, None),
        };
        if mode == 0 {
            thinking.push_str(seg);
        } else if mode == 1 {
            text.push_str(seg);
        }
        match marker {
            None => break,
            Some((p, m)) => {
                mode = match m {
                    "<|content_thinking|>" => 0,
                    "<|content_text|>" => 1,
                    _ => 2,
                };
                rest = &rest[p + m.len()..];
            }
        }
    }
    (thinking.trim().to_string(), text.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The GGUF's `tokenizer.chat_template` (Inkling-2-Mini-UD-Q4_K_XL), copied verbatim.
    fn tmpl() -> ChatTemplate {
        ChatTemplate::new(include_str!("../tests/data/inkling2_chat_template.jinja")).unwrap()
    }

    fn weather_tools() -> serde_json::Value {
        json!({"tools": [{"type": "function", "function": {"name": "get_weather", "description": "Weather now",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]})
    }

    #[test]
    fn tool_round_trip_renders_like_the_model_writes_it() {
        // An OpenAI client sends arguments as a JSON string and content null on the call message.
        let msgs = json!([
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"units\":\"C\",\"city\":\"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "18 C, sunny"}
        ]);
        // The template refuses string arguments; normalize_messages parses them.
        assert!(tmpl().render(&msgs, &weather_tools()).is_err());
        let text = tmpl().render(&normalize_messages(&msgs).unwrap(), &weather_tools()).unwrap();
        assert_eq!(
            text,
            concat!(
                "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather now\",\"name\":\"get_weather\",",
                "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>",
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
                "<|message_user|><|content_text|>Weather in Paris?<|end_message|>",
                "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"units\":\"C\"}}<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|message_tool|>get_weather<|content_text|>18 C, sunny<|end_message|>"
            )
        );
    }

    #[test]
    fn parallel_calls_reasoning_and_text_parts() {
        let msgs = json!([
            {"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "", "reasoning_content": "two calls",
             "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}},
                {"id": "y", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "y", "content": [{"type": "text", "text": "rain"}]},
            {"role": "tool", "tool_call_id": "x", "content": "snow"}
        ]);
        let text = tmpl().render(&normalize_messages(&msgs).unwrap(), &json!({})).unwrap();
        assert_eq!(
            text,
            concat!(
                "<|message_system|><|content_text|>Be brief.<|end_message|>",
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
                "<|message_user|><|content_text|>a<|end_message|><|message_user|><|content_text|>b<|end_message|>",
                "<|message_model|><|content_thinking|>two calls<|end_message|>",
                "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}<|end_message|>",
                "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{}}<|end_message|>",
                "<|content_model_end_sampling|>",
                "<|message_tool|>get_weather<|content_text|>rain<|end_message|>",
                "<|message_tool|>get_weather<|content_text|>snow<|end_message|>"
            )
        );
    }

    #[test]
    fn shared_prefix_ends_after_the_leading_system_messages() {
        let (sys, end, user) = (90u32, 91u32, 92u32);
        // tools block, system message, effort line, then the first user message.
        let p = [sys, 1, 2, end, sys, 3, end, sys, 4, 5, end, user, 6, end];
        assert_eq!(shared_prefix_end(&p, sys, end), 11);
        assert_eq!(shared_prefix_end(&p[..11], sys, end), 0, "only system messages");
        assert_eq!(shared_prefix_end(&[user, 1, end], sys, end), 0, "no system block");
        assert_eq!(shared_prefix_end(&[sys, 1, 2], sys, end), 0, "unclosed block");
        assert_eq!(shared_prefix_end(&[], sys, end), 0);
    }

    #[test]
    fn normalize_rejects_what_cannot_render() {
        let bad_args = json!([{"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{oops"}}]}]);
        assert!(normalize_messages(&bad_args).unwrap_err().contains("arguments"));
        let image = json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}]);
        assert!(normalize_messages(&image).unwrap_err().contains("image_url"));
        assert!(normalize_messages(&json!({"role": "user"})).is_err());
    }
}
