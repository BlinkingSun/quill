#!/usr/bin/env python3
"""Agent-client smoke for the Quill OpenAI-compatible server (stdlib only; runs on the Mac and on
the rank-0 node).

    python3 tools/api-smoke.py --base http://127.0.0.1:18093 [--suite all|plain|tools] [--effort low]

Suites:
  plain  greedy requests with no tools/stop (compare the server's QUILL_SERVE_IDS lines to main)
  tools  get_weather and read_file round trips (request -> tool_calls -> tool result -> answer),
         non-streaming and streaming, with and without reasoning_content sent back, each checking
         the prefix-cache reuse of the second request and the OpenAI usage fields
         (prompt_tokens_details.cached_tokens, completion_tokens_details.reasoning_tokens),
         a forced (named) tool_choice, stop sequences, 400s,
         client disconnects (non-streaming and streaming) and /health latency during a long prefill
         (streamed: the silent prefill must carry SSE keep-alive comments, and a second client's
         short request sent during it must finish first); w26: a new conversation with the same
         system + tools block as an idle one, and as a running one, prefills only its user
         message; no max_tokens near the context limit is a 400 context_length_exceeded
  all    plain then tools (the tools suite also sends two requests with one block together:
         w27 share-conc, the second one forks the first's block instead of prefilling it)
  health only the /health latency check during a ~3000-token prefill (works against older servers)
  memory (w24; not in all) several multi-turn conversations whose turns each add a long tool
         result (--mem-order seq: one conversation after another, so finished ones age out of
         the cache; rr: round robin); after every request prints /health
         (cached tokens and, on w24 servers, the counted cache bytes by kind) and the quill RSS
         of this host and of --rss-hosts (ssh with --rss-key), so RSS can be read against cached
         tokens and the KV budget. --mem-max-mb N fails the suite when any rank's RSS grows by
         more than N MB over its first reading.
  mixed  (w24; not in all) two agents: A streams a long greedy answer; 6 s later B sends a
         ~3000-token prompt (max_tokens 1). Reports A's token rate alone and while B
         prefills, and B's prefill time (compare servers run with different --mixed-prefill).
  share  (w26; not in all) agent tasks that share one system + tools block (--share-lines
         lines, ~26 tokens each): A1 (fresh; --share-task-lines more lines in its task), B1
         while A is idle, then A's next turn streams and C1 starts while it decodes (and with
         --share-retry, A1's exact request again: a fork of the running slot at A1's prompt
         end). One SHARE line per request: prompt / cached / prefilled tokens, time to the
         first token, /health counted MB and quill RSS. All greedy, so the server's
         QUILL_SERVE_IDS lines compare across servers.
  shareconc (w27; not in all) agents submitted at the same moment: a lone ~12K-token prefill
         (peak counted MB and rank-0 RSS during it), 2 and 3 conversations with a common ~3K and
         ~12K system + tools block, 2 conversations with the same ~12K first message, and pairs
         that share a cached ~3K block plus 64 / 160 tokens of their tasks (wait or run). One
         CONC line per request (prompt / cached / prefilled tokens, time to first token) and a
         summary per workload (time until all started, prefill tokens fed, /health peaks,
         rank-0 RSS peak). All greedy, fixed prompts: QUILL_SERVE_IDS lines compare across
         servers (by prompt length: requests sent together finish in any order).
         --conc-only W1,W2 runs a subset (solo12k, b3k2, b3k3, b12k2, b12k3, m12k2, short64,
         short160).

Every check prints one line "API <name> PASS|FAIL <detail>"; the last line is "API result PASS|FAIL".
Exit status 0 only when every check passed.
"""
import argparse
import http.client
import json
import random
import socket
import sys
import threading
import time
import urllib.parse

RESULTS = []


def note(msg):
    print(msg, flush=True)


def check(name, ok, detail=""):
    RESULTS.append(ok)
    note(f"API {name} {'PASS' if ok else 'FAIL'} {detail}")
    return ok


def short(s, n=160):
    s = (s or "").replace("\n", "\\n")
    return s if len(s) <= n else s[:n] + "..."


class Client:
    def __init__(self, base, timeout):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.timeout = timeout

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def get(self, path):
        c = self.conn()
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, json.loads(body)

    def post(self, body, path="/v1/chat/completions"):
        c = self.conn()
        t0 = time.time()
        c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        try:
            v = json.loads(data)
        except ValueError:
            v = {"raw": data.decode("utf-8", "replace")}
        return r.status, v, time.time() - t0

    def stream(self, body, path="/v1/chat/completions"):
        """POST with stream=true. Returns (status, assembled message, finish_reason, chunks, usage)."""
        body = dict(body, stream=True)
        c = self.conn()
        c.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            v = json.loads(r.read())
            c.close()
            return r.status, v, None, 0, None
        content, reasoning, calls, finish, n, usage = "", "", {}, None, 0, None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            ev = json.loads(data)
            n += 1
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                content += d.get("content") or ""
                reasoning += d.get("reasoning_content") or ""
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc["index"], {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    f = tc.get("function") or {}
                    slot["function"]["name"] += f.get("name") or ""
                    slot["function"]["arguments"] += f.get("arguments") or ""
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
        c.close()
        msg = {"role": "assistant", "content": content or None, "reasoning_content": reasoning}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        return 200, msg, finish, n, usage


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name, e.g. Paris"},
            "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from the user's project and return its contents.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path relative to the project root"}},
            "required": ["path"]}}},
]

PLAIN = [
    "Reply with the single word alpha.",
    "Reply with the single word beta.",
    "Reply with the single word gamma.",
    "Reply with the single word delta.",
]
CODE_Q = "Write a Python function that returns the n-th Fibonacci number iteratively. Code only."


def chat(messages, **kw):
    b = {"model": "inkling-2-mini", "temperature": 0, "messages": messages}
    b.update(kw)
    return b


def suite_plain(cl):
    for i, u in enumerate(PLAIN):
        st, v, dt = cl.post(chat([{"role": "user", "content": u}], max_tokens=64))
        ok = st == 200 and "choices" in v
        m = v["choices"][0]["message"] if ok else {}
        check(f"plain{i}", ok, f"status={st} {dt:.1f}s finish={v.get('choices', [{}])[0].get('finish_reason') if ok else ''} content={short(m.get('content'))}")
    st, v, dt = cl.post(chat([{"role": "user", "content": CODE_Q}], max_tokens=160))
    ok = st == 200 and "choices" in v
    m = v["choices"][0]["message"] if ok else {}
    check("plain-code", ok, f"status={st} {dt:.1f}s tokens={v.get('usage', {}).get('completion_tokens')} content={short(m.get('content'))}")


def usage_ok(u):
    """OpenAI usage shape: prompt_tokens_details.cached_tokens and completion_tokens_details.reasoning_tokens."""
    if not u:
        return False
    c = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    r = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return isinstance(c, int) and c == u.get("cached_tokens") and 0 <= c <= u.get("prompt_tokens", -1) and \
        isinstance(r, int) and 0 <= r <= u.get("completion_tokens", -1)


def tool_round_trip(cl, name, user, want_tool, want_arg, result, want_answer, effort, stream, send_reasoning=False):
    """request -> tool_calls -> tool result -> answer, as an agent sends it. The second request
    must reuse at least the whole first prompt from the prefix cache; when the reasoning goes back
    too (send_reasoning), the whole first turn (prompt + every generated token)."""
    msgs = [{"role": "user", "content": user}]
    req = chat(msgs, tools=TOOLS, max_tokens=1500)
    if effort:
        req["reasoning_effort"] = effort
    if stream:
        req["stream_options"] = {"include_usage": True}
    t0 = time.time()
    if stream:
        st, msg, finish, nchunks, u1 = cl.stream(req)
    else:
        st, v, _ = cl.post(req)
        msg = v["choices"][0]["message"] if st == 200 else v
        finish = v["choices"][0]["finish_reason"] if st == 200 else None
        u1 = v.get("usage")
    calls = msg.get("tool_calls") or []
    note(f"API {name}.1 status={st} finish={finish} {time.time() - t0:.1f}s reasoning={short(msg.get('reasoning_content'), 120)} content={short(msg.get('content'))} tool_calls={json.dumps(calls)}")
    ok = st == 200 and finish == "tool_calls" and len(calls) >= 1
    args = {}
    if ok:
        c = calls[0]
        try:
            args = json.loads(c["function"]["arguments"])
        except ValueError:
            ok = False
        ok = ok and c["function"]["name"] == want_tool and c.get("id") and c.get("type") == "function"
        ok = ok and want_arg.lower() in json.dumps(args).lower()
    if not check(f"{name}.call", bool(ok), f"tool={calls[0]['function']['name'] if calls else None} args={json.dumps(args)}"):
        return
    # Send the call back exactly as an OpenAI client does (arguments as a JSON string), plus the result.
    back = {"role": "assistant", "content": msg.get("content"), "tool_calls": calls}
    if send_reasoning and msg.get("reasoning_content"):
        back["reasoning_content"] = msg["reasoning_content"]
    msgs.append(back)
    for c in calls:
        msgs.append({"role": "tool", "tool_call_id": c["id"], "content": result if c is calls[0] else "{\"error\": \"not needed\"}"})
    req = chat(msgs, tools=TOOLS, max_tokens=1500)
    if effort:
        req["reasoning_effort"] = effort
    if stream:
        req["stream_options"] = {"include_usage": True}
    t0 = time.time()
    if stream:
        st, msg2, finish2, _, u2 = cl.stream(req)
    else:
        st, v, _ = cl.post(req)
        msg2 = v["choices"][0]["message"] if st == 200 else v
        finish2 = v["choices"][0]["finish_reason"] if st == 200 else None
        u2 = v.get("usage")
    answer = msg2.get("content") or ""
    note(f"API {name}.2 status={st} finish={finish2} {time.time() - t0:.1f}s reasoning={short(msg2.get('reasoning_content'), 120)} content={short(answer, 300)}")
    check(f"{name}.answer", st == 200 and finish2 == "stop" and want_answer.lower() in answer.lower(), f"finish={finish2} wants '{want_answer}'")
    u1, u2 = u1 or {}, u2 or {}
    want = u1.get("prompt_tokens", 0) + (u1.get("completion_tokens", 0) if send_reasoning and msg.get("reasoning_content") else 0)
    got = u2.get("cached_tokens", -1)
    check(f"{name}.cache", st == 200 and usage_ok(u1) and usage_ok(u2) and got >= want,
          f"turn1 prompt={u1.get('prompt_tokens')} gen={u1.get('completion_tokens')} reasoning_tokens={(u1.get('completion_tokens_details') or {}).get('reasoning_tokens')}; "
          f"turn2 prompt={u2.get('prompt_tokens')} cached={got} (wants >= {want}) usage2={json.dumps(u2)}")


def suite_tools(cl, effort):
    st, h = cl.get("/health")
    check("health", st == 200 and all(k in h for k in ("status", "context", "cached_tokens", "active_sequences", "cached_slots", "busy")), json.dumps(h))
    ctx = h.get("context", 0)
    # w24: the bytes the KV budget counts (every slot), by kind, and the budget itself.
    det = h.get("cached_detail_mb") or {}
    check("health-mem", st == 200 and isinstance(h.get("cached_mb"), (int, float)) and h.get("budget_mb", 0) > 0
          and all(k in det for k in ("kv", "ring", "journal", "ckpt", "step", "feat", "drafter")) and h["cached_mb"] <= h["budget_mb"],
          f"cached_mb={h.get('cached_mb')} budget_mb={h.get('budget_mb')} detail={json.dumps(det)}")

    tool_round_trip(cl, "weather", "What is the weather in Paris right now?", "get_weather", "paris",
                    "{\"city\": \"Paris\", \"temp_c\": 18, \"conditions\": \"sunny\"}", "18", effort, stream=False)
    tool_round_trip(cl, "readfile-stream", "Read the file notes/todo.txt and tell me what the first item on the list is.", "read_file", "todo",
                    "1. Buy milk\n2. Fix the CNC spindle\n3. Call the bank\n", "milk", effort, stream=True)
    # Reasoning sent back with the call (clients that keep reasoning_content in the history): the
    # re-rendered first turn must match the generated tokens, so the whole turn is reused.
    tool_round_trip(cl, "weather-reasoning", "What is the weather in Lisbon right now?", "get_weather", "lisbon",
                    "{\"city\": \"Lisbon\", \"temp_c\": 21, \"conditions\": \"windy\"}", "21", effort, stream=False, send_reasoning=True)

    # Forced call: named tool_choice.
    req = chat([{"role": "user", "content": "I am flying to Tokyo tomorrow."}], tools=TOOLS, max_tokens=200,
               tool_choice={"type": "function", "function": {"name": "get_weather"}})
    st, v, dt = cl.post(req)
    calls = v["choices"][0]["message"].get("tool_calls") if st == 200 else None
    check("named-choice", st == 200 and calls and calls[0]["function"]["name"] == "get_weather" and v["choices"][0]["finish_reason"] == "tool_calls",
          f"{dt:.1f}s tool_calls={json.dumps(calls)}")

    # Stop sequences, non-streaming and streaming must agree.
    sreq = chat([{"role": "user", "content": "Count from 1 to 20, separated by commas and spaces. Output only the numbers."}],
                max_tokens=1500, stop=[", 7", "STOPHERE"], reasoning_effort="low")
    st, v, dt = cl.post(sreq)
    c1 = v["choices"][0]["message"]["content"] if st == 200 else None
    f1 = v["choices"][0]["finish_reason"] if st == 200 else None
    st2, m2, f2, _, usage = cl.stream(dict(sreq, stream_options={"include_usage": True}))
    c2 = m2.get("content") if st2 == 200 else None
    check("stop", st == 200 and f1 == "stop" and c1 is not None and ", 7" not in c1 and c1.rstrip().endswith("6"), f"{dt:.1f}s content={short(c1)!r} finish={f1}")
    check("stop-stream", st2 == 200 and f2 == "stop" and c2 == c1 and usage is not None, f"content={short(c2)!r} finish={f2} usage={json.dumps(usage)}")

    # Default max_tokens: no cap given -> the rest of the context (answer finishes, not cut at 2048).
    st, v, dt = cl.post(chat([{"role": "user", "content": "Reply with the single word omega."}]))
    check("default-max-tokens", st == 200 and v["choices"][0]["finish_reason"] == "stop", f"{dt:.1f}s finish={v.get('choices', [{}])[0].get('finish_reason')} context={ctx}")

    # 400s for what cannot be honoured.
    base = [{"role": "user", "content": "hi"}]
    for nm, body in [("n2", chat(base, n=2)),
                     ("image", chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}])),
                     ("required-multi", chat(base, tools=TOOLS, tool_choice="required")),
                     ("json-format", chat(base, response_format={"type": "json_object"}))]:
        st, v, _ = cl.post(body)
        check(f"reject-{nm}", st == 400 and "error" in v, short(json.dumps(v)))

    share_checks(cl)
    share_conc_check(cl)
    near_limit(cl, ctx)
    disconnect(cl, stream=False)
    disconnect(cl, stream=True)
    health_during_prefill(cl, keepalive=True)


def share_block(nonce, lines):
    """A system message of `lines` rule lines (~26 tokens each) unique to `nonce`."""
    rules = "\n".join(f"Rule {i}: when step {i} of build {nonce} fails, retry it at most {(i * 7) % 5 + 1} times and log code E{(i * 31 + nonce) % 997}."
                      for i in range(1, lines + 1))
    return [{"role": "system", "content": f"You are build assistant {nonce}. Answer in one short sentence.\n{rules}"}]


def share_stream(cl, body, on_first=None):
    """Stream `body`; returns (status, usage, seconds to the first token, total seconds, content).
    `on_first` runs (in this thread) right after the first token arrives."""
    c = cl.conn()
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(dict(body, stream=True, stream_options={"include_usage": True})),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        v = r.read()
        c.close()
        return r.status, {"error": v.decode("utf-8", "replace")}, 0.0, time.time() - t0, ""
    first, usage, content = None, {}, ""
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode("utf-8").strip()
        if not line.startswith("data: ") or line[6:] == "[DONE]":
            continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        for ch in ev.get("choices", []):
            d = ch.get("delta", {})
            if (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")) and first is None:
                first = time.time() - t0
                if on_first:
                    on_first()
            content += d.get("content") or ""
    c.close()
    return 200, usage, first or 0.0, time.time() - t0, content


def share_checks(cl, lines=20):
    """w26: B shares A's system + tools block (A idle), then C shares A2's (A2 still decoding):
    each prefills only its own user message (the block comes from a fork)."""
    fresh = lambda u: u.get("prompt_tokens", 0) - (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    sysm = share_block(random.randrange(1 << 30), lines)
    ask = lambda word: chat(sysm + [{"role": "user", "content": f"Reply with the single word {word}."}], tools=TOOLS, max_tokens=64, reasoning_effort="low")
    st, va, da = cl.post(ask("alpha"))
    st2, vb, db = cl.post(ask("beta"))
    ua, ub = va.get("usage", {}), vb.get("usage", {})
    check("share-idle", st == 200 and st2 == 200 and fresh(ua) == ua.get("prompt_tokens") and 0 < fresh(ub) <= 24,
          f"A prompt={ua.get('prompt_tokens')} cached={ua.get('cached_tokens')} {da:.1f}s; B prompt={ub.get('prompt_tokens')} cached={ub.get('cached_tokens')} {db:.1f}s")
    sysm = share_block(random.randrange(1 << 30), lines)
    long_req = chat(sysm + [{"role": "user", "content": "Count from 1 to 80, separated by commas. Output only the numbers."}], tools=TOOLS, max_tokens=600, reasoning_effort="low")
    out = {}
    def side():
        out["c"] = share_stream(cl, chat(sysm + [{"role": "user", "content": "Reply with the single word gamma."}], tools=TOOLS, max_tokens=64, reasoning_effort="low"))
        out["c_done"] = time.time()
    th = threading.Thread(target=side)
    sa = share_stream(cl, long_req, on_first=th.start)
    a_done = time.time()
    th.join()
    sc = out.get("c", (None, {}, 0, 0, ""))
    check("share-live", sa[0] == 200 and sc[0] == 200 and 0 < fresh(sc[1]) <= 24 and out.get("c_done", 1e18) < a_done,
          f"A2 prompt={sa[1].get('prompt_tokens')} cached={sa[1].get('cached_tokens')} gen={sa[1].get('completion_tokens')}; "
          f"C (sent at A2's first token) prompt={sc[1].get('prompt_tokens')} cached={sc[1].get('cached_tokens')} first_token={sc[2]:.1f}s, done {a_done - out.get('c_done', a_done):.1f}s before A2")


def share_conc_check(cl, lines=20):
    """w27: two requests with the same system + tools block sent at the same moment: one prefills
    the block, the other waits for it and forks it (cached >= the block). Older servers prefill
    both side by side (cached 0)."""
    sysm = share_block(random.randrange(1 << 30), lines)
    bodies = [chat(sysm + [{"role": "user", "content": f"Reply with the single word {w}."}], tools=TOOLS, max_tokens=48, reasoning_effort="low") for w in ("delta", "epsilon")]
    res = [None, None]
    go = threading.Barrier(2)

    def run(i):
        go.wait()
        res[i] = share_stream(cl, bodies[i])

    ths = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    cached = sorted((r[1].get("prompt_tokens_details") or {}).get("cached_tokens", 0) for r in res)
    prompts = [r[1].get("prompt_tokens", 0) for r in res]
    check("share-conc", all(r[0] == 200 for r in res) and cached[0] == 0 and cached[1] > 0.8 * min(prompts),
          f"prompts={prompts} cached={cached} first_token_s={[round(r[2], 1) for r in res]}")


def near_limit(cl, ctx):
    """w26: no max_tokens and fewer than 512 tokens of room: a 400 context_length_exceeded, the
    shape of a prompt past the context (answered before any prefill). The prompt length is
    calibrated from two prompts past the context: each ' xq' word is the same tokens."""
    import re
    def tokens_of(n):
        st, v, _ = cl.post(chat([{"role": "user", "content": " ".join(["xq"] * n)}]))
        m = re.search(r"prompt of (\d+) tokens", json.dumps(v))
        return st, v, int(m.group(1)) if m else None
    if ctx <= 0:
        check("near-limit", False, "no context size from /health")
        return
    s1, v1, t1 = tokens_of(ctx)
    s2, v2, t2 = tokens_of(ctx + 100)
    if not (s1 == 400 and s2 == 400 and t1 and t2 and t2 > t1):
        check("near-limit", False, f"calibration {s1}/{s2} {short(json.dumps(v1))}")
        return
    per = (t2 - t1) / 100.0
    n = int((ctx - 300 - (t1 - per * ctx)) / per)
    st, v, t = tokens_of(n)
    err = (v.get("error") or {}) if isinstance(v, dict) else {}
    past = (v1.get("error") or {})
    check("near-limit", st == 400 and err.get("code") == "context_length_exceeded" and "leaves" in err.get("message", "")
          and past.get("code") == "context_length_exceeded" and past.get("type") == err.get("type") == "invalid_request_error",
          f"prompt={t} context={ctx} status={st} error={short(json.dumps(err), 300)} past_context_code={past.get('code')}")


def disconnect(cl, stream):
    """A client sends a long generation and hangs up; the next request must be served promptly."""
    name = "disconnect-stream" if stream else "disconnect"
    body = json.dumps(chat([{"role": "user", "content": "Write a 3000-word essay on the history of CNC machining."}],
                           max_tokens=3000, reasoning_effort="low", stream=stream)).encode()
    s = socket.create_connection((cl.host, cl.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    got = b""
    t0 = time.time()
    if stream:
        s.settimeout(120)
        while got.count(b"data: ") < 5 and time.time() - t0 < 120:
            d = s.recv(65536)
            if not d:
                break
            got += d
    else:
        time.sleep(6)
    s.close()
    note(f"API {name}: client closed after {time.time() - t0:.1f}s ({got.count(b'data: ')} SSE events read)")
    t1 = time.time()
    st, v, _ = cl.post(chat([{"role": "user", "content": "Reply with the single word ok."}], max_tokens=64, reasoning_effort="low"))
    dt = time.time() - t1
    # /health is a snapshot the scheduler refreshes at step boundaries: the reply to the request
    # above can arrive before the scheduler republishes after that request's last step, so allow
    # it 2 s to settle. An abandoned job that was not cancelled would still be decoding its 3000
    # tokens (minutes), so this cannot hide a missed cancel.
    h, t2 = {}, time.time()
    while True:
        _, h = cl.get("/health")
        if h.get("active_sequences") == 0 or time.time() - t2 > 2.0:
            break
        time.sleep(0.05)
    check(name, st == 200 and dt < 120 and h.get("active_sequences") == 0,
          f"next request served in {dt:.1f}s (abandoned job asked for 3000 tokens) health={json.dumps(h)}")


def stream_raw(cl, body):
    """POST a streaming request and read the raw event stream. Returns (status, usage, comment
    lines seen before the first data event, largest silence in seconds before it, data events)."""
    c = cl.conn()
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body=json.dumps(dict(body, stream=True, stream_options={"include_usage": True})),
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        v = json.loads(r.read())
        c.close()
        return r.status, v, 0, 0.0, 0
    comments, gap, last, events, usage = 0, 0.0, time.time(), 0, None
    while True:
        line = r.readline()
        if not line:
            break
        t = time.time()
        line = line.decode("utf-8").strip()
        if not line:
            continue
        if events == 0:
            gap = max(gap, t - last)
            last = t
        if line.startswith(":"):
            comments += 1 if events == 0 else 0
            continue
        if line.startswith("data: "):
            if line[6:] == "[DONE]":
                break
            events += 1
            ev = json.loads(line[6:])
            usage = ev.get("usage") or usage
    c.close()
    return 200, usage, comments, gap, events


def health_during_prefill(cl, lines=250, keepalive=False):
    """~3000-token prompt (about 12 tokens per line); poll /health every 50 ms while it prefills;
    report the latency distribution. keepalive: stream the request instead and check that the
    ~2 minutes of prefill silence carry SSE keep-alive comments (no gap over 20 s)."""
    text = " ".join(f"line{i} = compute(line{i - 1}, {i % 97});" for i in range(1, lines + 1))
    # The streamed variant starts with a nonce so a rerun against the same server prefills again.
    head = f"Run {random.randrange(1 << 30)}. " if keepalive else ""
    req = chat([{"role": "user", "content": head + "Summarize what this code does in one sentence:\n" + text}], max_tokens=1, reasoning_effort="low")
    out = {}

    def run():
        if keepalive:
            st, usage, comments, gap, events = stream_raw(cl, req)
            out["k"] = (st, usage, comments, gap, events)
            out["r"] = (st, {"usage": usage or {}}, time.time() - t_start)
        else:
            out["r"] = cl.post(req)

    def short():
        # A second client's short request a few seconds into the long prefill: it must not wait
        # for that prefill to finish (the scheduler serves the shortest remaining prefill first).
        time.sleep(4)
        t0 = time.time()
        r = cl.post(chat([{"role": "user", "content": f"Reply with the single word ok. ({random.randrange(1 << 30)})"}], max_tokens=64, reasoning_effort="low"))
        out["s"] = (r[0], time.time() - t0, time.time())

    t_start = time.time()
    th = threading.Thread(target=run)
    th.start()
    ths = threading.Thread(target=short) if keepalive else None
    if ths:
        ths.start()
    lat, busy = [], 0
    while th.is_alive():
        t0 = time.time()
        try:
            st, h = cl.get("/health")
            lat.append(time.time() - t0)
            busy += 1 if h.get("busy") else 0
        except OSError as e:
            lat.append(99.0)
            note(f"API health-prefill error {e}")
        time.sleep(0.05)
    th.join()
    t_long_done = time.time()
    if ths:
        ths.join()
    st, v, dt = out["r"]
    ptoks = v.get("usage", {}).get("prompt_tokens")
    srt = sorted(lat) or [99.0]
    mx = srt[-1]
    pct = lambda q: srt[min(len(srt) - 1, int(q * len(srt)))] * 1000
    over = sum(1 for x in srt if x > 0.1)
    check("health-prefill", st == 200 and lat and mx < 0.5 and busy > 0,
          f"prompt_tokens={ptoks} request {dt:.1f}s polls={len(lat)} busy_polls={busy} p50_ms={pct(0.5):.1f} p99_ms={pct(0.99):.1f} "
          f"max_ms={mx * 1000:.1f} mean_ms={sum(lat) / max(len(lat), 1) * 1000:.1f} over_100ms={over}")
    if keepalive:
        st, usage, comments, gap, events = out["k"]
        fresh = (usage or {}).get("prompt_tokens", 0) - (usage or {}).get("cached_tokens", 0)
        # The server writes a comment after 15 s without a write; a prefill of `dt` seconds
        # must carry about dt / 15 of them and never go 20 s silent.
        check("sse-keepalive", st == 200 and events >= 1 and comments >= max(0, int(dt / 15) - 2) and gap < 20.0,
              f"stream {dt:.1f}s fresh_prompt_tokens={fresh} keepalive_comments_before_first_event={comments} longest_silence_s={gap:.1f} events={events}")
        sst, sdt, sdone = out.get("s", (None, 0.0, 0.0))
        # Before the fix the short request started only after the long prefill (and so finished
        # after the max_tokens=1 long request). Its own decode still shares every step with the
        # long prefill's chunks, so its latency is reported, not bounded.
        check("short-during-prefill", sst == 200 and sdone < t_long_done,
              f"short request status={sst} in {sdt:.1f}s, finished {t_long_done - sdone:.1f}s before the {dt:.1f}s long request")


def rss_mb(hosts, key):
    """quill RSS in MB on this host and on each of `hosts` (largest quill process per host)."""
    import subprocess
    out = []
    for h in [None] + hosts:
        cmd = ["ps", "-o", "rss=", "-C", "quill"] if h is None else ["ssh", "-i", key, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", h, "ps -o rss= -C quill"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            vals = [int(x) for x in r.stdout.split() if x.isdigit()]
            out.append(round(max(vals) / 1024) if vals else -1)
        except (OSError, subprocess.SubprocessError):
            out.append(-1)
    return out


def suite_memory(cl, a):
    """w24: a.mem_convs conversations of a.mem_turns turns, each turn adding a ~a.mem_tokens-token
    tool result, conversation after conversation (a.mem_order seq) or round robin (rr). Every
    other conversation sends reasoning_content back (whole-turn reuse); the rest drop it
    (rollback to the prompt checkpoint). One MEM line per request; RSS per rank after each."""
    hosts = [h for h in (a.rss_hosts or "").split(",") if h]
    lines = max(1, a.mem_tokens // 12)
    convs = [[{"role": "system", "content": "You are a coding assistant. Answer in one short sentence."}] for _ in range(a.mem_convs)]
    first = rss_mb(hosts, a.rss_key)
    peak = first
    _, h = cl.get("/health")
    note(f"MEM0 health_cached_tokens={h.get('cached_tokens')} cached_mb={h.get('cached_mb')} budget_mb={h.get('budget_mb')} rss_mb={','.join(map(str, first))}")
    t0 = time.time()
    order = [(c, t) for c in range(a.mem_convs) for t in range(a.mem_turns)]
    if a.mem_order == "rr":
        order = [(c, t) for t in range(a.mem_turns) for c in range(a.mem_convs)]
    for c, turn in order:
        text = " ".join(f"v{c}_{turn}_{i} = step(v{c}_{turn}_{i - 1}, {(i * 31 + c * 7 + turn) % 101});" for i in range(1, lines + 1))
        convs[c].append({"role": "user", "content": f"Tool output {turn} of file f{c}.py:\n{text}\nWhat does the last line compute?"})
        body = chat(convs[c], max_tokens=a.mem_gen, reasoning_effort="low", temperature=0.7 if (c + turn) % 2 else 0, seed=1000 * c + turn)
        st, v, dt = cl.post(body)
        if st != 200:
            check(f"memory-req{c}-{turn}", False, f"status={st} {short(json.dumps(v))}")
            return
        m = v["choices"][0]["message"]
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if c % 2 == 0 and m.get("reasoning_content"):
            msg["reasoning_content"] = m["reasoning_content"]
        convs[c].append(msg)
        u = v.get("usage", {})
        _, h = cl.get("/health")
        rss = rss_mb(hosts, a.rss_key)
        peak = [max(x, y) for x, y in zip(peak, rss)]
        note(f"MEM t={time.time() - t0:.0f}s conv={c} turn={turn} prompt={u.get('prompt_tokens')} cached={u.get('prompt_tokens_details', {}).get('cached_tokens')} "
             f"gen={u.get('completion_tokens')} req_s={dt:.1f} health_cached_tokens={h.get('cached_tokens')} live_tokens={h.get('live_tokens')} "
             f"slots={h.get('cached_slots')} cached_mb={h.get('cached_mb')} budget_mb={h.get('budget_mb')} detail={json.dumps(h.get('cached_detail_mb'))} rss_mb={','.join(map(str, rss))}")
    growth = [p - f for p, f in zip(peak, first)]
    ok = a.mem_max_mb <= 0 or max(growth) <= a.mem_max_mb
    check("memory", ok, f"rss_first_mb={first} rss_peak_mb={peak} growth_mb={growth} limit_mb={a.mem_max_mb or 'none'}")


def suite_mixed(cl, a):
    """w24 two-agent decode stall: A's streamed tokens are timestamped; B's long prefill runs
    beside A's decode. One MIXED line with A's rates and B's time."""
    nonce = random.randrange(1 << 30)
    a_req = chat([{"role": "user", "content": f"({nonce}) Write a detailed, step by step explanation of how a hash map handles collisions, with examples."}],
                 max_tokens=a.mixed_gen, reasoning_effort="low")
    lines = 250
    text = " ".join(f"line{i} = compute(line{i - 1}, {(i * 13 + nonce) % 97});" for i in range(1, lines + 1))
    b_req = chat([{"role": "user", "content": f"Run {nonce}. Summarize what this code does in one sentence:\n" + text}], max_tokens=1, reasoning_effort="low")
    stamps, out = [], {}

    def run_a():
        body = dict(a_req, stream=True)
        c = cl.conn()
        c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        while True:
            line = r.readline()
            if not line:
                break
            line = line.decode("utf-8").strip()
            if not line.startswith("data: ") or line[6:] == "[DONE]":
                continue
            ev = json.loads(line[6:])
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if d.get("content") or d.get("reasoning_content"):
                    stamps.append(time.time())
            if ev.get("usage"):
                out["a_usage"] = ev["usage"]
        c.close()

    th = threading.Thread(target=run_a)
    th.start()
    time.sleep(6)
    tb0 = time.time()
    st, v, dt = cl.post(b_req)
    tb1 = time.time()
    th.join()
    pre = [t for t in stamps if t < tb0]
    during = [t for t in stamps if tb0 <= t <= tb1]
    after = [t for t in stamps if t > tb1]
    rate = lambda xs: (len(xs) - 1) / (xs[-1] - xs[0]) if len(xs) > 2 and xs[-1] > xs[0] else 0.0
    u = v.get("usage", {}) if st == 200 else {}
    fresh = u.get("prompt_tokens", 0) - u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    note(f"MIXED a_events={len(stamps)} a_rate_alone={rate(pre):.2f} a_rate_during_b={len(during) / max(tb1 - tb0, 1e-9):.2f} a_rate_after={rate(after):.2f} "
         f"a_during_events={len(during)} b_status={st} b_s={tb1 - tb0:.1f} b_fresh_tokens={fresh} b_prefill_tok_s={fresh / max(tb1 - tb0, 1e-9):.2f}")
    check("mixed", st == 200 and len(stamps) > 0 and len(during) > 0, f"b_s={tb1 - tb0:.1f} a_during={len(during)}")


SHARE_TASKS = [
    "In one sentence, what does a mutex protect against?",
    "Name the build rule that applies to step 7 and give its retry count.",
    "In two sentences, explain why a retry limit matters for flaky steps.",
    "Which log code does rule 3 use? Answer with the code only.",
]


def suite_share(cl, a):
    """w26 shared-prefix workload (see the module doc). Prints SHARE lines; checks only status."""
    hosts = [h for h in (a.rss_hosts or "").split(",") if h]
    nonce = a.share_nonce or random.randrange(1 << 30)
    sysm = share_block(nonce, a.share_lines)
    attach = "" if a.share_task_lines <= 0 else "\nAttached build log:\n" + "\n".join(
        f"[{i:05d}] step {i % 97} of build {nonce} finished with code E{(i * 17 + nonce) % 997} after {(i * 13) % 61} s" for i in range(a.share_task_lines))
    task = lambda k, extra="": sysm + [{"role": "user", "content": f"Task {k}: {SHARE_TASKS[k % len(SHARE_TASKS)]}{extra}"}]
    body = lambda msgs, gen: chat(msgs, tools=TOOLS, max_tokens=gen, reasoning_effort="low")
    t_start = time.time()

    def report(name, res):
        st, u, first, total, content = res
        _, h = cl.get("/health")
        rss = rss_mb(hosts, a.rss_key)
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        note(f"SHARE {name} t={time.time() - t_start:.0f}s status={st} prompt={u.get('prompt_tokens')} cached={cached} prefilled={(u.get('prompt_tokens') or 0) - cached} "
             f"first_token_s={first:.1f} total_s={total:.1f} gen={u.get('completion_tokens')} slots={h.get('cached_slots')} live={h.get('active_sequences')} "
             f"cached_mb={h.get('cached_mb')} detail={json.dumps(h.get('cached_detail_mb'))} rss_mb={','.join(map(str, rss))} content={short(content, 80)!r}")
        check(f"share-{name}", st == 200, f"status={st}")

    a1_msgs = task(0, attach)
    a1 = share_stream(cl, body(a1_msgs, a.share_gen))
    report("A1-fresh", a1)
    report("B1-idle-source", share_stream(cl, body(task(1), a.share_gen)))
    a2_msgs = a1_msgs + [{"role": "assistant", "content": a1[4]}, {"role": "user", "content": "Now count from 1 to 120, separated by commas. Output only the numbers."}]
    side = {}

    def during():
        side["c1"] = share_stream(cl, body(task(2), a.share_gen))
        if a.share_retry:
            side["d1"] = share_stream(cl, body(a1_msgs, 8))

    th = threading.Thread(target=during)
    a2 = share_stream(cl, body(a2_msgs, a.share_live_gen), on_first=th.start)
    th.join()
    report("C1-live-source", side["c1"])
    if a.share_retry:
        report("D1-retry-live", side["d1"])
    report("A2-live", a2)


def rss_local():
    """This host's largest quill RSS in MB (rank 0 when the client runs on the rank-0 node), -1 if none."""
    import subprocess
    try:
        r = subprocess.run(["ps", "-o", "rss=", "-C", "quill"], capture_output=True, text=True, timeout=10)
        vals = [int(x) for x in r.stdout.split() if x.isdigit()]
        return round(max(vals) / 1024) if vals else -1
    except (OSError, subprocess.SubprocessError):
        return -1


class Peaks:
    """Polls /health and the local quill RSS every `every` s while a workload runs."""

    def __init__(self, cl, every=1.0):
        self.cl, self.every = cl, every
        self.cached_mb = self.step_mb = 0.0
        self.rss = -1
        self.waiting = 0
        self.stop = threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            try:
                _, h = self.cl.get("/health")
                self.cached_mb = max(self.cached_mb, h.get("cached_mb") or 0.0)
                self.step_mb = max(self.step_mb, (h.get("cached_detail_mb") or {}).get("step") or 0.0)
                self.waiting = max(self.waiting, h.get("waiting") or 0)
            except (OSError, ValueError):
                pass
            self.rss = max(self.rss, rss_local())
            self.stop.wait(self.every)

    def __enter__(self):
        self.th.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.th.join()


def conc_workload(cl, a, hosts, name, bodies, shared):
    """Send `bodies` at the same moment (a thread each, streamed) and report them. `shared`: the
    prefix the bodies have in common (tokens, from the server's own counts afterwards: None)."""
    _, h0 = cl.get("/health")
    res = [None] * len(bodies)
    go = threading.Barrier(len(bodies))
    t0 = [0.0]

    def run(i):
        go.wait()
        if i == 0:
            t0[0] = time.time()
        res[i] = share_stream(cl, bodies[i])

    with Peaks(cl) as pk:
        ths = [threading.Thread(target=run, args=(i,)) for i in range(len(bodies))]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    _, h1 = cl.get("/health")
    rss = rss_mb(hosts, a.rss_key)
    fed = 0
    for i, (st, u, first, total, content) in enumerate(res):
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        pre = (u.get("prompt_tokens") or 0) - cached
        fed += pre
        note(f"CONC {name} req={i} status={st} prompt={u.get('prompt_tokens')} cached={cached} prefilled={pre} first_token_s={first:.1f} total_s={total:.1f} gen={u.get('completion_tokens')} content={short(content, 60)!r}")
    firsts = [r[2] for r in res]
    hp = (h1.get("prefill_tokens") - h0.get("prefill_tokens")) if "prefill_tokens" in h1 and "prefill_tokens" in h0 else None
    note(f"CONC {name} summary n={len(bodies)} all_started_s={max(firsts):.1f} first_token_s={','.join(f'{x:.1f}' for x in firsts)} prefilled_sum={fed} "
         f"health_prefill_tokens={hp} peak_cached_mb={pk.cached_mb} peak_step_mb={pk.step_mb} peak_waiting={pk.waiting} rank0_rss_peak_mb={pk.rss} "
         f"cached_mb_before={h0.get('cached_mb')} cached_mb_after={h1.get('cached_mb')} rss_after_mb={','.join(map(str, rss))}")
    check(f"conc-{name}", all(r[0] == 200 for r in res), f"statuses={[r[0] for r in res]}")
    return res


CONC_TASKS = [
    "In one sentence, what does a mutex protect against?",
    "Name the build rule that applies to step 7 and give its retry count.",
    "In two sentences, explain why a retry limit matters for flaky steps.",
]


def build_log(nonce, lines):
    """A pasted build log of `lines` lines (~22 tokens each)."""
    return "\n".join(f"[{i:05d}] step {i % 97} of build {nonce} finished with code E{(i * 17 + nonce) % 997} after {(i * 13) % 61} s" for i in range(lines))


def suite_shareconc(cl, a):
    """w27 concurrent shared-prefix workloads (see the module doc). Fixed nonces per workload, so
    two servers get the same prompts and no workload shares a prefix with another."""
    hosts = [h for h in (a.rss_hosts or "").split(",") if h]
    only = set(x for x in (a.conc_only or "").split(",") if x)
    want = lambda w: not only or w in only
    gen = a.conc_gen
    body = lambda msgs: chat(msgs, tools=TOOLS, max_tokens=gen, reasoning_effort="low")
    tasks = lambda sysm, k, extra="": [body(sysm + [{"role": "user", "content": f"Task {i}: {CONC_TASKS[i % len(CONC_TASKS)]}{extra}"}]) for i in range(k)]
    t_all = time.time()
    if want("solo12k"):
        conc_workload(cl, a, hosts, "solo12k", tasks(share_block(7101, 405), 1), None)
    if want("b3k2"):
        conc_workload(cl, a, hosts, "b3k2", tasks(share_block(7102, 95), 2), None)
    if want("b3k3"):
        conc_workload(cl, a, hosts, "b3k3", tasks(share_block(7103, 95), 3), None)
    if want("b12k2"):
        conc_workload(cl, a, hosts, "b12k2", tasks(share_block(7104, 405), 2), None)
    if want("b12k3"):
        conc_workload(cl, a, hosts, "b12k3", tasks(share_block(7105, 405), 3), None)
    if want("m12k2"):
        # The same ~12K-token first message (a pasted log) in both: identical prompts.
        sysm = share_block(7106, 20)
        msg = [{"role": "user", "content": "Here is the build log. Which step failed most often?\n" + build_log(7106, 545)}]
        conc_workload(cl, a, hosts, "m12k2", [body(sysm + msg), body(sysm + msg)], None)
    # "noteN" is two tokens: 31 / 78 words share ~66 / ~160 tokens past the block.
    for k, words in (("short64", 31), ("short160", 78)):
        if not want(k):
            continue
        # A ~3K block already cached (warm request), then two tasks that share the block plus a
        # common opening of ~`k` tokens and continue with ~200 tokens each: wait for the other
        # one's prefill to pass the opening, or fork the block and prefill side by side.
        nonce = 7107 if k == "short64" else 7108
        sysm = share_block(nonce, 95)
        conc_workload(cl, a, hosts, f"{k}-warm", [body(sysm + [{"role": "user", "content": "Reply with the single word ready."}])], None)
        opening = " ".join(f"note{i}" for i in range(words))
        tail = lambda tag: " ".join(f"{tag}{i}={(i * 37 + nonce) % 101}" for i in range(60))
        conc_workload(cl, a, hosts, k, [body(sysm + [{"role": "user", "content": f"{opening}\nTask {tag}: summarize these values in one sentence: {tail(tag)}"}]) for tag in ("x", "y")], None)
    note(f"CONC done in {time.time() - t_all:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--suite", default="all", help="all, plain, tools, health, or a comma list")
    ap.add_argument("--effort", default="low", help="reasoning_effort for the tool round trips ('' = model default 0.9)")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--mem-convs", type=int, default=5)
    ap.add_argument("--mem-turns", type=int, default=4)
    ap.add_argument("--mem-tokens", type=int, default=1200, help="approximate tokens of each turn's tool result")
    ap.add_argument("--mem-gen", type=int, default=24)
    ap.add_argument("--mem-max-mb", type=int, default=0)
    ap.add_argument("--mem-order", default="seq", choices=["seq", "rr"])
    ap.add_argument("--mixed-gen", type=int, default=1200, help="max_tokens of the decoding agent in the mixed suite")
    ap.add_argument("--share-lines", type=int, default=120, help="share suite: system block lines (~26 tokens each)")
    ap.add_argument("--share-task-lines", type=int, default=0, help="share suite: extra lines in A1's task (~22 tokens each)")
    ap.add_argument("--share-gen", type=int, default=96, help="share suite: max_tokens of each new task")
    ap.add_argument("--share-live-gen", type=int, default=500, help="share suite: max_tokens of A's streamed second turn")
    ap.add_argument("--share-retry", action="store_true", help="share suite: resend A1 while A2 runs (fork at A1's prompt end)")
    ap.add_argument("--share-nonce", type=int, default=0, help="share suite: fixed nonce (same prompts on two servers)")
    ap.add_argument("--conc-gen", type=int, default=32, help="shareconc suite: max_tokens of each request")
    ap.add_argument("--conc-only", default="", help="shareconc suite: comma list of workloads to run (default all)")
    ap.add_argument("--rss-hosts", default="", help="comma list of other hosts whose quill RSS is read over ssh")
    ap.add_argument("--rss-key", default="~/.ssh/id_cluster")
    a = ap.parse_args()
    a.rss_key = __import__("os").path.expanduser(a.rss_key)
    cl = Client(a.base, a.timeout)
    for _ in range(300):
        try:
            cl.get("/health")
            break
        except OSError:
            time.sleep(2)
    suites = set(a.suite.split(","))
    if suites - {"all", "plain", "tools", "health", "memory", "mixed", "share", "shareconc"}:
        ap.error(f"unknown suite in {a.suite}")
    if suites & {"all", "plain"}:
        suite_plain(cl)
    if suites & {"all", "tools"}:
        suite_tools(cl, a.effort or None)
    if "health" in suites:
        health_during_prefill(cl)
    if "memory" in suites:
        suite_memory(cl, a)
    if "mixed" in suites:
        suite_mixed(cl, a)
    if "share" in suites:
        suite_share(cl, a)
    if "shareconc" in suites:
        suite_shareconc(cl, a)
    ok = all(RESULTS) and RESULTS
    note(f"API result {'PASS' if ok else 'FAIL'} ({sum(RESULTS)}/{len(RESULTS)})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
