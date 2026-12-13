#!/usr/bin/env python3
"""Greedy reference completion from a running llama-server, with top-k probabilities.

usage: ref_complete.py <server_url> <comma-separated token ids> <n_predict> [n_probs]
Prints the generated token ids and, for each step, the top-k (token:prob) list.
"""
import json
import sys
import urllib.request

url, toks, n = sys.argv[1], [int(t) for t in sys.argv[2].split(",")], int(sys.argv[3])
k = int(sys.argv[4]) if len(sys.argv) > 4 else 5
body = {
    "prompt": toks,
    "n_predict": n,
    "temperature": 0,
    "top_k": 1,
    "n_probs": k,
    "cache_prompt": False,
    "return_tokens": True,
    "post_sampling_probs": False,
}
req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=3600))
print("generated:", ",".join(str(t) for t in r.get("tokens", [])))
for step in r.get("completion_probabilities", []):
    tops = step.get("top_logprobs") or step.get("probs") or []
    parts = []
    for t in tops:
        tid = t.get("id", t.get("tok_str"))
        p = t.get("prob")
        if p is None and "logprob" in t:
            import math
            p = math.exp(t["logprob"])
        parts.append(f"{tid}:{p:.4f}")
    print("top:", " ".join(parts))
print("timings:", json.dumps(r.get("timings", {})))
