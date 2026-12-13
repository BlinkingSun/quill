#!/usr/bin/env python3
"""Summarise `tools/pi-bench.sh --serve-bench` server logs (w18).

usage: python3 -I tools/serve-bench-ana.py [--seeds S1,S2,..] NAME=LOG [NAME=LOG ...]

For each run and request (in completion order): prompt / reused / generated tokens, decode
tok/s (the server's own line: generated / time from the first token), finish reason, and, with
QUILL_SERVE_IDS=1, whether the emitted ids equal the first run's ids for the same request.
With QUILL_SPEC_TRACE=1 it adds the spec steps of each request: accepted drafts per step,
per-position acceptance p1..p7 (position i is a trial only when every earlier draft was
accepted), the gamma mix, copy (wide) and longer verifies, and the mean verify ms by width.

--seeds: the seeds of the sampled requests, in order. Every emitted token consumes one draw of
the request's xorshift stream, so column i of a verify at cache position pos (prompt length P)
uses draw pos - P + 1 + i; the script reconstructs each verified column's uniform and prints
acceptance by uniform bucket (how much a gamma rule that knows the next uniforms could gain).
"""
import collections
import json
import re
import sys

EDGES = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0001]
MASK = (1 << 64) - 1


def uniforms(seed, n):
    x = (seed | 1) & MASK
    out = []
    for _ in range(n):
        x ^= (x << 13) & MASK
        x ^= x >> 7
        x ^= (x << 17) & MASK
        out.append((x >> 11) / float(1 << 53))
    return out


def parse(path):
    reqs, cur, ids = [], [], {}
    for ln in open(path, errors="replace"):
        if ln.startswith("spec strace "):
            cur.append(dict(kv.split("=", 1) for kv in ln[len("spec strace "):].split()))
            continue
        m = re.search(r"(chat|completion) prompt (\d+) \(reused (\d+)\) in ([\d.]+)s, (\d+) generated in ([\d.]+)s \(([\d.]+) tok/s\), (\w+)", ln)
        if m:
            reqs.append(dict(prompt=int(m.group(2)), reused=int(m.group(3)), n=int(m.group(5)), tok_s=float(m.group(7)), finish=m.group(8), steps=cur))
            cur = []
            continue
        m = re.match(r"serve ids job=(\d+) prompt=(\d+) n=(\d+) finish=(\w+) ids=(.*)$", ln.strip())
        if m:
            ids[int(m.group(1))] = m.group(5)
    return reqs, ids


def spec_stats(steps):
    n = len(steps)
    acc = sum(int(s["accepted"]) for s in steps)
    drafts = sum(int(s["drafts"]) for s in steps)
    an, ad = [0] * 16, [0] * 16
    for s in steps:
        d, a = int(s["drafts"]), int(s["accepted"])
        for i in range(min(d, a + 1)):
            ad[i] += 1
            an[i] += int(i < a)
    vms = collections.defaultdict(list)
    for s in steps:
        vms[int(s["drafts"]) + 1].append(float(s["verify_ms"]))
    return (f"steps {n} (sampled {sum(int(s.get('sample', '0')) for s in steps)}) acc/step {acc / n:.2f} "
            f"drafts/step {drafts / n:.2f} accept {acc / max(drafts, 1):.3f} "
            f"p1-7 {[round(an[i] / ad[i], 3) if ad[i] else None for i in range(7)]} "
            f"gamma {dict(sorted(collections.Counter(int(s['gamma']) for s in steps).items()))} "
            f"wide {sum(int(s['wide']) for s in steps)} ext {sum(int(s['ext']) for s in steps)} "
            f"draft_ms {sum(float(s['draft_ms']) for s in steps) / n:.2f}\n"
            f"      verify ms by k { {k: round(sum(v) / len(v), 1) for k, v in sorted(vms.items())} }")


def by_uniform(reqs, seeds):
    sampled = [r for r in reqs if any(s.get("sample") == "1" for s in r["steps"])]
    tot = collections.defaultdict(lambda: [0, 0])
    lines = []
    for k, r in enumerate(sampled[: len(seeds)]):
        U = uniforms(seeds[k], r["n"] + 64)
        b = collections.defaultdict(lambda: [0, 0])
        for s in r["steps"]:
            if s.get("sample") != "1":
                continue
            m0 = int(s["pos"]) - r["prompt"] + 1
            d, a = int(s["drafts"]), int(s["accepted"])
            for i in range(min(d, a + 1)):
                u = U[m0 + i]
                j = next(q for q in range(len(EDGES) - 1) if EDGES[q] <= u < EDGES[q + 1])
                for t in (b, tot):
                    t[j][0] += int(i < a)
                    t[j][1] += 1
        lines.append((k, b))
    fmt = lambda b: " ".join(f"[{EDGES[j]:.2f},{min(EDGES[j + 1], 1):.2f}):{b[j][0]}/{b[j][1]}={b[j][0] / max(b[j][1], 1):.2f}" for j in range(len(EDGES) - 1))
    for k, b in lines:
        print(f"  sampled request {k} (seed {seeds[k]}): {fmt(b)}")
    print(f"  all sampled: {fmt(tot)}")


def main(argv):
    seeds = []
    if argv and argv[0] == "--seeds":
        seeds = [int(x) for x in argv[1].split(",")]
        argv = argv[2:]
    runs = [(a.split("=", 1)[0], parse(a.split("=", 1)[1])) for a in argv]
    if not runs:
        print(__doc__)
        return 2
    ref_ids = runs[0][1][1]
    for name, (reqs, ids) in runs:
        print(f"== {name}: {len(reqs)} requests")
        for i, r in enumerate(reqs):
            same = ""
            if name != runs[0][0] and (i + 1) in ids and (i + 1) in ref_ids:
                a, b = ids[i + 1].split(","), ref_ids[i + 1].split(",")
                if a == b:
                    same = " ids==ref"
                else:
                    k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                    same = f" IDS DIFFER (first at {k}, n {len(a)} vs {len(b)})"
            print(f"  {i + 1}: prompt {r['prompt']} reused {r['reused']} gen {r['n']} {r['tok_s']:.2f} tok/s {r['finish']}{same}")
            if r["steps"]:
                print("      " + spec_stats(r["steps"]))
        if seeds:
            by_uniform(reqs, seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
