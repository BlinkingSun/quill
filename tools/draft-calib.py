#!/usr/bin/env python3
"""Price drafter-side proposal rules offline from `spec calib` lines (w19).

usage: python3 -I tools/draft-calib.py [--rules|--conf|--cut] LOG [LOG ...]

The logs come from a server run with QUILL_DRAFT_CALIB=1 (rank 0; QUILL_SPEC_FORCE_GAMMA=4 makes
every step draft, so every position is measured). Each `spec calib` line is one verified column of
a sampled spec step whose drafter sampled: the column's uniform u, the request's T / top_p /
top_k, the drafted token, the target's candidate row and the drafter's row (`id:score`, best
first). The target's draw at that column is sample_token's walk over the target row at u, so any
drafter-side rule can be priced without another run:

--rules (default): column-0 and all-column acceptance of the argmax proposal, of the quantile
         (sampled) proposal at drafter temperature T*c for several c, the maximal-coupling bound
         1 - TV(p', q') at c = 1, the mean top probability of both rows and how often their top
         tokens agree. Column 0 is exact for every rule; later columns condition on the logged
         drafts.
--conf   acceptance of the logged proposals (columns reached) by the drafter's probability of its
         proposal, and by its top probability.
--cut    decode rate (tokens / ms) of fixed gamma 1..4 with a confidence cut at theta (verify the
         proposals before the first one the drafter gives less than theta; an empty prefix is a
         plain step that still paid the draft), with cluster costs: t(k) 121/175/222/265/314 ms
         for k = 1..5 (plain measured 121 ms at ctx ~1000, w18; verify widths from w14), draft
         23 ms.
"""
import collections
import math
import sys

TK = {1: 121.0, 2: 175.0, 3: 222.0, 4: 265.0, 5: 314.0}
DRAFT_MS = 23.0


def probs(row, t, top_p, top_k):
    """sample_token's distribution: softmax at t over the first top_k, top_p prefix, renormalised."""
    k = min(top_k, len(row)) if top_k > 0 else len(row)
    mx = row[0][0]
    pr = [math.exp((s - mx) / t) for s, _ in row[:k]]
    z = sum(pr)
    pr = [p / z for p in pr]
    keep = len(pr)
    if top_p < 1.0:
        acc = 0.0
        for i, p in enumerate(pr):
            acc += p
            if acc >= top_p:
                keep = i + 1
                break
    return pr, keep


def walk(row, t, top_p, top_k, u):
    """sample_token's inverse-CDF walk at the uniform u."""
    if t <= 0 or len(row) == 1:
        return row[0][1]
    pr, keep = probs(row, t, top_p, top_k)
    x = u * sum(pr[:keep])
    for i in range(keep):
        x -= pr[i]
        if x <= 0:
            return row[i][1]
    return row[keep - 1][1]


def dist(row, t, top_p, top_k):
    pr, keep = probs(row, t, top_p, top_k)
    z2 = sum(pr[:keep])
    return {row[i][1]: pr[i] / z2 for i in range(keep)}


def parse_row(txt):
    out = []
    for kv in txt.split(","):
        i, s = kv.split(":")
        out.append((float(s), int(i)))
    return out


def load(paths):
    cols = []
    for path in paths:
        req = 0
        for ln in open(path, errors="replace"):
            # A request's completion line separates requests that reuse a slot and positions.
            if " generated in " in ln:
                req += 1
                continue
            if not ln.startswith("spec calib "):
                continue
            d = dict(kv.split("=", 1) for kv in ln[len("spec calib "):].split())
            cols.append(dict(key=(path, req, int(d["slot"]), int(d["pos"])), col=int(d["col"]), u=float(d["u"]), t=float(d["t"]), top_p=float(d["top_p"]),
                             top_k=int(d["top_k"]), draft=int(d["draft"]), target=parse_row(d["target"]), drow=parse_row(d["drow"])))
    return cols


def by_step(cols):
    steps = collections.defaultdict(list)
    for c in cols:
        steps[c["key"]].append(c)
    for cs in steps.values():
        cs.sort(key=lambda c: c["col"])
    return steps


def rules(cols):
    scales = [1.0, 0.85, 0.7, 0.5, 0.3, 0.1]
    groups = collections.defaultdict(list)
    for c in cols:
        groups[(c["t"], c["top_p"], c["top_k"])].append(c)
    for key in sorted(groups):
        for name, sel in (("col0", [c for c in groups[key] if c["col"] == 0]), ("all", groups[key])):
            n = len(sel)
            if not n:
                continue
            acc = collections.Counter()
            tv = p1t = p1d = same = 0.0
            for c in sel:
                t, tp, tk, u = c["t"], c["top_p"], c["top_k"], c["u"]
                tgt = walk(c["target"], t, tp, tk, u)
                acc["argmax"] += c["drow"][0][1] == tgt
                for sc in scales:
                    acc[sc] += walk(c["drow"], t * sc, tp, tk, u) == tgt
                p, q = dist(c["target"], t, tp, tk), dist(c["drow"], t, tp, tk)
                tv += 1 - 0.5 * sum(abs(p.get(x, 0) - q.get(x, 0)) for x in set(p) | set(q))
                p1t += max(p.values())
                p1d += max(q.values())
                same += c["target"][0][1] == c["drow"][0][1]
            print(f"T={key[0]} top_p={key[1]} top_k={key[2]} {name}: n={n} argmax {acc['argmax'] / n:.3f} | quantile " +
                  " ".join(f"c{sc}:{acc[sc] / n:.3f}" for sc in scales) +
                  f" | 1-TV {tv / n:.3f} | top prob target {p1t / n:.3f} draft {p1d / n:.3f} | same top {same / n:.3f}")


def conf(cols):
    edges = [0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
    tabs = {"q(proposal)": collections.defaultdict(lambda: [0, 0]), "q(top)": collections.defaultdict(lambda: [0, 0])}
    for cs in by_step(cols).values():
        for c in cs:
            t, tp, tk, u = c["t"], c["top_p"], c["top_k"], c["u"]
            ok = c["draft"] == walk(c["target"], t, tp, tk, u)
            q = dist(c["drow"], t, tp, tk)
            for name, v in (("q(proposal)", q.get(c["draft"], 0.0)), ("q(top)", max(q.values()))):
                b = next(i for i in range(len(edges) - 1) if edges[i] <= v < edges[i + 1])
                tabs[name][(t, b)][0] += ok
                tabs[name][(t, b)][1] += 1
            if not ok:
                break
    for name, d in tabs.items():
        for t in sorted({k[0] for k in d}):
            cells = [f"[{edges[b]:.2f},{min(edges[b + 1], 1):.2f}):{d[(t, b)][0]}/{d[(t, b)][1]}={d[(t, b)][0] / d[(t, b)][1]:.2f}" for b in range(len(edges) - 1) if d[(t, b)][1]]
            print(f"T={t} by {name}: " + " ".join(cells))


def cut(cols):
    per_t = collections.defaultdict(list)
    for cs in by_step(cols).values():
        info = []
        for c in cs:
            t, tp, tk, u = c["t"], c["top_p"], c["top_k"], c["u"]
            info.append((dist(c["drow"], t, tp, tk).get(c["draft"], 0.0), c["draft"] == walk(c["target"], t, tp, tk, u)))
        per_t[cs[0]["t"]].append(info)
    thetas = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
    for t, ss in sorted(per_t.items()):
        print(f"T={t}: {len(ss)} steps; plain {1000 / TK[1]:.2f} tok/s")
        for g in (1, 2, 3, 4):
            row = []
            for th in thetas:
                tok = ms = 0.0
                for info in ss:
                    n = 0
                    while n < min(g, len(info)) and info[n][0] >= th:
                        n += 1
                    a = 0
                    while a < n and info[a][1]:
                        a += 1
                    tok += a + 1
                    ms += DRAFT_MS + TK[n + 1]
                row.append(f"th{th}:{1000 * tok / ms:.2f}")
            print(f"  gamma {g}: " + " ".join(row))


def main(argv):
    mode = "--rules"
    if argv and argv[0].startswith("--"):
        mode, argv = argv[0], argv[1:]
    if not argv:
        print(__doc__)
        return 2
    cols = load(argv)
    {"--rules": rules, "--conf": conf, "--cut": cut}[mode](cols)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
