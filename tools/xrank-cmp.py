#!/usr/bin/env python3
"""Cross-rank comparison of QUILL_XRANK_HASH=1 output (w31).

usage: python3 -I tools/xrank-cmp.py LOG... [--max 20]

Each LOG holds the `xrank rank=R pos0=P n=N h=... ar=...` lines of one or more ranks (rank 0's
server log, the workers' ~/quill/rank<R>.log; any other text is ignored). Step k of every rank
is the same step (all ranks run the same forwards in the same order).

Reports, per step where something differs:
  - state: the first (layer pass, stage) whose replicated-state hash differs, the odd rank(s)
    (a value held by exactly one rank), and every differing (layer, stage);
  - collectives: a peer's sent digest that differs from the receiver's received digest
    (reduce-scatter: rank r -> owner c; all-gather: owner c -> rank r), and all-reduce /
    all-gather outputs that differ between ranks.
Exit status 0 when every step agrees, 1 otherwise (2 on usage errors).
"""
import re
import sys

STAGES = ["attn-in slot0", "attn-in slot1", "attn-in slot2", "attn-red", "xn", "moe-red",
          "msg0", "msg1", "msg2", "msg3", "cur at layer input", "slot0 after mix", "route",
          "cur after attn"]
NS = len(STAGES)
LINE = re.compile(r"xrank rank=(\d+) pos0=(\d+) n=(\d+) h=(\S+) ar=(\S+)")


def parse_ar(s):
    if s == "-":
        return None
    f = dict(kv.split("=", 1) for kv in s.split(";"))
    rs = [p.split("/") for p in f["rs"].split(":")]
    return {"c": f["c"], "out": f["out"], "rs_sent": [a for a, _ in rs], "rs_recv": [b for _, b in rs],
            "ag": f["ag"], "agr": f["agr"].split(":")}


def where(i, n_layer):
    if i == n_layer * NS:
        return "final state"
    return f"layer {i // NS} {STAGES[i % NS]}"


def main(argv):
    mx = 20
    files = []
    it = iter(argv)
    for a in it:
        if a == "--max":
            mx = int(next(it))
        else:
            files.append(a)
    if not files:
        print(__doc__)
        return 2
    ranks = {}
    for p in files:
        with open(p, errors="replace") as fh:
            for ln in fh:
                m = LINE.search(ln)
                if m:
                    r = int(m.group(1))
                    ranks.setdefault(r, []).append((int(m.group(2)), int(m.group(3)), m.group(4).split(","), parse_ar(m.group(5))))
    rs = sorted(ranks)
    lens = {r: len(ranks[r]) for r in rs}
    n = min(lens.values()) if lens else 0
    print(f"xrank-cmp: ranks {rs} steps {lens}")
    if len(rs) < 2:
        print("xrank-cmp: need at least two ranks")
        return 2
    bad = 0
    odd_count = {r: 0 for r in rs}
    link_bad = {}
    for k in range(n):
        rows = {r: ranks[r][k] for r in rs}
        keys = {(x[0], x[1]) for x in rows.values()}
        if len(keys) != 1:
            print(f"  step {k}: ranks disagree on the step itself {({r: rows[r][:2] for r in rs})}; stopping")
            bad += 1
            break
        pos0, nt = rows[rs[0]][0], rows[rs[0]][1]
        msgs = []
        hv = {r: rows[r][2] for r in rs}
        ref = hv[rs[0]]
        n_layer = (len(ref) - 1) // NS
        if any(hv[r] != ref for r in rs):
            diff = [i for i in range(len(ref)) if len({hv[r][i] for r in rs}) > 1]
            i0 = diff[0]
            vals = {r: hv[r][i0] for r in rs}
            cnt = {}
            for v in vals.values():
                cnt[v] = cnt.get(v, 0) + 1
            odd = [r for r in rs if cnt[vals[r]] == 1 and len(rs) > 2]
            for r in odd:
                odd_count[r] += 1
            msgs.append(f"state: first differing {where(i0, n_layer)}, odd rank(s) {odd}, values {vals}")
            msgs.append(f"    all differing: {[where(i, n_layer) for i in diff][:60]}{' ...' if len(diff) > 60 else ''}")
        ars = {r: rows[r][3] for r in rs}
        if all(a is not None for a in ars.values()):
            outs = {r: ars[r]["out"] for r in rs}
            if len(set(outs.values())) > 1:
                msgs.append(f"collective outputs differ: {outs}")
            for r in rs:
                for c in rs:
                    if r == c:
                        continue
                    sent, got = ars[r]["rs_sent"][c], ars[c]["rs_recv"][r]
                    if sent != got:
                        msgs.append(f"reduce-scatter link {r}->{c}: sent {sent} received {got}")
                        link_bad[(r, c, "rs")] = link_bad.get((r, c, "rs"), 0) + 1
                    sent, got = ars[c]["ag"], ars[r]["agr"][c]
                    if sent != got:
                        msgs.append(f"all-gather link {c}->{r}: sent {sent} received {got}")
                        link_bad[(c, r, "ag")] = link_bad.get((c, r, "ag"), 0) + 1
            calls = {r: ars[r]["c"] for r in rs}
            if len(set(calls.values())) > 1:
                msgs.append(f"collective counts differ: {calls}")
        if msgs:
            bad += 1
            if bad <= mx:
                print(f"  step {k} pos0={pos0} n={nt}:")
                for m in msgs:
                    print(f"    {m}")
    print(f"xrank-cmp: {bad} differing steps of {n}; odd-rank counts {odd_count}; bad links {link_bad or '{}'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
