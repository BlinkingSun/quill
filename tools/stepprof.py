#!/usr/bin/env python3
"""Aggregate `stepprof` lines (QUILL_STEP_PROF=1, every rank) into a phase profile (w23).

usage: python3 -I tools/stepprof.py LOG [--from P] [--to P] [--min-n N] [--rank R]

Takes rank R's steps (default 0) whose first position pos0 is in [from, to) and at least --min-n tokens
(default 2: prefill chunks, not decode), and prints ms per token for each phase plus the
wall time and the side-thread wall time of the overlapped all-reduces, so a range such as 8192..10240 of one long prompt is the cost of 2048 new tokens
appended to a cached 8192-token context.
"""
import re
import sys

NAMES = ["embed", "attn-prep (mix/ctrl/norm)", "attn-proj", "attn-core", "attn-wo", "allreduce-attn",
         "post-attn", "ffn-prep", "moe-router", "moe-experts", "allreduce-moe", "post-ffn+logits"]


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(2)
    path = args[0]
    lo, hi, min_n, rank = 0, 1 << 62, 2, 0
    i = 1
    while i < len(args):
        if args[i] == "--from":
            lo = int(args[i + 1]); i += 2
        elif args[i] == "--to":
            hi = int(args[i + 1]); i += 2
        elif args[i] == "--rank":
            rank = int(args[i + 1]); i += 2
        elif args[i] == "--min-n":
            min_n = int(args[i + 1]); i += 2
        else:
            sys.exit(f"unknown arg {args[i]}")
    ntok, wall, steps, ar_ms, ar_n = 0, 0.0, 0, 0.0, 0
    ph = [0.0] * len(NAMES)
    for ln in open(path, errors="replace"):
        m = re.search(r"stepprof rank=(\d+) pos0=(\d+) n=(\d+) ms=([\d.]+)((?: p\d+=[\d.]+)*)", ln)
        if not m or int(m.group(1)) != rank:
            continue
        pos0, n, ms = int(m.group(2)), int(m.group(3)), float(m.group(4))
        if n < min_n or not (lo <= pos0 < hi):
            continue
        steps += 1
        ntok += n
        wall += ms
        for k, v in re.findall(r" p(\d+)=([\d.]+)", m.group(5)):
            if int(k) < len(ph):
                ph[int(k)] += float(v)
        a = re.search(r" ar_ms=([\d.]+) ar_n=(\d+)", ln)
        if a:
            ar_ms += float(a.group(1))
            ar_n += int(a.group(2))
    if ntok == 0:
        sys.exit("no matching stepprof lines")
    print(f"rank {rank}: steps {steps}, tokens {ntok}, positions [{lo}, {min(hi, 1 << 40)}): {ntok / (wall / 1e3):.2f} tok/s")
    print(f"  {'wall ms/token':>28}: {wall / ntok:7.2f}")
    for name, v in zip(NAMES, ph):
        print(f"  {name:>28}: {v / ntok:7.2f}")
    print(f"  {'sum of phases':>28}: {sum(ph) / ntok:7.2f}")
    if ar_n:
        print(f"  overlapped all-reduces: {ar_n / steps:.0f} per step, {ar_ms / ar_n:.2f} ms each (side-thread wall), {ar_ms / ntok:.2f} ms/token")


if __name__ == "__main__":
    main()
