#!/usr/bin/env python3
"""Coding-agent soak for the Quill OpenAI-compatible server (stdlib only; Python >= 3.8).

Drives the server the way a coding agent does: a real tool loop (read_file, list_dir, grep,
write_file, edit_file, run_tests) over a small scratch Python project, many turns per job, the
full history sent back each turn, sampled and greedy requests, streaming and not, one or two
agents at once, large tool results, a conversation pushed past the context, client disconnects
and idle gaps. Every request is logged as one JSON line; a side thread polls /health.

    python3 tools/agent-soak.py --base http://127.0.0.1:8080 --out DIR [--hours 3.2]
    python3 tools/agent-soak.py --base ... --out DIR --only fix_bug,explain   (quick check)
    python3 tools/agent-soak.py --summary DIR                                 (tables from logs)

All file tools are confined to a per-job sandbox under DIR/sandbox; paths that escape it are
refused. run_tests runs `python3 -m unittest` inside the sandbox with a timeout.

Logs in DIR: requests.jsonl (one line per HTTP request), jobs.jsonl (one line per job),
health.jsonl (5 s polls), events.log, transcripts/<job>.json (full message history).
"""
import argparse
import http.client
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

LOCK = threading.Lock()
OUT = "."
STOP = threading.Event()


def now():
    return time.time()


def stamp():
    return time.strftime("%H:%M:%S")


def log_event(msg):
    line = f"{stamp()} {msg}"
    with LOCK:
        print(line, flush=True)
        with open(os.path.join(OUT, "events.log"), "a") as f:
            f.write(line + "\n")


def append_jsonl(name, obj):
    with LOCK:
        with open(os.path.join(OUT, name), "a") as f:
            f.write(json.dumps(obj) + "\n")


# --------------------------------------------------------------------------------------------
# The scratch project
# --------------------------------------------------------------------------------------------

PROJECT = {
    "README.md": """# shoplib

A tiny shop library: money helpers, an inventory, orders, statistics and a text report.
Run the tests with `python3 -m unittest discover -s tests -t .` from the project root.
""",
    "shoplib/__init__.py": '"""shoplib: a tiny shop library used by the agent soak."""\n',
    "shoplib/money.py": '''"""Money helpers. Amounts are floats in dollars, rounded to cents."""


def round_money(x):
    """Round to cents, half away from zero."""
    sign = -1 if x < 0 else 1
    return sign * int(abs(x) * 100 + 0.5) / 100


def apply_discount(price, pct):
    """Price after a percentage discount, e.g. apply_discount(80, 25) == 60.0."""
    if not 0 <= pct <= 100:
        raise ValueError("pct must be in [0, 100]")
    return round_money(price * pct / 100)


def add_tax(price, rate):
    """Price plus tax at `rate` (0.07 = 7%)."""
    return round_money(price * (1 + rate))
''',
    "shoplib/inventory.py": '''"""A simple in-memory inventory keyed by SKU."""


def _check_qty(qty):
    if not isinstance(qty, int):
        raise TypeError("quantity must be an int")
    if qty <= 0:
        raise ValueError("quantity must be positive")
    return qty


class Inventory:
    def __init__(self):
        self._stock = {}

    def add(self, sku, qty):
        _check_qty(qty)
        self._stock[sku] = self._stock.get(sku, 0) + qty

    def remove(self, sku, qty):
        _check_qty(qty)
        have = self._stock.get(sku, 0)
        if qty > have:
            raise ValueError(f"only {have} of {sku} in stock")
        self._stock[sku] = have - qty

    def stock(self, sku):
        return self._stock.get(sku, 0)

    def skus(self):
        return sorted(k for k, v in self._stock.items() if v > 0)
''',
    "shoplib/orders.py": '''"""Orders: lines of (sku, unit price, quantity)."""
from shoplib.money import apply_discount, round_money


def _check_qty(qty):
    if not isinstance(qty, int):
        raise TypeError("quantity must be an int")
    if qty <= 0:
        raise ValueError("quantity must be positive")
    return qty


class Order:
    def __init__(self, customer):
        self.customer = customer
        self.lines = []

    def add_line(self, sku, unit_price, qty):
        _check_qty(qty)
        self.lines.append((sku, unit_price, qty))


def calc_total(order, discount_pct=0):
    """Sum of the order lines after an optional percentage discount."""
    subtotal = sum(price * qty for _, price, qty in order.lines)
    if discount_pct:
        subtotal = apply_discount(subtotal, discount_pct)
    return round_money(subtotal)
''',
    "shoplib/stats.py": '''"""Small statistics helpers."""


def mean(values):
    if not values:
        raise ValueError("mean of an empty list")
    return sum(values) / len(values)


def variance(values):
    m = mean(values)
    return sum((v - m) ** 2 for v in values) / len(values)
''',
    "shoplib/textutil.py": '''"""Text helpers for reports."""
import re


def slugify(s):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s.strip().lower())
    return s.strip("-")


def pad_right(s, width):
    return s + " " * max(0, width - len(s))
''',
    "shoplib/report.py": '''"""Plain-text sales report."""
from shoplib.orders import calc_total
from shoplib.stats import mean
from shoplib.textutil import pad_right


def build_report(orders):
    """One line per order (customer, total) and a final average line."""
    lines = []
    totals = []
    for o in orders:
        t = calc_total(o)
        totals.append(t)
        lines.append(pad_right(o.customer, 12) + f"{t:10.2f}")
    if totals:
        lines.append(pad_right("average", 12) + f"{mean(totals):10.2f}")
    return "\\n".join(lines)
''',
    "tests/__init__.py": "",
    "tests/test_money.py": '''import unittest

from shoplib.money import add_tax, apply_discount, round_money


class MoneyTest(unittest.TestCase):
    def test_round(self):
        self.assertEqual(round_money(0.125), 0.13)
        self.assertEqual(round_money(-0.375), -0.38)

    def test_discount(self):
        self.assertEqual(apply_discount(80, 25), 60.0)
        self.assertEqual(apply_discount(19.99, 0), 19.99)

    def test_tax(self):
        self.assertEqual(add_tax(100, 0.07), 107.0)


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_inventory.py": '''import unittest

from shoplib.inventory import Inventory


class InventoryTest(unittest.TestCase):
    def test_add_remove(self):
        inv = Inventory()
        inv.add("A1", 5)
        inv.remove("A1", 2)
        self.assertEqual(inv.stock("A1"), 3)
        self.assertEqual(inv.skus(), ["A1"])

    def test_bad_qty(self):
        inv = Inventory()
        with self.assertRaises(ValueError):
            inv.add("A1", 0)
        with self.assertRaises(TypeError):
            inv.add("A1", 1.5)


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_orders.py": '''import unittest

from shoplib.orders import Order, calc_total


class OrdersTest(unittest.TestCase):
    def test_total(self):
        o = Order("ann")
        o.add_line("A1", 10.0, 2)
        o.add_line("B2", 5.5, 1)
        self.assertEqual(calc_total(o), 25.5)

    def test_bad_qty(self):
        o = Order("bob")
        with self.assertRaises(ValueError):
            o.add_line("A1", 1.0, -1)


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_stats.py": '''import unittest

from shoplib.stats import mean, variance


class StatsTest(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_variance(self):
        self.assertEqual(variance([1, 1, 1]), 0)


if __name__ == "__main__":
    unittest.main()
''',
    "tests/test_report.py": '''import unittest

from shoplib.orders import Order
from shoplib.report import build_report


class ReportTest(unittest.TestCase):
    def test_report(self):
        a = Order("ann")
        a.add_line("A1", 10.0, 1)
        b = Order("bob")
        b.add_line("B2", 20.0, 1)
        text = build_report([a, b])
        self.assertIn("ann", text)
        self.assertIn("average", text)
        self.assertIn("15.00", text)


if __name__ == "__main__":
    unittest.main()
''',
}

ADJ = ["Titanium", "Copper", "Walnut", "Granite", "Velvet", "Cobalt", "Amber", "Maple", "Onyx", "Linen",
       "Bamboo", "Quartz", "Saffron", "Indigo", "Pewter", "Juniper", "Basalt", "Cedar", "Ivory", "Slate"]
NOUN = ["Spork", "Kettle", "Lantern", "Ladle", "Trowel", "Whisk", "Mallet", "Funnel", "Sieve", "Skillet",
        "Chisel", "Bucket", "Grater", "Pitcher", "Spatula", "Hammock", "Compass", "Thimble", "Tongs", "Rake"]


def big_module(seed, nfuncs, needle=None):
    """A deterministic generated module of `nfuncs` small product functions (~85 tokens each)."""
    rnd = random.Random(seed)
    out = [f'"""Generated product catalog, part {seed}. Do not edit by hand."""\n\n']
    names = [(a, n) for a in ADJ for n in NOUN]
    rnd.shuffle(names)
    for i in range(nfuncs):
        a, n = names[i % len(names)]
        if needle and i == nfuncs * 3 // 5:
            a, n = needle
        fn = f"sku_{a.lower()}_{n.lower()}_{i}"
        code = f"{a[:3].upper()}-{n[:3].upper()}-{rnd.randint(1000, 9999)}"
        price = rnd.randint(199, 9999) / 100
        out.append(
            f"def {fn}():\n"
            f'    """Return the SKU code for the product named \'{a} {n}\' (list price {price:.2f})."""\n'
            f"    weight_g = {rnd.randint(20, 4000)}\n"
            f"    return \"{code}\"\n\n\n")
    return "".join(out)


def needle_code(seed, nfuncs, needle):
    src = big_module(seed, nfuncs, needle)
    m = re.search(r"product named '%s %s'.*?\n.*?\n    return \"([^\"]+)\"" % needle, src)
    return m.group(1) if m else None


BIG_FUNCS = 190          # ~10K tokens: the "big tool result" case
NEEDLE = ("Titanium", "Spork")


BUG = "    return round_money(price * pct / 100)\n"
FIXED = "    return round_money(price * (100 - pct) / 100)\n"


def make_project(root, with_big=False, with_parts=False, buggy=False):
    """The scratch project. Only the fix_bug job gets the apply_discount bug (a failing test);
    every other job starts from a green suite."""
    for rel, text in PROJECT.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if rel == "shoplib/money.py" and not buggy:
            text = text.replace(BUG, FIXED)
        with open(p, "w") as f:
            f.write(text)
    if with_big:
        os.makedirs(os.path.join(root, "data"), exist_ok=True)
        with open(os.path.join(root, "data", "big_catalog.py"), "w") as f:
            f.write(big_module(7, BIG_FUNCS, NEEDLE))
    if with_parts:
        os.makedirs(os.path.join(root, "data"), exist_ok=True)
        for k in range(1, 5):
            with open(os.path.join(root, "data", f"part{k}.py"), "w") as f:
                f.write(big_module(100 + k, BIG_FUNCS + 10 * k))


# --------------------------------------------------------------------------------------------
# Tools (confined to the sandbox)
# --------------------------------------------------------------------------------------------

def tool_spec(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


TOOLS = [
    tool_spec("read_file", "Read a text file in the workspace and return its contents.",
              {"path": {"type": "string", "description": "Path relative to the workspace root"}}, ["path"]),
    tool_spec("list_dir", "List the entries of a directory in the workspace (directories end with /).",
              {"path": {"type": "string", "description": "Directory relative to the workspace root; default ."}}, []),
    tool_spec("grep", "Search files in the workspace for a regular expression. Returns file:line: text for each match.",
              {"pattern": {"type": "string", "description": "Python regular expression"},
               "path": {"type": "string", "description": "File or directory to search; default ."}}, ["pattern"]),
    tool_spec("write_file", "Create or overwrite a file in the workspace with the given content.",
              {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    tool_spec("edit_file", "Replace an exact string in a file. old_string must occur exactly once in the file.",
              {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}},
              ["path", "old_string", "new_string"]),
    tool_spec("run_tests", "Run the project's unit tests (python3 -m unittest) and return the output.",
              {"target": {"type": "string", "description": "Optional test module, e.g. tests.test_stats"}}, []),
]
TOOL_REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}
MAX_RESULT = 120_000   # characters; a coding agent caps tool output too


class Sandbox:
    def __init__(self, root):
        self.root = os.path.realpath(root)

    def resolve(self, path):
        if not isinstance(path, str) or path == "":
            path = "."
        p = os.path.realpath(os.path.join(self.root, path))
        if p != self.root and not p.startswith(self.root + os.sep):
            raise PermissionError(f"path {path!r} is outside the workspace")
        return p

    def rel(self, p):
        return os.path.relpath(p, self.root)

    def call(self, name, args):
        try:
            fn = getattr(self, "t_" + name)
        except AttributeError:
            return f"error: unknown tool {name!r}"
        try:
            out = fn(**args)
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}"
        except (OSError, ValueError, PermissionError, re.error) as e:
            return f"error: {e}"
        if len(out) > MAX_RESULT:
            out = out[:MAX_RESULT] + f"\n... [truncated, {len(out) - MAX_RESULT} more characters]"
        return out

    def t_read_file(self, path):
        with open(self.resolve(path)) as f:
            return f.read()

    def t_list_dir(self, path="."):
        p = self.resolve(path)
        ents = []
        for e in sorted(os.listdir(p)):
            if e == "__pycache__":
                continue
            ents.append(e + ("/" if os.path.isdir(os.path.join(p, e)) else ""))
        return "\n".join(ents) or "(empty)"

    def t_grep(self, pattern, path="."):
        rx = re.compile(pattern)
        p = self.resolve(path)
        files = []
        if os.path.isfile(p):
            files = [p]
        else:
            for d, dirs, fs in os.walk(p):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                files += [os.path.join(d, f) for f in sorted(fs) if not f.endswith(".pyc")]
        hits = []
        for fp in files:
            try:
                with open(fp) as f:
                    for i, line in enumerate(f, 1):
                        if rx.search(line):
                            hits.append(f"{self.rel(fp)}:{i}: {line.rstrip()}")
                            if len(hits) >= 200:
                                return "\n".join(hits) + "\n... (200 matches shown)"
            except UnicodeDecodeError:
                continue
        return "\n".join(hits) or "(no matches)"

    def t_write_file(self, path, content):
        p = self.resolve(path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(content)
        return f"wrote {len(content)} characters to {self.rel(p)}"

    def t_edit_file(self, path, old_string, new_string):
        p = self.resolve(path)
        with open(p) as f:
            text = f.read()
        n = text.count(old_string) if old_string else 0
        if n != 1:
            return f"error: old_string occurs {n} times in {self.rel(p)} (must be exactly once)"
        with open(p, "w") as f:
            f.write(text.replace(old_string, new_string, 1))
        return f"edited {self.rel(p)}"

    def t_run_tests(self, target=""):
        cmd = [sys.executable, "-m", "unittest"]
        if target:
            if not re.fullmatch(r"[A-Za-z0-9_.]+", target):
                return "error: target must be a dotted module name"
            cmd.append(target)
        else:
            cmd += ["discover", "-s", "tests", "-t", "."]
        try:
            r = subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=60,
                               env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        except subprocess.TimeoutExpired:
            return "error: tests timed out after 60 s"
        out = (r.stdout + r.stderr)[-6000:]
        return f"exit code {r.returncode}\n{out}"

    def tests_pass(self):
        r = self.t_run_tests()
        return r.startswith("exit code 0"), r


# --------------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------------

SYSTEM = ("You are a coding agent working inside a small Python project (the workspace). Use the tools to "
          "inspect and change files; paths are relative to the workspace root. Make the smallest correct "
          "change, run the tests when you change code, and when the task is done reply with a short summary "
          "and no tool calls.")


def read(sb, rel):
    try:
        with open(os.path.join(sb.root, rel)) as f:
            return f.read()
    except OSError:
        return ""


def py_files(sb):
    out = {}
    for d, dirs, fs in os.walk(sb.root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                out[sb.rel(p)] = read(sb, sb.rel(p))
    return out


def check_fix_bug(sb, answer):
    ok, out = sb.tests_pass()
    unchanged = read(sb, "tests/test_money.py") == PROJECT["tests/test_money.py"]
    return ok and unchanged, f"tests_pass={ok} test_file_unchanged={unchanged}"


def check_add_function(sb, answer):
    ok, _ = sb.tests_pass()
    probe = ("from shoplib.stats import median\n"
             "assert median([3, 1, 2]) == 2\nassert median([4, 1, 3, 2]) == 2.5\n"
             "try:\n    median([])\n    raise SystemExit(3)\nexcept ValueError:\n    pass\nprint('ok')\n")
    r = subprocess.run([sys.executable, "-c", probe], cwd=sb.root, capture_output=True, text=True, timeout=30,
                       env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    works = r.returncode == 0
    tested = "median" in read(sb, "tests/test_stats.py")
    return ok and works and tested, f"tests_pass={ok} median_works={works} test_added={tested}"


def check_rename(sb, answer):
    ok, _ = sb.tests_pass()
    files = py_files(sb)
    left = [f for f, t in files.items() if "calc_total" in t]
    defined = "def order_total" in files.get("shoplib/orders.py", "")
    return ok and not left and defined, f"tests_pass={ok} calc_total_left={left} order_total_defined={defined}"


def check_explain(sb, answer):
    files = py_files(sb)
    unchanged = all(files.get(k) in (v, v.replace(BUG, FIXED)) for k, v in PROJECT.items() if k.endswith(".py"))
    a = (answer or "").lower()
    mentions = "build_report" in a and ("calc_total" in a or "orders" in a) and ("mean" in a or "stats" in a)
    return unchanged and mentions, f"files_unchanged={unchanged} mentions_modules={mentions}"


def check_refactor(sb, answer):
    ok, _ = sb.tests_pass()
    v = read(sb, "shoplib/validation.py")
    inv, orde = read(sb, "shoplib/inventory.py"), read(sb, "shoplib/orders.py")
    has = "def check_quantity" in v
    used = "check_quantity" in inv and "check_quantity" in orde
    dup_gone = "def _check_qty" not in inv and "def _check_qty" not in orde
    return ok and has and used and dup_gone, f"tests_pass={ok} helper={has} used_by_both={used} duplicates_removed={dup_gone}"


NEEDLE_CODE = needle_code(7, BIG_FUNCS, NEEDLE)


def check_bigfile(sb, answer):
    a = answer or ""
    return NEEDLE_CODE in a, f"needle={NEEDLE_CODE} found={NEEDLE_CODE in a}"


def check_longctx(sb, answer):
    return bool(answer), "answered" if answer else "no answer (see the job's end reason)"


JOBS = {
    "fix_bug": ("The test suite has a failing test. Run the tests, find the bug and fix it in the source code "
                "(do not change the tests). Make sure all tests pass.", check_fix_bug, {}),
    "add_function": ("Add a function median(values) to shoplib/stats.py. It returns the median of a non-empty list of "
                     "numbers (the mean of the two middle values when the length is even) and raises ValueError on an "
                     "empty list. Add unit tests for it to tests/test_stats.py and run the tests.", check_add_function, {}),
    "rename": ("Rename the function calc_total to order_total everywhere in the project: its definition, every call "
               "site and the tests. Then run the tests.", check_rename, {}),
    "explain": ("Explain what shoplib/report.py does and how it uses the other modules of the project. Do not change "
                "any files.", check_explain, {}),
    "refactor": ("shoplib/inventory.py and shoplib/orders.py both contain the same quantity validation (_check_qty). "
                 "Move it into a new module shoplib/validation.py as a function check_quantity(qty), use it from both "
                 "modules and delete the duplicates. Keep the behaviour identical and run the tests.", check_refactor, {}),
    "bigfile": ("data/big_catalog.py is a large generated module. Read it and tell me which function returns the SKU "
                "code for the product named 'Titanium Spork', and what that SKU code is.", check_bigfile, {"big": True}),
    "longctx": ("Read data/part1.py, data/part2.py, data/part3.py and data/part4.py one at a time, in that order (one "
                "read_file call per turn). After reading all four, tell me how many functions each file defines.",
                check_longctx, {"parts": True}),
}

# Request configurations a client sends. T > 0 always with top_p 0.95 (what clients send).
CONFIGS = [
    {"temperature": 0.7, "top_p": 0.95, "stream": True, "max_tokens": None, "send_reasoning": False},
    {"temperature": 1.0, "top_p": 0.95, "stream": False, "max_tokens": 8192, "send_reasoning": True},
    {"temperature": 0.0, "stream": False, "max_tokens": None, "send_reasoning": False},
    {"temperature": 0.6, "top_p": 0.95, "stream": True, "max_tokens": 6144, "send_reasoning": True, "effort": "medium"},
    {"temperature": 0.8, "top_p": 0.95, "stream": False, "max_tokens": None, "send_reasoning": False},
    {"temperature": 0.0, "stream": True, "max_tokens": 8192, "send_reasoning": True, "effort": "low"},
]


# --------------------------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------------------------

class Api:
    def __init__(self, base, timeout):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.timeout = timeout

    def conn(self, timeout=None):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)

    def health(self):
        t0 = now()
        c = self.conn(timeout=10)
        try:
            c.request("GET", "/health")
            r = c.getresponse()
            body = r.read()
            return r.status, json.loads(body), now() - t0
        finally:
            c.close()

    def chat(self, body):
        """POST /v1/chat/completions. Returns a dict with status, message, finish, usage, ttft, wall,
        nchunks, error, raw_markers (for anomaly checks)."""
        t0 = now()
        res = {"status": None, "message": None, "finish": None, "usage": None, "ttft": None, "wall": None,
               "nchunks": 0, "error": None}
        c = self.conn()
        try:
            c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            res["status"] = r.status
            if not body.get("stream") or r.status != 200:
                data = r.read()
                try:
                    v = json.loads(data)
                except ValueError:
                    v = {"raw": data.decode("utf-8", "replace")[:2000]}
                if r.status == 200:
                    ch = v["choices"][0]
                    res["message"], res["finish"], res["usage"] = ch.get("message"), ch.get("finish_reason"), v.get("usage")
                else:
                    res["error"] = v
            else:
                content, reasoning, calls, n = "", "", {}, 0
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
                    if ev.get("error"):
                        res["error"] = ev["error"]
                    if ev.get("usage"):
                        res["usage"] = ev["usage"]
                    for ch in ev.get("choices", []):
                        d = ch.get("delta", {})
                        if res["ttft"] is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                            res["ttft"] = now() - t0
                        content += d.get("content") or ""
                        reasoning += d.get("reasoning_content") or ""
                        for tc in d.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            if tc.get("type"):
                                slot["type"] = tc["type"]
                            f = tc.get("function") or {}
                            slot["function"]["name"] += f.get("name") or ""
                            slot["function"]["arguments"] += f.get("arguments") or ""
                        if ch.get("finish_reason"):
                            res["finish"] = ch["finish_reason"]
                res["nchunks"] = n
                msg = {"role": "assistant", "content": content or None}
                if reasoning:
                    msg["reasoning_content"] = reasoning
                if calls:
                    msg["tool_calls"] = [calls[i] for i in sorted(calls)]
                res["message"] = msg
        except (OSError, http.client.HTTPException, ValueError) as e:
            res["error"] = {"exception": f"{type(e).__name__}: {e}"}
        finally:
            c.close()
            res["wall"] = now() - t0
        return res


MARKERS = re.compile(r"<\|[a-z_0-9]+\|>")
TEXT_CALL = re.compile(r'("name"\s*:\s*"(read_file|list_dir|grep|write_file|edit_file|run_tests)")|'
                       r'\b(read_file|list_dir|write_file|edit_file|run_tests)\s*\(\s*["{]|content_invoke_tool')
# A tool block whose name is not declared (or whose JSON did not parse) comes back as content text.
JSON_CALL = re.compile(r'^\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"(args|arguments)"')


def validate(msg, finish):
    """Tool-call validity and content anomalies of one assistant message."""
    out = {"n_calls": 0, "bad_calls": [], "anomalies": []}
    if not msg:
        out["anomalies"].append("no message")
        return out
    calls = msg.get("tool_calls") or []
    out["n_calls"] = len(calls)
    ids = set()
    for c in calls:
        f = c.get("function") or {}
        name = f.get("name")
        why = []
        if name not in TOOL_REQUIRED:
            why.append(f"unknown tool {name!r}")
        try:
            a = json.loads(f.get("arguments") or "")
            if not isinstance(a, dict):
                why.append("arguments not an object")
            elif name in TOOL_REQUIRED:
                miss = [k for k in TOOL_REQUIRED[name] if k not in a]
                if miss:
                    why.append(f"missing {miss}")
        except ValueError:
            why.append("arguments not JSON: " + (f.get("arguments") or "")[:120])
        if not c.get("id"):
            why.append("no id")
        elif c["id"] in ids:
            why.append("duplicate id")
        ids.add(c.get("id"))
        if why:
            out["bad_calls"].append({"name": name, "why": why})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if MARKERS.search(content):
        out["anomalies"].append("marker in content: " + MARKERS.search(content).group(0))
    if MARKERS.search(reasoning):
        out["anomalies"].append("marker in reasoning: " + MARKERS.search(reasoning).group(0))
    if not calls and not content.strip():
        out["anomalies"].append(f"empty content and no tool calls (finish={finish})")
    if not calls and JSON_CALL.search(content):
        out["anomalies"].append("call body returned as content: " + JSON_CALL.search(content).group(1))
    elif not calls and TEXT_CALL.search(content):
        out["anomalies"].append("tool call written as text in content")
    if calls and finish != "tool_calls":
        out["anomalies"].append(f"tool calls with finish={finish}")
    if not calls and finish == "tool_calls":
        out["anomalies"].append("finish=tool_calls without tool calls")
    return out


# --------------------------------------------------------------------------------------------
# The agent loop
# --------------------------------------------------------------------------------------------

JOB_SEQ = [0]


def next_job_id(kind):
    with LOCK:
        JOB_SEQ[0] += 1
        return f"j{JOB_SEQ[0]:03d}-{kind}"


def run_job(api, kind, cfg, agent, phase, idle_after=None, max_turns=25, first_user=None):
    jid = next_job_id(kind)
    task, checker, opts = JOBS[kind]
    root = os.path.join(OUT, "sandbox", jid)
    make_project(root, with_big=opts.get("big", False) or first_user is not None, with_parts=opts.get("parts", False),
                 buggy=kind == "fix_bug")
    sb = Sandbox(root)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": first_user or task}]
    log_event(f"[{agent}] job {jid} start cfg={json.dumps(cfg)}")
    t_job = now()
    prev = None          # (prompt_tokens, completion_tokens) of this agent's previous turn
    answer, end = None, "max_turns"
    nreq = 0
    for turn in range(1, max_turns + 1):
        if STOP.is_set():
            end = "stopped"
            break
        if idle_after and turn == idle_after + 1:
            log_event(f"[{agent}] {jid} idle 300 s before turn {turn}")
            time.sleep(300)
        body = {"model": "inkling-2-mini", "messages": messages, "tools": TOOLS, "temperature": cfg["temperature"]}
        if cfg.get("top_p"):
            body["top_p"] = cfg["top_p"]
        if cfg.get("max_tokens"):
            body["max_tokens"] = cfg["max_tokens"]
        if cfg.get("effort"):
            body["reasoning_effort"] = cfg["effort"]
        if cfg["stream"]:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        approx_chars = len(json.dumps(messages))
        t_send = now()
        res = None
        for attempt in range(4):
            res = api.chat(body)
            nreq += 1
            transient = res["status"] is None or res["status"] >= 500
            if not transient:
                break
            log_event(f"[{agent}] {jid} turn {turn} attempt {attempt + 1}: status={res['status']} error={json.dumps(res['error'])[:300]}")
            rec_error(jid, agent, turn, res, t_send)
            time.sleep(30 * (attempt + 1))
            t_send = now()
        u = res["usage"] or {}
        v = validate(res["message"], res["finish"]) if res["status"] == 200 else {"n_calls": 0, "bad_calls": [], "anomalies": []}
        pt, ct, cached = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cached_tokens")
        cts = u.get("completion_time_s")
        prefill_s = (res["wall"] - cts) if (cts is not None and res["wall"]) else None
        rec = {
            "t": t_send, "job": jid, "kind": kind, "agent": agent, "phase": phase, "turn": turn,
            "cfg": {k: cfg.get(k) for k in ("temperature", "top_p", "stream", "max_tokens", "send_reasoning", "effort")},
            "status": res["status"], "error": res["error"], "finish": res["finish"], "wall": res["wall"], "ttft": res["ttft"],
            "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct, "completion_time_s": cts,
            "prefill_s": prefill_s, "nchunks": res["nchunks"], "n_messages": len(messages), "body_chars": approx_chars,
            "prev_prompt_tokens": prev[0] if prev else None, "prev_completion_tokens": prev[1] if prev else None,
            "n_calls": v["n_calls"], "bad_calls": v["bad_calls"], "anomalies": v["anomalies"],
            "content_len": len((res["message"] or {}).get("content") or ""),
            "reasoning_len": len((res["message"] or {}).get("reasoning_content") or ""),
            "idle_before": 300 if (idle_after and turn == idle_after + 1) else 0,
        }
        append_jsonl("requests.jsonl", rec)
        tag = ""
        if prev and cached is not None and cached < prev[0]:
            tag = f" CACHE-MISS(prev prompt {prev[0]})"
        log_event(f"[{agent}] {jid} t{turn} status={res['status']} finish={res['finish']} prompt={pt} cached={cached} "
                  f"gen={ct} wall={res['wall']:.1f}s gen_s={cts} ttft={res['ttft'] and round(res['ttft'], 1)} "
                  f"calls={v['n_calls']} bad={len(v['bad_calls'])} anom={v['anomalies']}{tag}")
        if res["status"] != 200:
            end = f"http {res['status']}: {json.dumps(res['error'])[:300]}"
            break
        prev = (pt or 0, ct or 0)
        msg = res["message"] or {}
        calls = msg.get("tool_calls") or []
        hist = {"role": "assistant", "content": msg.get("content")}
        if cfg.get("send_reasoning") and msg.get("reasoning_content"):
            hist["reasoning_content"] = msg["reasoning_content"]
        if calls:
            hist["tool_calls"] = calls
        messages.append(hist)
        if not calls:
            answer = msg.get("content")
            end = "answered" if res["finish"] == "stop" else f"finish={res['finish']}"
            break
        for c in calls:
            f = c.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("not an object")
                result = sb.call(f.get("name"), args)
            except ValueError as e:
                result = f"error: arguments are not valid JSON ({e})"
            messages.append({"role": "tool", "tool_call_id": c.get("id"), "content": result})
    ok, detail = checker(sb, answer)
    jrec = {"job": jid, "kind": kind, "agent": agent, "phase": phase, "cfg": cfg, "turns": turn, "requests": nreq,
            "end": end, "success": ok, "detail": detail, "seconds": now() - t_job, "answer": (answer or "")[:600],
            "t_start": t_job}
    append_jsonl("jobs.jsonl", jrec)
    os.makedirs(os.path.join(OUT, "transcripts"), exist_ok=True)
    with open(os.path.join(OUT, "transcripts", jid + ".json"), "w") as f:
        json.dump(messages, f, indent=1)
    log_event(f"[{agent}] job {jid} end={end} success={ok} {detail} turns={turn} {now() - t_job:.0f}s")
    return jrec


def rec_error(jid, agent, turn, res, t):
    append_jsonl("requests.jsonl", {"t": t, "job": jid, "agent": agent, "turn": turn, "status": res["status"],
                                    "error": res["error"], "wall": res["wall"], "retry": True})


# --------------------------------------------------------------------------------------------
# One-off probes: disconnects, overflow
# --------------------------------------------------------------------------------------------

def wait_idle(api, limit=30.0):
    t0 = now()
    h = {}
    while now() - t0 < limit:
        try:
            _, h, _ = api.health()
        except OSError:
            h = {}
        if h.get("active_sequences") == 0:
            return True, h, now() - t0
        time.sleep(0.25)
    return False, h, now() - t0


def probe_disconnect(api, stream):
    name = "disconnect-stream" if stream else "disconnect"
    body = json.dumps({"model": "inkling-2-mini", "messages": [{"role": "user", "content":
                       "Write a 2000-word essay on the history of CNC machining."}], "temperature": 0.7, "top_p": 0.95,
                       "stream": stream, "reasoning_effort": "low"}).encode()
    t0 = now()
    s = socket.create_connection((api.host, api.port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    got = b""
    if stream:
        s.settimeout(300)
        while got.count(b"data: ") < 8 and now() - t0 < 300:
            d = s.recv(65536)
            if not d:
                break
            got += d
    else:
        time.sleep(20)
    s.close()
    held = now() - t0
    idle, h, settle = wait_idle(api)
    t1 = now()
    res = api.chat({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Reply with the single word ok."}],
                    "max_tokens": 200, "reasoning_effort": "low"})
    rec = {"t": t0, "probe": name, "held_s": held, "sse_events": got.count(b"data: "), "idle_after": idle, "settle_s": settle,
           "health": h, "next_status": res["status"], "next_wall": now() - t1, "next_content": (res["message"] or {}).get("content")}
    append_jsonl("probes.jsonl", rec)
    log_event(f"probe {name}: held {held:.1f}s events={rec['sse_events']} idle_after={idle} settle={settle:.2f}s "
              f"next status={res['status']} in {rec['next_wall']:.1f}s")
    return rec


def probe_overflow(api, ctx):
    """A single user message far past the context: must be a fast, clean 400."""
    text = big_module(55, 900)   # ~45K tokens
    res = api.chat({"model": "inkling-2-mini", "messages": [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Summarize this file:\n" + text}], "tools": TOOLS, "temperature": 0.7})
    rec = {"t": now(), "probe": "overflow", "chars": len(text), "status": res["status"], "wall": res["wall"], "error": res["error"]}
    append_jsonl("probes.jsonl", rec)
    log_event(f"probe overflow: status={res['status']} in {res['wall']:.1f}s error={json.dumps(res['error'])[:200]}")
    return rec


# --------------------------------------------------------------------------------------------
# Health poller
# --------------------------------------------------------------------------------------------

def health_loop(api, period=5.0):
    while not STOP.is_set():
        t0 = now()
        rec = {"t": t0}
        try:
            st, h, lat = api.health()
            rec.update(h)
            rec.update(http=st, lat=lat)
        except (OSError, ValueError, http.client.HTTPException) as e:
            rec.update(http=None, lat=None, error=f"{type(e).__name__}: {e}")
        append_jsonl("health.jsonl", rec)
        STOP.wait(max(0.0, period - (now() - t0)))


# --------------------------------------------------------------------------------------------
# Soak plan
# --------------------------------------------------------------------------------------------

ROTATION = ["fix_bug", "add_function", "rename", "explain", "refactor", "bigfile"]


class Picker:
    def __init__(self):
        self.i = 0

    def next(self):
        with LOCK:
            i = self.i
            self.i += 1
        kind = ROTATION[i % len(ROTATION)]
        cfg = dict(CONFIGS[(i + i // len(ROTATION)) % len(CONFIGS)])
        return kind, cfg


def agent_until(api, picker, name, phase, t_until, first=None):
    if first:
        first()
    while now() < t_until and not STOP.is_set():
        kind, cfg = picker.next()
        try:
            run_job(api, kind, cfg, name, phase)
        except Exception as e:   # keep the soak alive; the trace goes to the log
            log_event(f"[{name}] job crashed in the client: {type(e).__name__}: {e}")
            time.sleep(10)


def shared_prefix_pair(api, phase):
    """Two agents start at the same moment with the same long first message (system + the big
    file inline) and different questions at its end."""
    src = big_module(7, BIG_FUNCS, NEEDLE)
    qs = ["Which function returns the SKU code for the product named 'Titanium Spork', and what is the code? Answer from the text above; you may use the tools.",
          "How many functions in the text above have a list price over 90.00? Estimate if needed; you may use the tools."]
    out = []

    def go(i):
        cfg = dict(CONFIGS[0] if i == 0 else CONFIGS[4])
        out.append(run_job(api, "bigfile", cfg, f"P{i}", phase, max_turns=6,
                           first_user="Here is data/big_catalog.py:\n\n" + src + "\n\n" + qs[i]))

    ths = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for th in ths:
        th.start()
        time.sleep(1.0)
    for th in ths:
        th.join()
    return out


def soak(api, hours, ctx):
    t0 = now()
    t_end = t0 + hours * 3600
    picker = Picker()
    log_event(f"soak start: {hours} h, until {time.strftime('%H:%M:%S', time.localtime(t_end))}")
    probe_overflow(api, ctx)
    probe_disconnect(api, stream=True)
    probe_disconnect(api, stream=False)

    def seg(minutes):
        return min(t_end, now() + minutes * 60)

    # 1. single agent; one job idles 5 min between turns 2 and 3
    kind, cfg = "add_function", dict(CONFIGS[0])
    run_job(api, kind, cfg, "A", "single", idle_after=2)
    agent_until(api, picker, "A", "single", seg(45))
    # 2. two agents, starting with the shared-prefix pair
    if now() < t_end:
        shared_prefix_pair(api, "dual")
        t_until = seg(35)
        b = threading.Thread(target=agent_until, args=(api, picker, "B", "dual", t_until))
        b.start()
        agent_until(api, picker, "A", "dual", t_until)
        b.join()
    # 3. single: the context-overflow conversation, then the rotation
    if now() < t_end:
        probe_disconnect(api, stream=True)
        run_job(api, "longctx", dict(CONFIGS[4]), "A", "single")
        agent_until(api, picker, "A", "single", seg(30))
    # 4. two agents again
    if now() < t_end:
        t_until = seg(35)
        b = threading.Thread(target=agent_until, args=(api, picker, "B", "dual", t_until))
        b.start()
        agent_until(api, picker, "A", "dual", t_until)
        b.join()
    # 5. single to the end, with a last disconnect pair
    if now() < t_end:
        probe_disconnect(api, stream=False)
        agent_until(api, picker, "A", "single", t_end)
    probe_disconnect(api, stream=True)
    log_event(f"soak end after {(now() - t0) / 3600:.2f} h")


# --------------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------------

def load(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def summary(d):
    reqs = [r for r in load(os.path.join(d, "requests.jsonl")) if not r.get("retry")]
    retries = [r for r in load(os.path.join(d, "requests.jsonl")) if r.get("retry")]
    jobs = load(os.path.join(d, "jobs-recheck.jsonl")) or load(os.path.join(d, "jobs.jsonl"))
    health = load(os.path.join(d, "health.jsonl"))
    probes = load(os.path.join(d, "probes.jsonl"))
    ok = [r for r in reqs if r["status"] == 200]
    p = print
    if reqs:
        span = (max(r["t"] + (r["wall"] or 0) for r in reqs) - min(r["t"] for r in reqs)) / 3600
        p(f"requests {len(reqs)} (200: {len(ok)}, other: {len(reqs) - len(ok)}, retried transient: {len(retries)}) over {span:.2f} h")
    p(f"prompt tokens {sum(r['prompt_tokens'] or 0 for r in ok)}, cached {sum(r['cached_tokens'] or 0 for r in ok)}, "
      f"prefilled {sum((r['prompt_tokens'] or 0) - (r['cached_tokens'] or 0) for r in ok)}, generated {sum(r['completion_tokens'] or 0 for r in ok)}")
    fin = {}
    for r in ok:
        fin[r["finish"]] = fin.get(r["finish"], 0) + 1
    p(f"finish reasons {fin}")
    bad = [r for r in ok if r["bad_calls"]]
    anom = [r for r in ok if r["anomalies"]]
    ncalls = sum(r["n_calls"] for r in ok)
    p(f"tool calls {ncalls}, invalid {sum(len(r['bad_calls']) for r in ok)}; requests with anomalies {len(anom)}")
    why = {}
    for r in ok:
        for b in r["bad_calls"]:
            k = f"{b['name']}: {'; '.join(b['why'])}"[:90]
            why[k] = why.get(k, 0) + 1
    for k, n in sorted(why.items(), key=lambda x: -x[1]):
        p(f"  invalid x{n}: {k}")
    kinds = {}
    for r in anom:
        for a in r["anomalies"]:
            k = a.split(":")[0]
            kinds[k] = kinds.get(k, 0) + 1
    p(f"anomaly kinds {kinds}")
    for r in [r for r in reqs if r["status"] != 200]:
        p(f"  non-200: {r['job']} t{r['turn']} status={r['status']} wall={r['wall']:.1f} error={json.dumps(r['error'])[:200]}")
    # Prefill / decode by fresh-prefill size and context.
    p("\nprefill tok/s by fresh tokens (prompt - cached), single-agent requests only:")
    bins = [(0, 256), (256, 1024), (1024, 4096), (4096, 12000), (12000, 40000)]
    for lo, hi in bins:
        xs = [((r["prompt_tokens"] - r["cached_tokens"]) / r["prefill_s"]) for r in ok if r["phase"] == "single" and r["prefill_s"] and r["prefill_s"] > 0.5
              and lo <= r["prompt_tokens"] - r["cached_tokens"] < hi]
        if xs:
            p(f"  fresh {lo:>5}-{hi:<5} n={len(xs):3d} median {pct(xs, 0.5):6.1f} p10 {pct(xs, 0.1):6.1f} p90 {pct(xs, 0.9):6.1f}")
    p("decode tok/s by context (prompt tokens), single-agent, completion >= 32 tokens:")
    for lo, hi in [(0, 4096), (4096, 8192), (8192, 16384), (16384, 24576), (24576, 33000)]:
        for samp in (False, True):
            xs = [r["completion_tokens"] / r["completion_time_s"] for r in ok if r["phase"] == "single" and r["completion_time_s"]
                  and r["completion_tokens"] >= 32 and lo <= r["prompt_tokens"] < hi and ((r["cfg"]["temperature"] or 0) > 0) == samp]
            if xs:
                p(f"  ctx {lo:>5}-{hi:<5} {'sampled' if samp else 'greedy '} n={len(xs):3d} median {pct(xs, 0.5):5.2f} p10 {pct(xs, 0.1):5.2f} p90 {pct(xs, 0.9):5.2f}")
    # Two agents share every step: a prefill chunk of one rides in the other's decode steps.
    p("by phase (all requests): decode tok/s median, prefill tok/s median (fresh >= 64), wall p50/p90:")
    for ph in sorted({r["phase"] for r in ok}):
        xs = [r for r in ok if r["phase"] == ph]
        dec = [r["completion_tokens"] / r["completion_time_s"] for r in xs if r["completion_time_s"] and r["completion_tokens"] >= 32]
        pre = [(r["prompt_tokens"] - r["cached_tokens"]) / r["prefill_s"] for r in xs if r["prefill_s"] and r["prefill_s"] > 0.5
               and r["prompt_tokens"] - r["cached_tokens"] >= 64]
        p(f"  {ph:7s} n={len(xs):3d} decode {pct(dec, 0.5):5.2f} (n={len(dec)}) prefill {pct(pre, 0.5):5.1f} (n={len(pre)}) "
          f"wall {pct([r['wall'] for r in xs], 0.5):.1f}/{pct([r['wall'] for r in xs], 0.9):.1f}s")
    tt = [r["ttft"] for r in ok if r["ttft"] is not None]
    p(f"ttft (streaming) n={len(tt)} p50 {pct(tt, 0.5):.1f}s p90 {pct(tt, 0.9):.1f}s max {max(tt) if tt else float('nan'):.1f}s")
    w = [r["wall"] for r in ok]
    p(f"request wall n={len(w)} p50 {pct(w, 0.5):.1f}s p90 {pct(w, 0.9):.1f}s max {max(w) if w else float('nan'):.1f}s")
    # Cache reuse per turn.
    turns = [r for r in ok if r["prev_prompt_tokens"]]
    miss = [r for r in turns if (r["cached_tokens"] or 0) < r["prev_prompt_tokens"]]
    p(f"\ncache: follow-up turns {len(turns)}, cached >= previous prompt in {len(turns) - len(miss)}, misses {len(miss)}")
    for r in miss:
        p(f"  miss {r['job']} t{r['turn']} agent={r['agent']} phase={r['phase']} prompt={r['prompt_tokens']} cached={r['cached_tokens']} prev_prompt={r['prev_prompt_tokens']}")
    # Where each follow-up's reuse ended: the whole previous turn (prompt + every generated
    # token; the history re-rendered exactly as generated), the previous prompt's checkpoint
    # (the history differs inside the generated part: reasoning dropped or re-tokenized), or less.
    p("  reuse class per follow-up turn (full = previous prompt + all its generated tokens):")
    for sr in (False, True):
        xs = [r for r in turns if r["cfg"].get("send_reasoning") == sr]
        if not xs:
            continue
        full = [r for r in xs if r["cached_tokens"] >= r["prev_prompt_tokens"] + (r["prev_completion_tokens"] or 0)]
        part = [r for r in xs if r["prev_prompt_tokens"] <= r["cached_tokens"] < r["prev_prompt_tokens"] + (r["prev_completion_tokens"] or 0)]
        lost = sum(r["prev_prompt_tokens"] + (r["prev_completion_tokens"] or 0) - r["cached_tokens"] for r in part)
        fresh = [r["prompt_tokens"] - r["cached_tokens"] for r in xs]
        p(f"    send_reasoning={sr}: full {len(full)}, prompt-checkpoint {len(part)} ({lost} generated tokens not reused in all; "
          f"without reasoning_content these are mostly the dropped reasoning, absent from the new prompt), "
          f"less {len(xs) - len(full) - len(part)}; fresh (prefilled) tokens per turn median {pct(fresh, 0.5)} p90 {pct(fresh, 0.9)}, "
          f"total {sum(fresh)}")
    firsts = [r for r in ok if r["turn"] == 1]
    if firsts:
        p(f"  first turns {len(firsts)}: cached median {pct([r['cached_tokens'] or 0 for r in firsts], 0.5)} of prompt median "
          f"{pct([r['prompt_tokens'] for r in firsts], 0.5)} (a new conversation re-prefills the shared system prompt + tools)")
    # Final answers that are a tool-call body (an undeclared tool, or JSON that did not parse).
    tdir = os.path.join(d, "transcripts")
    bodies = []
    if os.path.isdir(tdir):
        for fn in sorted(os.listdir(tdir)):
            with open(os.path.join(tdir, fn)) as f:
                msgs = json.load(f)
            for m in msgs:
                c = m.get("content") or ""
                if m.get("role") == "assistant" and not m.get("tool_calls") and JSON_CALL.search(c):
                    bodies.append((fn[:-5], JSON_CALL.search(c).group(1), c[:160]))
    p(f"assistant messages that are a call body returned as content: {len(bodies)}")
    for b in bodies:
        p(f"  {b[0]} name={b[1]!r} {b[2]!r}")
    # Jobs.
    p(f"\njobs {len(jobs)}, succeeded {sum(1 for j in jobs if j['success'])}")
    for key in ("send_reasoning", "stream", "temperature"):
        vals = sorted({str(j["cfg"].get(key)) for j in jobs})
        p(f"  by {key}: " + ", ".join(f"{v}: {sum(1 for j in jobs if str(j['cfg'].get(key)) == v and j['success'])}/"
                                       f"{sum(1 for j in jobs if str(j['cfg'].get(key)) == v)}" for v in vals))
    by = {}
    for j in jobs:
        by.setdefault(j["kind"], []).append(j)
    for k, js in sorted(by.items()):
        p(f"  {k:13s} {sum(1 for j in js if j['success'])}/{len(js)}  turns {[j['turns'] for j in js]} ends {[j['end'][:30] for j in js]}")
    # Health.
    lat = [h["lat"] for h in health if h.get("lat") is not None]
    fails = [h for h in health if h.get("http") != 200]
    p(f"\nhealth polls {len(health)}, failed {len(fails)}, latency p50 {pct(lat, 0.5) * 1000:.1f} ms p99 {pct(lat, 0.99) * 1000:.1f} ms max {max(lat) * 1000 if lat else float('nan'):.1f} ms")
    for f_ in fails[:20]:
        p(f"  health fail at {time.strftime('%H:%M:%S', time.localtime(f_['t']))}: {f_.get('error')}")
    # w24 servers report the bytes the KV budget counts (every slot) and the budget.
    mem = [h for h in health if isinstance(h.get("cached_mb"), (int, float))]
    if mem:
        top = max(mem, key=lambda h: h["cached_mb"])
        p(f"counted cache: peak {top['cached_mb']:.0f} MB of budget {top.get('budget_mb')} MB at {time.strftime('%H:%M:%S', time.localtime(top['t']))} "
          f"(cached_tokens {top.get('cached_tokens')}, live_tokens {top.get('live_tokens')}, by kind {json.dumps(top.get('cached_detail_mb'))})")
    for pr in probes:
        p(f"probe {json.dumps(pr)[:300]}")


def recheck(d):
    jobs = load(os.path.join(d, "jobs.jsonl"))
    tmp = os.path.join(d, "recheck")
    out = []
    for j in jobs:
        src = os.path.join(d, "sandbox", j["job"])
        if not os.path.isdir(src):
            print(f"{j['job']}: no sandbox")
            continue
        dst = os.path.join(tmp, j["job"])
        if os.path.exists(dst):
            os.rename(dst, dst + f".old{int(now())}")
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "data"))
        sb = Sandbox(dst)
        touched = read(sb, "shoplib/money.py") != PROJECT["shoplib/money.py"]
        if j["kind"] != "fix_bug" and not touched:
            with open(os.path.join(dst, "shoplib/money.py"), "w") as f:
                f.write(PROJECT["shoplib/money.py"].replace(BUG, FIXED))
        # jobs.jsonl keeps 600 characters of the answer; the transcript has all of it.
        answer = j.get("answer")
        tp = os.path.join(d, "transcripts", j["job"] + ".json")
        if os.path.exists(tp) and j["end"] == "answered":
            with open(tp) as f:
                last = json.load(f)[-1]
            if last.get("role") == "assistant" and not last.get("tool_calls"):
                answer = last.get("content") or answer
        ok, detail = JOBS[j["kind"]][1](sb, answer)
        out.append(dict(j, success=ok, detail=detail, money_touched=touched, success_logged=j["success"]))
        print(f"{j['job']:22s} {j['kind']:12s} logged={j['success']!s:5s} recheck={ok!s:5s} money_touched={touched!s:5s} {detail}")
    with open(os.path.join(d, "jobs-recheck.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"recheck: {sum(1 for r in out if r['success'])}/{len(out)} succeeded (logged {sum(1 for r in out if r['success_logged'])})")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--hours", type=float, default=3.2)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--timeout", type=float, default=3000)
    ap.add_argument("--only", help="comma list of job kinds to run once each (quick check), or probes: overflow,disconnect")
    ap.add_argument("--cfg", type=int, default=0, help="CONFIGS index for --only")
    ap.add_argument("--summary", help="print tables from a soak directory and exit")
    ap.add_argument("--recheck", help="re-run the job checkers on a soak directory's sandboxes (writes jobs-recheck.jsonl)")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return
    if a.recheck:
        recheck(a.recheck)
        return
    if not a.base or not a.out:
        ap.error("--base and --out are required")
    OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    api = Api(a.base, a.timeout)
    hp = threading.Thread(target=health_loop, args=(api,), daemon=True)
    hp.start()
    try:
        if a.only:
            for k in a.only.split(","):
                if k == "overflow":
                    probe_overflow(api, a.ctx)
                elif k == "disconnect":
                    probe_disconnect(api, True)
                    probe_disconnect(api, False)
                elif k == "shared":
                    shared_prefix_pair(api, "check")
                else:
                    run_job(api, k, dict(CONFIGS[a.cfg]), "A", "check")
        else:
            soak(api, a.hours, a.ctx)
    finally:
        STOP.set()
        hp.join(timeout=10)
    summary(OUT)


if __name__ == "__main__":
    main()
