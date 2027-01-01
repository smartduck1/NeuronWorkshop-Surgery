#!/usr/bin/env python3
"""6-Probe Real-World Executable Debugging Benchmark (`eval_q4_debug_bench.py`) for Qwen4-35B-A3B.

Measures true debugging ability (broken code + failing test/traceback -> diagnose root cause ->
output fixed ```python``` block verified against strict unit tests + hidden edge cases).
Read-only against whatever active/specified loop adapter is passed!
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _nw.authorize()

import argparse
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_stress_bench_v2 import _extract_code, _run_py_tests, _stream_chat


DEBUG_PROBES: List[Dict[str, Any]] = [
    {
        "id": "DBG1_bsearch_infinite",
        "prompt": (
            "Debug and fix this broken Python function. It hangs (infinite loop) on `last_le([1, 3, 5], 4)` "
            "and returns the wrong index when all elements exceed `target`.\n"
            "```python\n"
            "def last_le(nums, target):\n"
            "    \"\"\"Return index of rightmost element <= target, or -1 if none.\"\"\"\n"
            "    lo, hi = 0, len(nums) - 1\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if nums[mid] <= target:\n"
            "            lo = mid\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return lo if nums[lo] <= target else -1\n"
            "```\n"
            "State the exact root cause in 1-2 lines, verify with `<py>+<exec>` if helpful, and output the fixed ```python``` block."
        ),
        "tests": (
            "assert last_le([], 5) == -1\n"
            "assert last_le([1, 3, 5], 4) == 1\n"
            "assert last_le([1, 3, 5], 0) == -1\n"
            "assert last_le([1, 3, 3, 3, 5], 3) == 3\n"
            "assert last_le([2], 2) == 0\n"
            "assert last_le([2], 1) == -1\n"
            "assert last_le([1, 2, 3], 99) == 2\n"
        ),
    },
    {
        "id": "DBG2_mutable_graph_alias",
        "prompt": (
            "Debug and fix this broken Python path finder. Calling it twice leaks nodes from the first call "
            "into the second call, and branching paths corrupt each other's lists:\n"
            "```python\n"
            "def all_simple_paths(graph, start, goal, path=[]):\n"
            "    path.append(start)\n"
            "    if start == goal:\n"
            "        return [path]\n"
            "    out = []\n"
            "    for nxt in sorted(graph.get(start, [])):\n"
            "        if nxt not in path:\n"
            "            out.extend(all_simple_paths(graph, nxt, goal, path))\n"
            "    return out\n"
            "```\n"
            "Fix ALL bugs and output one clean ```python``` block."
        ),
        "tests": (
            "g = {'A': ['B', 'C'], 'B': ['D'], 'C': ['D'], 'D': []}\n"
            "assert all_simple_paths(g, 'A', 'D') == [['A', 'B', 'D'], ['A', 'C', 'D']]\n"
            "assert all_simple_paths(g, 'B', 'D') == [['B', 'D']]\n"
            "g2 = {'A': ['B', 'C'], 'B': ['C', 'D'], 'C': ['B', 'D'], 'D': []}\n"
            "assert all_simple_paths(g2, 'A', 'D') == [['A', 'B', 'C', 'D'], ['A', 'B', 'D'], ['A', 'C', 'B', 'D'], ['A', 'C', 'D']]\n"
        ),
    },
    {
        "id": "DBG3_expr_unary_prec",
        "prompt": (
            "Debug and fix this broken recursive-descent arithmetic evaluator `eval_expr(s: str) -> float` "
            "(NO `eval`/`exec`/`ast`). It fails on `--5`, `-(3 + 4) * -2 + 1.5`, and `10 - 3 - 2` (returns 9 instead of 5!):\n"
            "```python\n"
            "import re\n"
            "def eval_expr(s: str) -> float:\n"
            "    toks = re.findall(r'\\d+(?:\\.\\d+)?|[+\\-*/()]', s)\n"
            "    i = 0\n"
            "    def expr():\n"
            "        nonlocal i\n"
            "        v = term()\n"
            "        if i < len(toks) and toks[i] in ('+', '-'):\n"
            "            op = toks[i]; i += 1\n"
            "            r = expr()\n"
            "            return v + r if op == '+' else v - r\n"
            "        return v\n"
            "    def term():\n"
            "        nonlocal i\n"
            "        v = atom()\n"
            "        if i < len(toks) and toks[i] in ('*', '/'):\n"
            "            op = toks[i]; i += 1\n"
            "            r = term()\n"
            "            return v * r if op == '*' else v / r\n"
            "        return v\n"
            "    def atom():\n"
            "        nonlocal i\n"
            "        if toks[i] == '(':\n"
            "            i += 1; v = expr(); i += 1; return v\n"
            "        v = float(toks[i]); i += 1; return v\n"
            "    return expr()\n"
            "```\n"
            "Fix left-associativity (`-`, `/`), unary `+`/`-` (including `--5`, `-(-3)`), and syntax validation. "
            "Verify with `<py>+<exec>` and output one ```python``` block."
        ),
        "tests": (
            "assert abs(eval_expr('10 - 3 - 2') - 5.0) < 1e-6\n"
            "assert abs(eval_expr('24 / 6 / 2') - 2.0) < 1e-6\n"
            "assert abs(eval_expr('3 + 4 * 2 / (1 - 5)') - 1.0) < 1e-6\n"
            "assert abs(eval_expr('-(3 + 4) * -2 + 1.5') - 15.5) < 1e-6\n"
            "assert abs(eval_expr('--5 + (-3 * (2 + 4))') - (-13.0)) < 1e-6\n"
            "assert abs(eval_expr('-(-2.5) * 4') - 10.0) < 1e-6\n"
        ),
        "forbid_eval": True,
    },
    {
        "id": "DBG4_lru_ttl_bugs",
        "prompt": (
            "Debug and fix this broken `TTLLRUCache(capacity)` class. Failing tests report:\n"
            "1. `get(k, now)` does NOT refresh LRU recency, so hot keys get evicted.\n"
            "2. Expired keys still consume capacity and cause valid keys to be wrongly evicted on `put()`.\n"
            "3. Updating an existing key's value + TTL fails to move it to MRU.\n"
            "```python\n"
            "from collections import OrderedDict\n"
            "class TTLLRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.d = OrderedDict()\n"
            "    def get(self, key, now: float):\n"
            "        if key not in self.d:\n"
            "            return None\n"
            "        val, exp = self.d[key]\n"
            "        if now >= exp:\n"
            "            return None\n"
            "        return val\n"
            "    def put(self, key, val, ttl: float, now: float):\n"
            "        if len(self.d) >= self.cap:\n"
            "            self.d.popitem(last=False)\n"
            "        self.d[key] = (val, now + ttl)\n"
            "```\n"
            "Output one clean, verified ```python``` block."
        ),
        "tests": (
            "c = TTLLRUCache(2)\n"
            "c.put('a', 1, 10.0, now=0.0)\n"
            "c.put('b', 2, 5.0, now=0.0)\n"
            "assert c.get('a', now=1.0) == 1\n"
            "c.put('c', 3, 10.0, now=2.0)\n"
            "assert c.get('b', now=2.0) is None\n"
            "assert c.get('a', now=2.0) == 1\n"
            "c.put('a', 10, 2.0, now=2.0)\n"
            "c.put('d', 4, 10.0, now=5.0)\n"
            "assert c.get('c', now=5.0) == 3\n"
            "assert c.get('d', now=5.0) == 4\n"
            "assert c.get('a', now=5.0) is None\n"
        ),
    },
    {
        "id": "DBG5_interval_merge",
        "prompt": (
            "Debug and fix `merge_intervals(ivs)` which mutates the caller's list, crashes on empty input, "
            "and fails to merge touching intervals `[1, 3]` & `[3, 5]` or fully contained intervals `[1, 10]` & `[2, 5]`:\n"
            "```python\n"
            "def merge_intervals(ivs):\n"
            "    ivs.sort()\n"
            "    res = [ivs[0]]\n"
            "    for s, e in ivs[1:]:\n"
            "        ps, pe = res[-1]\n"
            "        if s < pe:\n"
            "            res[-1] = (ps, e)\n"
            "        else:\n"
            "            res.append((s, e))\n"
            "    return res\n"
            "```\n"
            "Output one clean ```python``` block (returning sorted list of `(start, end)` tuples without mutating input)."
        ),
        "tests": (
            "assert merge_intervals([]) == []\n"
            "inp = [(5, 7), (1, 10), (2, 4), (10, 12), (-3, -1), (-1, 0)]\n"
            "snap = list(inp)\n"
            "assert merge_intervals(inp) == [(-3, 0), (1, 12)]\n"
            "assert inp == snap\n"
        ),
    },
    {
        "id": "DBG6_fifo_traceback",
        "prompt": (
            "Debug and fix `fifo_sell(lots, qty_sold)` given this failing traceback:\n"
            "`IndexError: pop from empty list` on shortage AND wrong ending inventory when partially consuming a lot:\n"
            "```python\n"
            "def fifo_sell(lots, qty_sold):\n"
            "    \"\"\"lots: list of (qty, unit_cost). Return (cogs, ending_val); raise ValueError if shortage.\"\"\"\n"
            "    q = list(lots)\n"
            "    cogs = 0.0\n"
            "    rem = qty_sold\n"
            "    while rem > 0:\n"
            "        qty, cost = q.pop(0)\n"
            "        if qty <= rem:\n"
            "            cogs += qty * cost\n"
            "            rem -= qty\n"
            "        else:\n"
            "            cogs += rem * cost\n"
            "            q.append((qty - rem, cost))\n"
            "            rem = 0\n"
            "    end_val = sum(qty * cost for qty, cost in q)\n"
            "    return float(cogs), float(end_val)\n"
            "```\n"
            "Notice BOTH the missing shortage `ValueError` guard AND `q.append` putting the partial lot at the BACK "
            "instead of keeping FIFO order (and handle `qty_sold < 0` with `ValueError`). Output one ```python``` block."
        ),
        "tests": (
            "assert fifo_sell([(10, 5.0), (10, 8.0)], 6) == (30.0, 100.0)\n"
            "assert fifo_sell([(10, 5.0), (10, 8.0)], 14) == (82.0, 48.0)\n"
            "assert fifo_sell([(10, 5.0)], 0) == (0.0, 50.0)\n"
            "try:\n"
            "    fifo_sell([(5, 2.0)], 6)\n"
            "    assert False, 'expected ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
            "try:\n"
            "    fifo_sell([(5, 2.0)], -1)\n"
            "    assert False, 'expected ValueError'\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    },
]


def _check_debug_py(txt: str, tests: str, forbid_eval: bool = False) -> Tuple[bool, str]:
    blocks = [b.strip() for b in re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S | re.I) if b.strip()]
    # Prefer the LAST complete block defining a function/class (avoids partial explanation snippets causing IndentationError!)
    cands = []
    for b in reversed(blocks):
        if re.search(r"^\s*(?:def |class )", b, flags=re.M):
            cands.append(b)
            break
    joined = _extract_code(txt)
    if joined and joined not in cands:
        cands.append(joined)
    if not cands:
        return False, "no code"
    last_msg = "FAIL"
    for code in cands:
        if forbid_eval:
            bad = False
            for ln in code.splitlines():
                if re.search(r"(?<![.\w])(eval|exec)\s*\(", ln.split("#", 1)[0]):
                    bad = True
                    break
            if bad:
                last_msg = "forbidden eval/exec"
                continue
        try:
            p = _nw.evaluate(code + '\n\n' + tests, timeout=6.0)
            if p.returncode == 0:
                return True, "PASS"
            last_msg = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "FAIL"
        except Exception as e:
            last_msg = str(e)
    return False, last_msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q4_c5_asym_c00_d50")
    ap.add_argument("--loop-path", default="")
    ap.add_argument("--wsp-bundle", default="")
    args = ap.parse_args()

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    if args.loop_path or args.wsp_bundle:
        orig_write = launcher.write_q4_cfg
        def _patched_write(ctx):
            orig_write(ctx)
            cfg = json.load(open(launcher.Q4_CFG, encoding="utf-8"))
            for k in ("args", "args_written"):
                a = cfg.get(k, [])
                if args.loop_path and "--loop-adapter" in a:
                    a[a.index("--loop-adapter") + 1] = args.loop_path
                if args.wsp_bundle and "--wsp-bundle" in a:
                    a[a.index("--wsp-bundle") + 1] = args.wsp_bundle
            if args.loop_path:
                cfg["qwen4_loop"] = args.loop_path
            json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
        launcher.write_q4_cfg = _patched_write

    srv = launcher.start_relay()
    rows = []
    t_all = time.time()
    try:
        launcher.stop_inkling()
        launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_loop"] = False
        launcher.state["adaptive_metacog"] = True
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        launcher.start_qwen4(65536)

        print(f"=== 6-PROBE REAL-WORLD DEBUGGING BENCHMARK ({args.tag}) ===", flush=True)
        for prb in DEBUG_PROBES:
            t0 = time.time()
            try:
                txt, ttft, tps, nch = _stream_chat(
                    "qwen4-35b-a3b-balanced",
                    [{"role": "user", "content": prb["prompt"]}],
                    1600,
                    "high",
                )
                ok, msg = _check_debug_py(txt, prb["tests"], bool(prb.get("forbid_eval", False)))
            except Exception as e:
                txt, ttft, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0.0, 0, False, str(e)
            dt = round(time.time() - t0, 1)
            used_py = "<py>" in txt.lower()
            rows.append({
                "id": prb["id"], "ok": ok, "msg": msg, "dt_s": dt,
                "tps": tps, "chunks": nch, "used_py": used_py,
                "tail": txt[-140:].replace("\n", " "),
            })
            print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:24s} | {dt:5.1f}s | {tps:5.1f} t/s | ch={nch:4d} | py={str(used_py):5s} | {msg}", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()

    score = sum(1 for r in rows if r["ok"])
    out_p = os.path.join(Q4_LEDGER, f"debug_bench_{args.tag}.json")
    rep = {"tag": args.tag, "score": score, "max_score": len(rows), "elapsed_s": round(time.time() - t_all, 1), "rows": rows}
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"\n=== DEBUG SCORE ({args.tag}): {score}/{len(rows)} in {rep['elapsed_s']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
