#!/usr/bin/env python3
"""Local $0 RTX 5000 Qwen4 Teacher + Contrastive DPO Harvest (`harvest_q4_dpo_and_teacher.py`).

Uses our live verified local `qwen4-35b-a3b-balanced` (`q4_c3_asym_omega` + Full WSP CUDA v3)
to harvest strictly disjoint, programmatically verified training data for BOTH models:
  1. `q4_surgery_ledger/qwen4_dpo_pairs.jsonl` (+ `qwen4_sft_verified.jsonl`):
     Real on-policy Best-of-N (chosen, rejected) pairs targeting:
       - Hard algorithmic coding (weighted shortest path, recursive-descent AST, weighted interval DP,
         LFU+TTL cache, Kahn topo+cycle — strictly disjoint from Dijkstra/LRU/parser benchmarks!)
       - Automatic `<count>` usage vs mental counting traps
       - `<plan>` / `<step>` / `<done>` multi-file directory & repeated batch execution
       - Anti-spiral discipline (concise forward-moving `<think>` vs bloated/circular runs)
  2. `local_surgery_ledger/q4_teacher_for_inkling_sft.jsonl` (+ `q4_teacher_for_inkling_dpo.jsonl`):
     Verified Qwen4 -> Inkling Teacher traces targeting Inkling's exact 4 weak spots
     (mislabeled-container invariants, leap/century calendar rules, Python aliasing/rebind traces,
      FIFO/weighted-average inventory accounting) + disjoint thinking lessons.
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
import urllib.request
from typing import Any, Callable, Dict, List, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_OUT_DIR = os.path.join(WSP_DIR, "q4_surgery_ledger")
INK_OUT_DIR = os.path.join(WSP_DIR, "local_surgery_ledger")


def _extract_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S | re.I)
    return "\n\n".join(b.strip() for b in blocks) if blocks else txt.strip()


def _check_code(txt: str, tests: str, forbid_eval: bool = False) -> bool:
    code = _extract_code(txt)
    if not code:
        return False
    if forbid_eval:
        # Check only non-comment, non-string-test code lines for eval(/exec(
        for ln in code.splitlines():
            s = ln.split("#", 1)[0]
            if re.search(r"\b(eval|exec)\s*\(", s):
                return False
    try:
        p = _nw.evaluate(code + '\n\n' + tests, timeout=6.0)
        return p.returncode == 0
    except Exception:
        return False


def _has_num(txt: str, target: float, tol: float = 0.05) -> bool:
    c = txt.replace(",", "")
    for m in re.findall(r"-?\d+(?:\.\d+)?", c):
        try:
            if abs(float(m) - target) <= tol:
                return True
        except Exception:
            pass
    return False


def _is_spiral_or_bloated(txt: str) -> bool:
    """Detect circular repetition loops inside <think> or excessive bloat."""
    if len(txt) > 7500:
        return True
    chunks = [s.strip().lower() for s in re.split(r"[.!?\n]+", txt) if len(s.strip()) > 28]
    seen: Dict[str, int] = {}
    for ch in chunks:
        k = ch[:64]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= 4:
            return True
    return False


def _stream(model: str, messages: list, temp: float = 0.55, max_tokens: int = 1000, effort: str = "medium", timeout_s: int = 180) -> Tuple[str, float]:
    t0 = time.time()
    payload = {
        "model": model,
        "temperature": temp,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
        "messages": messages,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = []
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = (json.loads(s[6:])["choices"][0].get("delta") or {})
                    out.append(d.get("content") or "")
                except Exception:
                    pass
    return "".join(out).strip(), time.time() - t0


# ---------------------------------------------------------------------------
# Strictly Disjoint Qwen4 Hard Coding / Counting / Planning / Anti-Spiral Tasks
# ---------------------------------------------------------------------------
QWEN4_TASKS: List[Dict[str, Any]] = [
    {
        "id": "Q4_CODE1_weighted_interval_dp",
        "domain": "hard_coding",
        "max_tokens": 1600,
        "prompt": (
            "Write a clean Python function `schedule_jobs(jobs)` where each job is `(job_id, start, end, weight)` "
            "(half-open interval `[start, end)`, so `end <= next_start` is non-overlapping). "
            "Return `(max_weight, chosen_ids)` where `chosen_ids` is a sorted list of `job_id`s achieving `max_weight`; "
            "if multiple subsets tie for `max_weight`, return the lexicographically smallest sorted list of `job_id`s. "
            "Provide ONLY a clean invariant explanation and one ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "jobs = [('b', 1, 4, 5), ('a', 1, 3, 5), ('c', 3, 5, 4), ('d', 4, 6, 4), ('e', 1, 6, 9)]\n"
            "w, ids = schedule_jobs(jobs)\n"
            "assert w == 9 and ids == ['a', 'c'], (w, ids)\n"
            "jobs2 = [('z', 0, 2, 3), ('y', 2, 4, 3), ('x', 0, 4, 6)]\n"
            "w2, ids2 = schedule_jobs(jobs2)\n"
            "assert w2 == 6 and ids2 == ['x'], (w2, ids2)\n"
            "assert schedule_jobs([]) == (0, [])\n",
        ),
    },
    {
        "id": "Q4_CODE2_let_expr_ast",
        "domain": "hard_coding",
        "max_tokens": 1800,
        "prompt": (
            "Write a recursive-descent Python evaluator `eval_let(expr: str) -> int` (NO `eval`, NO `exec`, NO `ast` module!) "
            "supporting integer literals, binary `+`, `-`, `*`, `//`, unary `-`, right-associative `^` (power), parentheses, "
            "and `let <ident> = <expr> in <expr>` expressions (supporting nested shadowing). "
            "Output a single ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "assert eval_let('2 ^ 3 ^ 2') == 512\n"
            "assert eval_let('-3 + 4 * (2 + 1)') == 9\n"
            "assert eval_let('let x = 3 in let y = x * 2 in x + y') == 9\n"
            "assert eval_let('let x = 5 in (let x = x + 2 in x * 3) + x') == 26\n"
            "assert eval_let('17 // 5 + -2') == 1\n",
            forbid_eval=True,
        ),
    },
    {
        "id": "Q4_CODE3_lfu_ttl_cache",
        "domain": "hard_coding",
        "max_tokens": 1800,
        "prompt": (
            "Write a Python class `LFUTTLCache(capacity: int)` with:\n"
            "- `put(key, value, now_s: float, ttl_s: float)` (stores entry expiring at `now_s + ttl_s`, evicting expired entries first; "
            "if still at capacity and key is new, evicts the least-frequently-used key, breaking ties by least-recently-used).\n"
            "- `get(key, now_s: float)` returning `value` (and incrementing frequency + recency) if present and `now_s < expires_at`, else `None` (deleting if expired).\n"
            "Output a single ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "c = LFUTTLCache(2)\n"
            "c.put('a', 1, 0.0, 10.0)\n"
            "c.put('b', 2, 1.0, 10.0)\n"
            "assert c.get('a', 2.0) == 1\n"
            "c.put('c', 3, 3.0, 10.0)\n"
            "assert c.get('b', 3.5) is None and c.get('a', 3.5) == 1 and c.get('c', 3.5) == 3\n"
            "c.put('d', 4, 15.0, 10.0)\n"
            "assert c.get('a', 15.0) is None and c.get('d', 16.0) == 4\n",
        ),
    },
    {
        "id": "Q4_CODE4_topo_cycle",
        "domain": "hard_coding",
        "max_tokens": 1600,
        "prompt": (
            "Write a Python function `topo_or_cycle(nodes, edges)` where `nodes` is a list of strings and `edges` is a list of `(u, v)` directed edges `u -> v`. "
            "If the graph is a DAG, return `('OK', order)` where `order` is the lexicographically smallest topological ordering (using a min-heap). "
            "If there is a cycle, return `('CYCLE', sorted_remaining_nodes)` where `sorted_remaining_nodes` are all nodes that still have non-zero in-degree after Kahn's reduction, sorted ascending. "
            "Output a single ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "assert topo_or_cycle(['c','a','b','d'], [('a','c'), ('b','c'), ('c','d')]) == ('OK', ['a','b','c','d'])\n"
            "assert topo_or_cycle(['a','b','c','d'], [('a','b'), ('b','c'), ('c','b'), ('b','d')]) == ('CYCLE', ['b','c','d'])\n",
        ),
    },
    {
        "id": "Q4_CNT1_letter_freq",
        "domain": "auto_count",
        "max_tokens": 900,
        "prompt": (
            "Count the exact number of occurrences of the letter 'r' (case-insensitive) in the phrase:\n"
            "\"extraordinary terracotta reservoirs preserve rare strawberries\"\n"
            "Use `<count>` to verify (NEVER guess mentally!), and end with `FINAL: <integer>`."
        ),
        # extraordinary(3) terracotta(3) reservoirs(3) preserve(2) rare(2) strawberries(3) -> 3+3+3+2+2+3 = 16!
        "verify": lambda t: bool(re.search(r"FINAL:\s*16\b", t)) and ("<count>" in t or "count" in t.lower()),
        "prefer_tool": "<count>",
    },
    {
        "id": "Q4_CNT2_vowel_words",
        "domain": "auto_count",
        "max_tokens": 1100,
        "prompt": (
            "Given this exact list of 16 words:\n"
            "amber, brick, opal, quartz, indigo, cedar, emerald, onyx, slate, ivory, umber, flint, ochre, basalt, agate, topaz\n"
            "Use `<count>` or `<py>` to count: (a) total words, and (b) how many words start with a vowel (a, e, i, o, u). "
            "End with `FINAL: total=<N>, vowel=<M>`."
        ),
        # vowels: amber, opal, indigo, emerald, onyx, ivory, umber, ochre, agate = 9; total = 16
        "verify": lambda t: bool(re.search(r"FINAL:\s*total=16\s*,\s*vowel=9\b", t, re.I)),
        "prefer_tool": "<count>",
    },
    {
        "id": "Q4_CNT3_log_inventory",
        "domain": "auto_count",
        "max_tokens": 1100,
        "prompt": (
            "Count the exact number of semicolons (`;`) AND exact number of digits (`0`-`9`) in this exact string:\n"
            "`ERR404;node=7;retry=3;OK200;node=12;WARN503;retry=0;OK200`\n"
            "Verify programmatically with `<count>` or `<py>` and end with `FINAL: semi=<S>, digits=<D>`."
        ),
        # semicolons: 7; digits: 404(3)+7(1)+3(1)+200(3)+12(2)+503(3)+0(1)+200(3) = 17!
        "verify": lambda t: bool(re.search(r"FINAL:\s*semi=7\s*,\s*digits=17\b", t, re.I)),
        "prefer_tool": "<count>",
    },
    {
        "id": "Q4_PLAN1_dir_package",
        "domain": "directory_plan_exec",
        "max_tokens": 1500,
        "prompt": (
            "Design and plan a 3-file Python mini-package (`ledger/models.py`, `ledger/engine.py`, `tests/test_engine.py`) "
            "for an immutable double-entry ledger with `Account`, `JournalEntry`, and `TrialBalance`. "
            "First set a 3-step `<plan>`, execute step by step with `<step>`/`<done>`, and provide the complete working `ledger/engine.py` code "
            "defining `Ledger` with `post(debit_acct, credit_acct, amount)` (rejecting `amount <= 0` with `ValueError`) and `balance(acct)` + `is_balanced() -> bool`."
        ),
        "verify": lambda t: (
            ("<plan>" in t or "ledger/models.py" in t)
            and _check_code(
                t,
                "lg = Ledger()\n"
                "lg.post('cash', 'equity', 1000)\n"
                "lg.post('equip', 'cash', 350)\n"
                "assert lg.balance('cash') == 650 and lg.balance('equip') == 350 and lg.balance('equity') == -1000 or lg.balance('equity') == 1000\n"
                "assert lg.is_balanced() is True\n"
                "ok_err = False\n"
                "try:\n"
                "    lg.post('cash', 'equity', -5)\n"
                "except ValueError:\n"
                "    ok_err = True\n"
                "assert ok_err\n",
            )
        ),
    },
    {
        "id": "Q4_SPIRAL1_crt_mod",
        "domain": "anti_spiral",
        "max_tokens": 1100,
        "prompt": (
            "Find the smallest positive integer `N > 100` such that:\n"
            "- `N ≡ 2 (mod 3)`\n"
            "- `N ≡ 3 (mod 5)`\n"
            "- `N ≡ 5 (mod 7)`\n"
            "Derive cleanly (no circular re-checking!), verify all three remainders, and end with `FINAL: <integer>`."
        ),
        # Base solution mod 105: N=68 (68%3=2, 68%5=3, 68%7=5). Next >100: 68+105 = 173!
        "verify": lambda t: bool(re.search(r"FINAL:\s*173\b", t)),
    },
    {
        "id": "Q4_SPIRAL2_covenant_dscr",
        "domain": "anti_spiral",
        "max_tokens": 1200,
        "prompt": (
            "A logistics firm reports Q4 Revenue=$420,000, COGS=$210,000, Cash OpEx=$95,000, Depreciation=$25,000, "
            "Maintenance CapEx=$20,000, Interest=$18,000, Scheduled Principal Repayment=$32,000, Cash=$45,000, Total Debt=$390,000. "
            "Compute: (1) EBITDA = Rev - COGS - Cash OpEx, (2) DSCR = (EBITDA - Maintenance CapEx) / (Interest + Principal), "
            "(3) Net Debt / Annualized EBITDA (using 4 * Q4 EBITDA). Verify with `<calc>` and end with `FINAL: EBITDA=<E>, DSCR=<D>, LEV=<L>` (2 decimals for DSCR and LEV)."
        ),
        # EBITDA = 420k-210k-95k = 115,000
        # DSCR = (115000 - 20000) / (18000 + 32000) = 95000 / 50000 = 1.90
        # Net Debt = 390000 - 45000 = 345,000; Ann EBITDA = 460,000 -> LEV = 345/460 = 0.75
        "verify": lambda t: _has_num(t, 115000, 1.0) and _has_num(t, 1.90, 0.02) and _has_num(t, 0.75, 0.02),
    },
]

# ---------------------------------------------------------------------------
# Qwen4 Teacher -> Inkling-2-Mini Disjoint Lessons (Targeting R2, R3, R4, C4)
# ---------------------------------------------------------------------------
TEACHER_INKLING_TASKS: List[Dict[str, Any]] = [
    {
        "id": "T_R2_mislabeled_jars",
        "domain": "reason_deduction",
        "max_tokens": 900,
        "prompt": (
            "Three opaque tea jars are ALL mislabeled: 'Mint', 'Sage', and 'Mixed'. "
            "You pull ONE leaf from the jar labeled 'Mixed' and it is Sage. "
            "State the invariant clearly and deduce what MUST be in the jar labeled 'Mint'. End with `FINAL: <label>`."
        ),
        # Mixed->Sage => Mint cannot be Mint and cannot be Sage => Mint MUST be Mixed!
        "verify": lambda t: bool(re.search(r"FINAL:\s*Mixed\b", t, re.I)),
    },
    {
        "id": "T_R2_mislabeled_folders",
        "domain": "reason_deduction",
        "max_tokens": 900,
        "prompt": (
            "Three archive folders are ALL mislabeled: 'Draft', 'Final', and 'Both'. "
            "You pull ONE sheet from the folder labeled 'Both' and it is a Draft. "
            "State the constraint invariant first and deduce what MUST be in the folder labeled 'Final'. End with `FINAL: <label>`."
        ),
        # Both->Draft => Final cannot be Final or Draft => Final MUST be Both!
        "verify": lambda t: bool(re.search(r"FINAL:\s*Both\b", t, re.I)),
    },
    {
        "id": "T_R3_leap_2032",
        "domain": "reason_calendar",
        "max_tokens": 800,
        "prompt": (
            "What exact calendar date is 4 days after February 26, 2032? "
            "Check the leap-year rule first (divisible by 4, century rule), count day by day, and end with `FINAL: <Month Day>`."
        ),
        # 2032 is leap (Feb has 29 days): +1=Feb27, +2=Feb28, +3=Feb29, +4=March 1!
        "verify": lambda t: bool(re.search(r"FINAL:\s*March\s+1\b", t, re.I)),
    },
    {
        "id": "T_R3_century_nonleap_2100",
        "domain": "reason_calendar",
        "max_tokens": 800,
        "prompt": (
            "What exact calendar date is 3 days after February 27, 2100? "
            "Carefully check the Gregorian century leap-year rule (divisible by 100 vs 400!), count day by day, and end with `FINAL: <Month Day>`."
        ),
        # 2100 % 100 == 0 and 2100 % 400 != 0 -> NOT a leap year (Feb has 28 days)! +1=Feb28, +2=March1, +3=March 2!
        "verify": lambda t: bool(re.search(r"FINAL:\s*March\s+2\b", t, re.I)),
    },
    {
        "id": "T_R4_rebind_vs_mutate",
        "domain": "coding_trace",
        "max_tokens": 900,
        "prompt": (
            "Trace this Python snippet step by step WITHOUT tools (watch `+=` in-place mutation vs `=` rebinding!):\n"
            "```python\na = [1, 3]\nb = a\na += [5]\na = a + [7]\nb.append(9)\nprint(sum(a) * 10 + sum(b))\n```\n"
            "Show `a` and `b` after every line and end with `FINAL: <integer>`."
        ),
        # a=[1,3], b->same; a+=[5] mutates both to [1,3,5]; a=a+[7] rebinds a=[1,3,5,7] (sum=16); b.append(9) -> b=[1,3,5,9] (sum=18) -> 16*10+18 = 178!
        "verify": lambda t: bool(re.search(r"FINAL:\s*178\b", t)),
    },
    {
        "id": "T_R4_shallow_dict_trace",
        "domain": "coding_trace",
        "max_tokens": 900,
        "prompt": (
            "Trace this Python snippet step by step WITHOUT tools (watch shallow dict copy of nested list!):\n"
            "```python\nd1 = {'k': [2, 4], 'n': 10}\nd2 = d1.copy()\nd2['n'] = 20\nd2['k'].append(6)\nprint(sum(d1['k']) + d1['n'] + d2['n'])\n```\n"
            "End with `FINAL: <integer>`."
        ),
        # d1['k'] is shared [2,4,6] (sum=12); d1['n']=10; d2['n']=20 -> 12+10+20 = 42!
        "verify": lambda t: bool(re.search(r"FINAL:\s*42\b", t)),
    },
    {
        "id": "T_C4_fifo_inventory",
        "domain": "coding_synth",
        "max_tokens": 1300,
        "prompt": (
            "Write a clean Python class `InventoryFIFO` with:\n"
            "- `buy(self, qty: int, unit_cost: float)` adding a batch (ignore if `qty <= 0` or raise `ValueError`)\n"
            "- `sell(self, qty: int) -> float` consuming oldest batches first (FIFO), returning exact total COGS; "
            "if total available stock is `< qty`, raise `ValueError` WITHOUT modifying existing stock!\n"
            "- `ending_value(self) -> float` returning total cost of remaining inventory.\n"
            "State the rollback invariant first and output a single ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "inv = InventoryFIFO()\n"
            "inv.buy(10, 5.0)\n"
            "inv.buy(15, 8.0)\n"
            "assert abs(inv.sell(12) - (10*5.0 + 2*8.0)) < 1e-6\n"
            "assert abs(inv.ending_value() - 13*8.0) < 1e-6\n"
            "failed = False\n"
            "try:\n"
            "    inv.sell(20)\n"
            "except ValueError:\n"
            "    failed = True\n"
            "assert failed and abs(inv.ending_value() - 13*8.0) < 1e-6\n",
        ),
    },
    {
        "id": "T_C4_weighted_avg_inv",
        "domain": "coding_synth",
        "max_tokens": 1300,
        "prompt": (
            "Write a clean Python class `PerpetualAvgInventory` with:\n"
            "- `buy(self, qty: int, unit_cost: float)` updating running total units and total cost\n"
            "- `sell(self, qty: int) -> float` computing COGS = `qty * (total_cost / total_units)`, reducing stock and cost, "
            "and raising `ValueError` if `qty > total_units` without mutating state\n"
            "- `avg_cost(self) -> float` returning `0.0` when empty, else `total_cost / total_units`.\n"
            "Output a single ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "inv = PerpetualAvgInventory()\n"
            "inv.buy(10, 10.0)\n"
            "inv.buy(10, 20.0)\n"
            "assert abs(inv.avg_cost() - 15.0) < 1e-6\n"
            "assert abs(inv.sell(6) - 90.0) < 1e-6\n"
            "assert abs(inv.avg_cost() - 15.0) < 1e-6\n"
            "inv.buy(6, 25.0)\n"
            "assert abs(inv.avg_cost() - ((14*15.0 + 6*25.0)/20.0)) < 1e-6\n",
        ),
    },
]


def _pick_best_winner(task: Dict[str, Any], winners: List[str]) -> str:
    """Prefer a non-spiraling winner that used the preferred tool (if specified) and is concise without dropping quality."""
    pref = task.get("prefer_tool", "")
    def _score(w: str) -> Tuple[int, int, int]:
        has_pref = 0 if (not pref or pref in w) else 1
        bloated = 1 if _is_spiral_or_bloated(w) else 0
        return (has_pref, bloated, len(w))
    return min(winners, key=_score)


def main():
    ap = argparse.ArgumentParser(description="Local $0 Qwen4 DPO & Teacher Harvest")
    ap.add_argument("--best-of-n", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--skip-teacher", action="store_true")
    ap.add_argument("--skip-qwen4", action="store_true")
    args = ap.parse_args()

    os.makedirs(Q4_OUT_DIR, exist_ok=True)
    os.makedirs(INK_OUT_DIR, exist_ok=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.stop_inkling()

    prev_model = launcher.state.get("active_model", "qwen4-35b-a3b-balanced")
    prev_ctx = int(launcher.state.get("context", 65536))
    launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
    launcher.state["wsp_in_loop"] = True
    launcher.state["two_pass_verify"] = True
    launcher.state["preread_enabled"] = False
    srv = launcher.start_relay()

    temps = [0.0, 0.65, 0.85][: max(1, args.best_of_n)]
    q4_sft, q4_dpo = [], []
    ink_sft, ink_dpo = [], []
    t_all = time.time()

    q4_sft_path = os.path.join(Q4_OUT_DIR, "qwen4_sft_verified.jsonl")
    q4_dpo_path = os.path.join(Q4_OUT_DIR, "qwen4_dpo_pairs.jsonl")
    ink_sft_path = os.path.join(INK_OUT_DIR, "q4_teacher_for_inkling_sft.jsonl")
    ink_dpo_path = os.path.join(INK_OUT_DIR, "q4_teacher_for_inkling_dpo.jsonl")

    def _flush_all():
        for path, rows in (
            (q4_sft_path, q4_sft),
            (q4_dpo_path, q4_dpo),
            (ink_sft_path, ink_sft),
            (ink_dpo_path, ink_dpo),
        ):
            with open(path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    try:
        launcher.start_qwen4(args.ctx)
        primer = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/toolkit/THINKING_PRIMER.md'), encoding="utf-8").read().strip()

        if not args.skip_qwen4:
            print(f"\n=== [PHASE 1] QWEN4 ON-POLICY BEST-OF-{len(temps)} DPO HARVEST ({len(QWEN4_TASKS)} tasks) ===")
            for task in QWEN4_TASKS:
                winners, losers = [], []
                eff = "medium" if task["domain"] in ("hard_coding", "directory_plan_exec") else "low"
                mtok = min(int(task.get("max_tokens", 1000)), 1100)
                for k, tmp in enumerate(temps):
                    try:
                        ans, dt = _stream(
                            "qwen4-35b-a3b-balanced",
                            [{"role": "system", "content": primer}, {"role": "user", "content": task["prompt"]}],
                            temp=tmp,
                            max_tokens=mtok,
                            effort=eff,
                        )
                    except Exception as e:
                        print(f"  [ERR] {task['id']} k={k}: {e}")
                        continue
                    ok = False
                    try:
                        ok = bool(task["verify"](ans))
                    except Exception:
                        ok = False
                    if ok:
                        winners.append(ans)
                    elif ans:
                        losers.append(ans)
                    print(f"    {task['id']:28s} k={k} T={tmp:.2f} eff={eff} -> {'PASS' if ok else 'FAIL'} ({len(ans):4d} chars, {dt:4.1f}s)")

                if winners:
                    chosen = _pick_best_winner(task, winners)
                    q4_sft.append({
                        "id": task["id"],
                        "domain": task["domain"],
                        "prompt": task["prompt"],
                        "elevated_thinking": chosen,
                        "pass_rate": f"{len(winners)}/{len(temps)}",
                    })
                    added_dpo = 0
                    for bad in losers[:2]:
                        q4_dpo.append({
                            "id": task["id"],
                            "domain": task["domain"],
                            "kind": "pass_vs_fail",
                            "prompt": task["prompt"],
                            "chosen": chosen,
                            "rejected": bad,
                        })
                        added_dpo += 1
                    if added_dpo == 0 and len(winners) >= 2:
                        worst = max(winners, key=len)
                        pref = task.get("prefer_tool", "")
                        missed_pref = bool(pref and (pref in chosen) and (pref not in worst))
                        much_longer = len(worst) >= max(len(chosen) + 500, int(len(chosen) * 1.55))
                        if worst != chosen and (missed_pref or much_longer or _is_spiral_or_bloated(worst)):
                            q4_dpo.append({
                                "id": task["id"],
                                "domain": task["domain"],
                                "kind": "crisp_vs_bloated_or_notool",
                                "prompt": task["prompt"],
                                "chosen": chosen,
                                "rejected": worst,
                            })
                            added_dpo += 1
                    _flush_all()
                    print(f"  [SAVED] {task['id']:28s} | win={len(winners)}/{len(temps)} | dpo_pairs+={added_dpo}")
                else:
                    print(f"  [0/{len(temps)} FAIL] {task['id']:28s}")

        if not args.skip_teacher:
            print(f"\n=== [PHASE 2] QWEN4 TEACHER -> INKLING-2-MINI HARVEST ({len(TEACHER_INKLING_TASKS)} tasks) ===")
            for task in TEACHER_INKLING_TASKS:
                winners, losers = [], []
                eff = "medium" if task["domain"] == "coding_synth" else "low"
                mtok = min(int(task.get("max_tokens", 850)), 950)
                for k, tmp in enumerate((0.0, 0.55)):
                    if k == 1 and winners and not _is_spiral_or_bloated(winners[0]):
                        break  # Already have a crisp verified teacher trace!
                    try:
                        ans, dt = _stream(
                            "qwen4-35b-a3b-balanced",
                            [{"role": "system", "content": primer}, {"role": "user", "content": task["prompt"]}],
                            temp=tmp,
                            max_tokens=mtok,
                            effort=eff,
                        )
                    except Exception as e:
                        print(f"  [ERR] {task['id']} k={k}: {e}")
                        continue
                    ok = False
                    try:
                        ok = bool(task["verify"](ans))
                    except Exception:
                        ok = False
                    if ok:
                        winners.append(ans)
                    elif ans:
                        losers.append(ans)
                    print(f"    {task['id']:28s} k={k} T={tmp:.2f} eff={eff} -> {'PASS' if ok else 'FAIL'} ({len(ans):4d} chars, {dt:4.1f}s)")

                if winners:
                    chosen = _pick_best_winner(task, winners)
                    ink_sft.append({
                        "id": task["id"],
                        "domain": task["domain"],
                        "teacher": "qwen4-35b-a3b-balanced",
                        "prompt": task["prompt"],
                        "elevated_thinking": chosen,
                        "pass2_elevated": True,
                        "pass_rate": f"{len(winners)}/{len(winners)+len(losers)}",
                    })
                    for bad in losers[:1]:
                        ink_dpo.append({
                            "id": task["id"],
                            "domain": task["domain"],
                            "prompt": task["prompt"],
                            "chosen": chosen,
                            "rejected": bad,
                        })
                    _flush_all()
                    print(f"  [TEACHER SAVED] {task['id']:24s} | win={len(winners)} | dpo+={min(1, len(losers))}")

        _flush_all()

        summary = {
            "elapsed_s": round(time.time() - t_all, 1),
            "qwen4_sft_count": len(q4_sft),
            "qwen4_dpo_count": len(q4_dpo),
            "inkling_teacher_sft_count": len(ink_sft),
            "inkling_teacher_dpo_count": len(ink_dpo),
            "files": {
                "q4_sft": q4_sft_path,
                "q4_dpo": q4_dpo_path,
                "ink_sft": ink_sft_path,
                "ink_dpo": ink_dpo_path,
            },
        }
        rep_path = os.path.join(Q4_OUT_DIR, "harvest_q4_dpo_teacher_report.json")
        with open(rep_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print("\n=== LOCAL $0 HARVEST COMPLETE ===")
        print(json.dumps(summary, indent=2))
    finally:
        launcher.state["active_model"] = prev_model
        launcher.state["context"] = prev_ctx
        launcher.state["temperature"] = 0.7
        launcher.state["preread_enabled"] = True
        launcher.save_settings()
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
