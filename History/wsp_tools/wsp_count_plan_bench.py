#!/usr/bin/env python3
"""
Live RTX 5000 Benchmark for:
  0. BPE-Safe Pre-Reading KV RESUME Speedup on ~5,000-token doc (`q4_serve.hpp` k-2 park)
  1. Exact Counting (`CNT1`, `CNT2`, `CNT3`) via native `<count>`
  2. Repeated Small Batch Tasks (`REP1` 12-item transform, `REP2` 15-item filter)
  3. Internal Goal Planning & Execution (`PLAN1` 4-step workflow, `PLAN2` C1 Dijkstra via <plan>+<py>+<exec>, `PLAN3` C3 expr_parser via <plan>+<py>+<exec>)
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _agreement()

import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from typing import Any, Dict, List, Tuple

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_live_port import WspLivePortClient
from wsp_stress_bench_v2 import HAYSTACK, _extract_code, _has_num, _run_py_tests, _stream_chat


BERRIES = "strawberry, raspberry, cranberry, blackberry, blueberry"
# Exact 'r' count: strawberry(3) + raspberry(3) + cranberry(3) + blackberry(2) + blueberry(2) = 13!
SENT24 = "Every reliable engineer verifies seventeen separate sensor readings before deploying autonomous telemetry modules across remote arctic research stations during severe winter magnetic storms."
SENT24_WORDS = len(re.findall(r"\S+", SENT24))
SENT24_ES = sum(1 for c in SENT24.lower() if c == "e")

BATCH12 = [
    ("A101", 10.00), ("B204", 25.00), ("C309", 12.50), ("D412", 40.00),
    ("E515", 15.00), ("F618", 30.00), ("G721", 8.00),  ("H824", 50.00),
    ("I927", 20.00), ("J030", 16.00), ("K133", 22.50), ("L236", 100.00),
]
BATCH12_STR = ", ".join(f"{c}:${p:.2f}" for c, p in BATCH12)

BATCH15 = [
    ("ALPHA", 12), ("BRAVO", 15), ("ECHO", 14), ("INDIA", 21), ("DELTA", 18),
    ("OSCAR", 27), ("FOXTROT", 9), ("UNIFORM", 30), ("OMEGA", 10), ("SIERRA", 24),
    ("APEX", 33), ("ECHO2", 36), ("ZULU", 39), ("IRIS", 40), ("ULTRA", 45),
]
# Vowel start + id % 3 == 0: ALPHA(12), INDIA(21), OSCAR(27), UNIFORM(30), APEX(33), ECHO2(36), ULTRA(45) -> 7 items!
BATCH15_EXPECTED = [c for c, n in BATCH15 if c[0] in "AEIOU" and n % 3 == 0]
BATCH15_STR = ", ".join(f"{c}-{n}" for c, n in BATCH15)

DEDUP14 = "bolt, nut, washer, bolt, gear, spring, pin, gear, cam, bearing, axle, nut, clip, shaft"
# total=14, unique=11, duplicates=bolt, gear, nut


def _check_batch12(txt: str) -> bool:
    for idx, (code, price) in enumerate(BATCH12, 1):
        taxed = round(price * 1.08, 2)
        if code not in txt or not _has_num(txt, taxed, tol=0.02):
            return False
    return _has_num(txt, round(sum(p * 1.08 for _, p in BATCH12), 2), tol=0.05)


def _check_batch15(txt: str) -> bool:
    up = txt.upper()
    if not all(c in up for c in BATCH15_EXPECTED):
        return False
    # Make sure non-matching vowel/div3 traps aren't included in final list line
    m = re.search(r"FINAL:.*", txt, re.I)
    if not m:
        return False
    fl = m.group(0).upper()
    return all(c in fl for c in BATCH15_EXPECTED) and ("BRAVO" not in fl) and ("OMEGA" not in fl) and ("7" in fl)


PROBES: List[Dict[str, Any]] = [
    {
        "id": "CNT1_berry_rs", "cat": "count", "max_tok": 512,
        "prompt": f"Use `<count>` to count the exact total number of letter 'r' (case-insensitive) in:\n{BERRIES}\nEnd with `FINAL: <int>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*13\b", t, re.I)),
    },
    {
        "id": "CNT2_words_and_e", "cat": "count", "max_tok": 512,
        "prompt": f"Use `<count>` to find BOTH the exact word count and exact count of letter 'e' (case-insensitive) in:\n\"{SENT24}\"\nEnd with `FINAL: WORDS=<int>, E=<int>`.",
        "verify": lambda t: bool(re.search(rf"WORDS\s*=\s*{SENT24_WORDS}\b", t, re.I)) and bool(re.search(rf"E\s*=\s*{SENT24_ES}\b", t, re.I)),
    },
    {
        "id": "CNT3_dedup_14", "cat": "count", "max_tok": 512,
        "prompt": f"Use `<count>` to audit this parts list:\n{DEDUP14}\nReport total items, unique count, and exact duplicate names. End with `FINAL: TOTAL=<int>, UNIQUE=<int>, DUPS=<comma list>`.",
        "verify": lambda t: ("14" in t and "11" in t and all(w in t.lower() for w in ("bolt", "gear", "nut"))),
    },
    {
        "id": "REP1_batch_12", "cat": "batch", "max_tok": 1200,
        "prompt": f"Repeated small batch task (do NOT skip or miscalculate any item — use `<py>+<exec>` or `<count>` to verify all 12!): For each of these 12 items, apply 8% tax (price * 1.08, 2 decimals) and list all 12 numbered `1..12` plus the grand total:\n{BATCH12_STR}\nEnd with `FINAL: COUNT=12, TOTAL=<float>`.",
        "verify": _check_batch12,
    },
    {
        "id": "REP2_batch_15", "cat": "batch", "max_tok": 1000,
        "prompt": f"Repeated small batch filter (use `<py>+<exec>` to verify zero mistakes!): From these 15 records, keep ONLY those whose code starts with a vowel (A,E,I,O,U) AND whose number is divisible by 3:\n{BATCH15_STR}\nEnd with `FINAL: COUNT=<int>, MATCHES=<comma list>`.",
        "verify": _check_batch15,
    },
    {
        "id": "PLAN1_4step_goal", "cat": "plan", "max_tok": 1400,
        "prompt": (
            "Use your internal goal system (`<plan>...</plan>` then `<step>k: ...</step>` as you complete each step, with `<calc>`/`<acct>` for exact math) to execute this 4-step plan:\n"
            "1. Compute revenue & COGS for 320 units sold at $145 each (unit cost $82).\n"
            "2. Subtract $6,400 opex and $2,500 depreciation to get Net Income.\n"
            "3. Reconcile Ending Cash & Net Equipment starting from start_cash=40000, start_equip=15000, capex=8000, debt=0, start_equity=55000.\n"
            "4. Verify Assets == Equity and output `FINAL: NI=<int>, CASH=<int>, EQUITY=<int>`."
        ),
        # Rev=46400, COGS=26240, GP=20160, NI=20160-6400-2500=11260; EndCash=40000+11260+2500-8000=45760; EndEq=55000+11260=66260
        "verify": lambda t: ("<plan>" in t.lower() or "goal plan" in t.lower()) and _has_num(t, 11260) and _has_num(t, 45760) and _has_num(t, 66260),
    },
    {
        "id": "PLAN2_c1_dijkstra", "cat": "plan_code", "max_tok": 1800,
        "prompt": (
            "Use `<plan>` + `<step>` + `<py>+<exec>` to design, test, and verify a Python function `shortest_path(graph, start, goal)` "
            "where `graph` maps node -> list of `(neighbor, weight)` with non-negative weights. Return `(min_cost, path_list)` using Dijkstra; "
            "if multiple shortest paths exist, return the lexicographically smallest `path_list`. Return `(None, [])` if unreachable. "
            "Verify on tie-break cases via `<py>+<exec>`, then output the final verified ```python``` block."
        ),
        "verify": lambda t: _run_py_tests(
            t,
            "g={'A':[('B',1),('C',1)],'B':[('D',2)],'C':[('D',2)],'D':[('E',1)],'E':[]}\n"
            "assert shortest_path(g,'A','E') == (4, ['A','B','D','E'])\n"
            "g2={'A':[('C',1),('B',1)],'B':[('D',2)],'C':[('D',2)],'D':[]}\n"
            "assert shortest_path(g2,'A','D') == (3, ['A','B','D'])\n"
            "assert shortest_path(g,'E','A') == (None, [])\n"
        )[0],
    },
    {
        "id": "PLAN3_c3_parser", "cat": "plan_code", "max_tok": 1800,
        "prompt": (
            "Use `<plan>` + `<step>` + `<py>+<exec>` to design, test, and verify a pure-Python recursive-descent function `eval_expr(s: str) -> float` "
            "WITHOUT calling `eval`, `exec`, or `ast` supporting `+`, `-`, `*`, `/`, nested parentheses `(...)`, spaces, floats, and unary minus "
            "(including `--5` and `-(3 + 4) * -2`). Verify all edge cases via `<py>+<exec>`, then output the final verified ```python``` block."
        ),
        "verify": lambda t: (
            ("eval(" not in _extract_code(t).replace("eval_expr(", ""))
            and ("ast" not in _extract_code(t))
            and _run_py_tests(
                t,
                "assert abs(eval_expr('3 + 4 * 2 / (1 - 5)') - 1.0) < 1e-6\n"
                "assert abs(eval_expr('-(3 + 4) * -2 + 1.5') - 15.5) < 1e-6\n"
                "assert abs(eval_expr('--5 + (-3 * (2 + 4))') - (-13.0)) < 1e-6\n"
            )[0]
        ),
    },
]


def main():
    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    port_cli = WspLivePortClient(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_live_port.bin'))
    srv = launcher.start_relay()
    try:
        launcher.stop_inkling()
        launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_loop"] = False
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        launcher.start_qwen4(65536)

        if "--plan-code-only" in sys.argv:
            print("=== FAST RE-TEST: PLAN2_c1_dijkstra + PLAN3_c3_parser (Fast Tool Followups + Final Guarantee) ===", flush=True)
            rows = []
            for prb in PROBES[-2:]:
                txt, ttft, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], prb["max_tok"], "high")
                ok = bool(prb["verify"](txt))
                rows.append({"id": prb["id"], "ok": ok, "ttft_ms": ttft, "tps": tps, "chunks": nch, "tail": txt[-140:].replace("\n", " ")})
                print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:18s} | ttft={ttft:7.1f}ms | {tps:5.1f} tok/s | chunks={nch:4d}", flush=True)
            out_p = os.path.join(WSP_DIR, "q4_surgery_ledger", "plan_code_fast_retest.json")
            json.dump(rows, open(out_p, "w", encoding="utf-8"), indent=2)
            print(f"=== PLAN-CODE RESULT: {sum(r['ok'] for r in rows)}/{len(rows)} -> {out_p} ===", flush=True)
            return

        print("=== [0/2] BPE-SAFE PRE-READING KV RESUME BENCHMARK (~5,000 TOKENS) ===", flush=True)
        pre_draft = HAYSTACK + "\nQUESTION: Summarize the 3 key facts from Sections 1, 2, and 3 in one sentence. "
        pr = launcher.run_preread_prefill([], pre_draft, source="bpe_test", reasoning_effort="off")
        _, send_ttft, send_tps, _ = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": pre_draft + "Be brief."}], 64, "off")
        speedup = round(pr.get("ms", 0.0) / max(1.0, send_ttft), 2) if pr.get("ran") else None
        print(f"  [PREREAD-KV] prewarm={pr.get('ms')}ms -> post-preread Send TTFT={send_ttft}ms (speedup={speedup}x!)", flush=True)

        print("\n=== [1/2] COUNTING + REPEATED BATCH TASKS + INTERNAL GOAL PLANNING BENCHMARK ===", flush=True)
        rows = []
        for prb in PROBES:
            txt, ttft, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], prb["max_tok"], "high")
            ok = bool(prb["verify"](txt))
            rows.append({"id": prb["id"], "cat": prb["cat"], "ok": ok, "ttft_ms": ttft, "tps": tps, "chunks": nch, "tail": txt[-150:].replace("\n", " ")})
            print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:18s} ({prb['cat']:9s}) | ttft={ttft:7.1f}ms | {tps:5.1f} tok/s | chunks={nch:4d}", flush=True)

        score = sum(1 for r in rows if r["ok"])
        out_p = os.path.join(WSP_DIR, "q4_surgery_ledger", "count_plan_preread_report.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({
                "preread": {"prewarm_ms": pr.get("ms"), "send_ttft_ms": send_ttft, "speedup_x": speedup},
                "score": score, "max_score": len(PROBES), "rows": rows,
            }, f, indent=2)
        print(f"\n=== RESULT: {score}/{len(PROBES)} | Pre-Read speedup={speedup}x | saved -> {out_p} ===", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
