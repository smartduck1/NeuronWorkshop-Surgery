#!/usr/bin/env python3
"""
WSP Two-Pass "Thinking Lessons" Self-Distillation Engine (`wsp_thinking_lessons.py`)

Implements STaR / ReST-EM style Self-Refined Thinking Distillation locally on your RTX 5000:
  - PASS 1 (Student Lesson Run): `Inkling-2-Mini` solves structured coding, reasoning, accounting,
    and science lessons live through Strata + the port-8089 inline 2-pass relay.
    A strict programmatic Verifier Gate keeps ONLY 100% verified winning runs!
  - PASS 2 (Thinking Cleanup & High-Level Elevation): Every verified winning run is sent through
    a Second-Pass Thinking Refiner that strips dead ends, filler, and repeated tags, and rewrites
    the reasoning into crisp, higher-level expert thinking (`Invariants -> Method -> Verification -> Answer`).
    The Verifier Gate re-checks the elevated Pass-2 trace before saving!
  - EXPORT: Writes `thinking_lessons_distilled.jsonl` ready to feed directly into
    `wsp_joint_v3_train.py --thinking-lessons ...` so the LoRA trains on elevated high-level thinking!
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

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSONL = os.path.join(WSP_DIR, "thinking_lessons_distilled.jsonl")
FAILED_JSONL = os.path.join(WSP_DIR, "thinking_lessons_failed.jsonl")
REPORT_JSON = os.path.join(WSP_DIR, "thinking_lessons_report.json")


def _extract_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S | re.I)
    return "\n\n".join(b.strip() for b in blocks) if blocks else txt.strip()


def _check_code(txt: str, tests: str) -> bool:
    code = _extract_code(txt)
    try:
        p = _nw.evaluate(code + '\n\n' + tests, timeout=5.0)
        return p.returncode == 0
    except Exception:
        return False


def _has_num(txt: str, target: float, tol: float = 0.05) -> bool:
    c = txt.replace(",", "")
    for m in re.findall(r"-?\d+(?:\.\d+)?", c):
        try:
            v = float(m)
            if abs(v - target) <= tol:
                return True
        except Exception:
            pass
    return False


# Curated Thinking Lessons (strictly disjoint from our 30 Frontier problems & 8 Surgery Lab probes!)
LESSONS: List[Dict[str, Any]] = [
    {
        "id": "L1_deduction_crates",
        "domain": "reason_deduction",
        "prompt": (
            "Three sealed crates are ALL mislabeled: 'Copper', 'Zinc', and 'Alloy'. "
            "You draw ONE bar from the crate labeled 'Alloy' and it is Copper. "
            "Reason step by step (state the constraint invariant first!) and conclude what MUST be in the crate labeled 'Zinc'. "
            "End with `FINAL: <label>`."
        ),
        "verify": lambda t: bool(re.search(r"FINAL:\s*Alloy\b", t, re.I)),
        "expected": "Alloy",
    },
    {
        "id": "L2_leap_year_2028",
        "domain": "reason_calendar",
        "prompt": (
            "What calendar date is exactly 3 days after February 27, 2028? "
            "First check whether 2028 is a leap year (divisible by 4, not a century), count day by day, and end with `FINAL: <Month Day>`."
        ),
        "verify": lambda t: bool(re.search(r"FINAL:\s*March\s+1\b", t, re.I)),
        "expected": "March 1",
    },
    {
        "id": "L3_code_aliasing_trace",
        "domain": "coding_trace",
        "prompt": (
            "Trace this Python snippet step by step WITHOUT tools (watch list aliasing vs rebinding!):\n"
            "```python\np = [2, 4, 6]\nq = p\np = p + [8]\nq.append(10)\nprint(sum(p) * 10 + sum(q))\n```\n"
            "Show the state of `p` and `q` after each line and end with `FINAL: <integer>`."
        ),
        # sum(p)=20, sum(q)=22 -> 20*10 + 22 = 222
        "verify": lambda t: bool(re.search(r"FINAL:\s*222\b", t)),
        "expected": "222",
    },
    {
        "id": "L4_coding_rate_limiter",
        "domain": "coding_synth",
        "prompt": (
            "Write a clean Python class `SlidingWindowLimiter(max_calls: int, window_s: float)` with method "
            "`allow(self, now_s: float) -> bool` that drops timestamps `<= now_s - window_s`, returns True and records `now_s` "
            "if fewer than `max_calls` remain in the window, else returns False. Include a brief high-level invariant explanation before the ```python``` block."
        ),
        "verify": lambda t: _check_code(
            t,
            "lim = SlidingWindowLimiter(2, 10.0)\n"
            "assert lim.allow(1.0) is True\n"
            "assert lim.allow(5.0) is True\n"
            "assert lim.allow(9.0) is False\n"
            "assert lim.allow(11.0) is True\n"
            "assert lim.allow(12.0) is False\n",
        ),
        "expected": "SlidingWindowLimiter passes 5/5 assertions",
    },
    {
        "id": "L5_accounting_cashflow",
        "domain": "accounting_cashflow",
        "prompt": (
            "A micro-factory starts with cash=$40,000, equipment=$0, debt=$0, equity=$40,000. "
            "In Q1 it buys a CNC router for $16,000 cash (depreciation $4,000/qtr), sells 150 parts at $200 each (cost $110/part), "
            "and pays $6,500 cash overhead. Compute Q1 Net Income, then use `<acct>` to reconcile Ending Cash, Ending Net Equipment, "
            "and verify `Assets == Equity`."
        ),
        # Rev=30000, COGS=16500, GP=13500, OpEx=6500+4000=10500, NI=3000; Cash=40000+3000+4000-16000=31000; Equip=12000; Assets=Eq=43000!
        "verify": lambda t: all(_has_num(t, x) for x in (3000, 31000, 12000, 43000)),
        "expected": "NI=3000, Cash=31000, Equip=12000, Equity=43000",
    },
    {
        "id": "L6_2pass_py_combinatorics",
        "domain": "coding_2pass",
        "prompt": (
            "Use `<py>` (remember to confirm `<exec>` after Pass-1 verification!) to find how many integers from 1 to 1000 "
            "are divisible by 3 or 5, but NOT divisible by 15. State the final integer."
        ),
        # 1000//3=333, 1000//5=200, 1000//15=66 -> 333 + 200 - 2*66 = 401
        "verify": lambda t: _has_num(t, 401, tol=0.01) and ("<verify_pass1>" in t or "401" in t),
        "expected": "401",
    },
    {
        "id": "L7_physics_projectile",
        "domain": "science_sim",
        "prompt": (
            "A drone drops a supply pod with horizontal velocity v0=25 m/s at angle=0 degrees from height h0=45 m (g=9.81 m/s^2). "
            "Run `<sim>projectile v0=25 angle=0 h0=45 g=9.81</sim>` and state the exact flight time and horizontal distance."
        ),
        # t = sqrt(2*45/9.81) = 3.0289s; range = 25 * 3.0289 = 75.72m
        "verify": lambda t: _has_num(t, 3.03, tol=0.06) and _has_num(t, 75.72, tol=0.5),
        "expected": "t~3.03s, range~75.72m",
    },
    {
        "id": "L8_crt_system",
        "domain": "reason_crt",
        "prompt": (
            "A battery pack and charger together cost $3.40. The battery pack costs $3.00 more than the charger. "
            "Set up the equation explicitly and find the charger cost in cents. End with `FINAL: <cents>`."
        ),
        "verify": lambda t: bool(re.search(r"FINAL:\s*20\b", t)),
        "expected": "20",
    },
]


def _stream_chat(messages: list, max_tokens: int = 550, temp: float = 0.0) -> str:
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps({
            "model": "inkling-2-mini-sq-10",
            "temperature": temp,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    out.append(((json.loads(s[6:])["choices"][0].get("delta") or {}).get("content")) or "")
                except Exception:
                    pass
    return "".join(out)


def _elevate_thinking_pass2(lesson: Dict[str, Any], raw_pass1: str) -> str:
    """Pass-2 Thinking Cleanup & Elevation: rewrites a verified winning Pass-1 trace into
    crisp, higher-level expert thinking (Invariants -> Method -> Verification -> Final Answer)."""
    refine_prompt = (
        "You are an expert reasoning editor distilling a VERIFIED successful solution into higher-level thinking for LoRA training.\n"
        "Rewrite the reasoning below to be maximally clear, dense, and disciplined:\n"
        "- Strip all filler, dead ends, apologies, or repeated tags.\n"
        "- Format cleanly as:\n"
        "  <think>\n"
        "  1. Invariant / Trap: ...\n"
        "  2. Derivation: ...\n"
        "  3. Verification: ...\n"
        "  </think>\n"
        "  <final verified answer — MUST keep exact numbers, required `FINAL:` line, or exact ```python``` block!>\n\n"
        f"ORIGINAL PROBLEM:\n{lesson['prompt']}\n\n"
        f"VERIFIED PASS-1 SOLUTION:\n{raw_pass1}\n\n"
        "Produce ONLY the cleaned, elevated Pass-2 response:"
    )
    return _stream_chat(
        [
            {"role": "system", "content": "Rewrite verified solutions into crisp, expert-level structured thinking without changing any verified answer or code."},
            {"role": "user", "content": refine_prompt},
        ],
        max_tokens=520,
        temp=0.0,
    ).strip()


def main():
    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.stop_inkling()

    launcher.state["wsp_in_loop"] = True
    launcher.state["two_pass_verify"] = True
    launcher.state["continuous_loop"] = False
    launcher.state["preread_enabled"] = False
    launcher.state["temperature"] = 0.0

    srv = launcher.start_relay()
    distilled: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    t0 = time.time()
    try:
        launcher.start_inkling(16384)
        primer = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/toolkit/THINKING_PRIMER.md'), encoding="utf-8").read().strip()

        print(f"=== RUNNING {len(LESSONS)} TWO-PASS THINKING LESSONS LIVE ON RTX 5000 ===")
        for les in LESSONS:
            # PASS 1: Student attempt (try greedy temp=0.0 first; if fails, 1 retry at temp=0.35!)
            p1_ok = False
            p1_out = ""
            for attempt, tmp in enumerate((0.0, 0.35), 1):
                p1_out = _stream_chat(
                    [
                        {"role": "system", "content": primer},
                        {"role": "user", "content": les["prompt"]},
                    ],
                    max_tokens=550,
                    temp=tmp,
                ).strip()
                if les["verify"](p1_out):
                    p1_ok = True
                    break

            if not p1_ok:
                print(f"  [PASS1 FAIL] {les['id']:26s} | expected={les['expected']}")
                failed.append({"id": les["id"], "domain": les["domain"], "prompt": les["prompt"], "raw_output": p1_out[:600]})
                continue

            # PASS 2: Cleanup & Elevate verified Pass-1 run into high-level structured thinking!
            p2_out = _elevate_thinking_pass2(les, p1_out)
            p2_ok = les["verify"](p2_out) and ("<think>" in p2_out)
            chosen = p2_out if p2_ok else p1_out
            status = "PASS2_ELEVATED" if p2_ok else "PASS1_KEPT"
            print(
                f"  [{status:14s}] {les['id']:26s} | p1_chars={len(p1_out):4d} -> p2_chars={len(p2_out):4d} | verified=TRUE"
            )
            distilled.append({
                "id": les["id"],
                "domain": les["domain"],
                "prompt": les["prompt"],
                "elevated_thinking": chosen,
                "pass2_elevated": p2_ok,
                "p1_chars": len(p1_out),
                "p2_chars": len(p2_out),
            })

        with open(OUT_JSONL, "w", encoding="utf-8") as f:
            for row in distilled:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(FAILED_JSONL, "w", encoding="utf-8") as f:
            for row in failed:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        rep = {
            "total_lessons": len(LESSONS),
            "pass1_verified": len(distilled),
            "pass2_elevated": sum(1 for r in distilled if r["pass2_elevated"]),
            "failed_filtered_out": len(failed),
            "distilled_jsonl": OUT_JSONL,
            "elapsed_s": round(time.time() - t0, 1),
            "ids_distilled": [r["id"] for r in distilled],
            "ids_failed": [r["id"] for r in failed],
        }
        with open(REPORT_JSON, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        print("\n=== TWO-PASS THINKING LESSONS SUMMARY ===")
        print(json.dumps(rep, indent=2))
    finally:
        launcher.state["temperature"] = 0.7
        launcher.state["preread_enabled"] = True
        launcher.save_settings()
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
