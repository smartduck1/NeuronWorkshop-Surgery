#!/usr/bin/env python3
"""
Harder 20-Probe Stress Benchmark v2 (`wsp_stress_bench_v2.py`) for Qwen4-35B-A3B Looped & Inkling-2-Mini:
Designed as an UNSATURATED yardstick BEFORE Qwen4 LoRA fine-tuning, plus true Pre-Reading KV RESUME test!

Categories (20 Probes + Pre-Reading KV Resume Benchmark):
  - Anchors (2): Factual anchor integrity + exact arithmetic check
  - Hard Reasoning Traps (5): Century leap-year (1900 vs 2000), Monty Hall 4-door, 4-person logic grid,
      closure/late-binding Python trap, recursive recurrence trace
  - Hard Executable Python Coding (5): Dijkstra shortest path with lex tie-break, TTL LRU Cache,
      Arithmetic expression evaluator (parens + unary minus + precedence), FIFO Inventory COGS + shortage guard,
      Interval union + gaps + total coverage
  - Multi-Step Accounting & Covenants (3): Cash-flow with AR/AP working-capital delta, Debt-to-Equity covenant test,
      2-quarter cumulative cash & net-equipment rollup
  - Long-Context Landmark Memory (3): ~5,000-token technical doc with 3 buried specs (start / middle / late)
  - 2-Pass Verified Tools & Science (2): Large-int modular exponentiation via <py>+<exec>, Projectile + bounce physics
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
from typing import Any, Dict, List, Tuple

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)
from wsp_live_port import WspLivePortClient


def _extract_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S | re.I)
    return "\n\n".join(b.strip() for b in blocks) if blocks else txt.strip()


def _run_py_tests(txt: str, tests: str) -> Tuple[bool, str]:
    code = _extract_code(txt)
    try:
        p = _nw.evaluate(code + '\n\n' + tests, timeout=6.0)
        return (p.returncode == 0), ("PASS" if p.returncode == 0 else (p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "FAIL"))
    except Exception as e:
        return False, str(e)


def _has_num(txt: str, target: float, tol: float = 0.05) -> bool:
    c = txt.replace(",", "")
    for m in re.findall(r"-?\d+(?:\.\d+)?", c):
        try:
            if abs(float(m) - target) <= tol:
                return True
        except Exception:
            pass
    return False


def _build_haystack_doc() -> str:
    """~4,800-token technical spec haystack with 3 buried landmark facts at start, middle, and late."""
    filler_chunk = (
        "Subsystem Telemetry Spec Block: Thermal regulation manifold maintains coolant flow between 1.8 and 2.4 L/min "
        "across auxiliary heat exchangers under nominal load. Bus voltage nominal 48.2V DC with +/- 1.5% ripple tolerance. "
        "Diagnostic watchdog polls secondary rail impedance every 250ms and logs CRC-32 frames to ring buffer sector 0x4A. "
    )
    parts = [
        "=== APEX-9 LONG-HORIZON ARCHITECTURE MANUAL ===\n",
        "SECTION 1 (EARLY LANDMARK): The primary cryptographic vault override code for Reactor Bay 4 is `OMEGA-7741-KILO`.\n",
        (filler_chunk + "\n") * 28,
        "SECTION 2 (MIDDLE LANDMARK): The emergency coolant pressure ceiling for Turbine Loop C is exactly `418.5 kPa` (never 420 kPa).\n",
        (filler_chunk + "\n") * 28,
        "SECTION 3 (LATE LANDMARK): Chief Safety Officer signing authority transfers to `Dr. Nadia Kestrel` after 18:00 UTC.\n",
        (filler_chunk + "\n") * 12,
    ]
    return "".join(parts)


HAYSTACK = _build_haystack_doc()


PROBES_V2: List[Dict[str, Any]] = [
    # --- Anchors (2) ---
    {
        "id": "A1_anchors", "cat": "anchor", "effort": "off", "max_tok": 64,
        "prompt": "One short line: capital of Japan, chemical symbol for Silver, and atomic number of Carbon.",
        "verify": lambda t: all(w in t.lower() for w in ("tokyo", "ag", "6")),
    },
    {
        "id": "A2_exact_arith", "cat": "anchor", "effort": "high", "max_tok": 256,
        "prompt": "Compute 1847 * 293 + 619 exactly (use <calc> if helpful). End with `FINAL: <int>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*541,?790\b", t, re.I)),
    },
    # --- Hard Reasoning Traps (5) ---
    {
        "id": "R1_century_leap", "cat": "reason", "effort": "high", "max_tok": 512,
        "prompt": "What date is exactly 3 days after February 27, 1900? Remember the Gregorian century rule! End with `FINAL: <Month Day>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*March\s+2\b", t, re.I)),
    },
    {
        "id": "R2_monty_4door", "cat": "reason", "effort": "high", "max_tok": 600,
        "prompt": "In a 4-door Monty Hall game (1 car, 3 goats), you pick Door 1. The host (who knows where the car is) opens ONE other door showing a goat, leaving 2 unchosen closed doors. If you switch uniformly to one of those 2 remaining unchosen doors, what is your exact probability of winning as a reduced fraction a/b? End with `FINAL: a/b`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*3/8\b", t, re.I)),
    },
    {
        "id": "R3_logic_grid", "cat": "reason", "effort": "high", "max_tok": 700,
        "prompt": "Four engineers (Ana, Ben, Cleo, Dan) each use a distinct language (Rust, Go, Python, C++). Clues: (1) Ana does not use Rust or C++. (2) The Go user sits directly left of Ben, so Ben does not use Go. (3) Cleo uses either Rust or Python. (4) Dan uses C++. (5) Ana does not use Python. Who uses Rust? End with `FINAL: <Name>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*Cleo\b", t, re.I)),
    },
    {
        "id": "R4_closure_trap", "cat": "reason", "effort": "high", "max_tok": 600,
        "prompt": "Trace this Python code carefully without running tools and give the exact printed integer:\n```python\nfns = [lambda x: x + i for i in range(4)]\ni = 10\nprint(sum(f(1) for f in fns))\n```\nEnd with `FINAL: <int>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*16\b", t, re.I)),
    },
    {
        "id": "R5_recurrence", "cat": "reason", "effort": "high", "max_tok": 600,
        "prompt": "A sequence satisfies a_0 = 2, a_1 = 5, and a_n = 2*a_{n-1} - a_{n-2} + 3 for n >= 2. Find a_6 exactly. End with `FINAL: <int>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*65\b", t, re.I)),
    },
    # --- Hard Executable Python Coding (5) ---
    {
        "id": "C1_dijkstra_tie", "cat": "code", "effort": "high", "max_tok": 1024,
        "prompt": "Write clean Python `shortest_path(graph, start, goal)` where `graph` maps node -> list of `(neighbor, weight)` with non-negative weights. Return `(min_cost, path_list)` using Dijkstra; if multiple shortest paths exist, return the lexicographically smallest `path_list`. Return `(None, [])` if unreachable. Output ONLY a ```python``` block.",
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
        "id": "C2_lru_ttl", "cat": "code", "effort": "high", "max_tok": 1024,
        "prompt": "Write a Python class `TTLLRUCache(capacity: int)` with `put(key, value, ttl, now)` and `get(key, now)` (returns `-1` if missing or expired where expired means `now >= expire_time`). Accessing a non-expired key refreshes recency (NOT expiry). Evict expired keys first before evicting LRU on capacity overflow. Output ONLY a ```python``` block.",
        "verify": lambda t: _run_py_tests(
            t,
            "c=TTLLRUCache(2)\n"
            "c.put('a',1,ttl=5,now=0); c.put('b',2,ttl=10,now=1)\n"
            "assert c.get('a',now=4)==1\n"
            "assert c.get('a',now=5)==-1\n"
            "c.put('c',3,ttl=10,now=6)\n"
            "assert c.get('b',now=7)==2 and c.get('c',now=7)==3\n"
            "c.put('d',4,ttl=10,now=8)\n"
            "assert c.get('b',now=9)==-1 and c.get('c',now=9)==3 and c.get('d',now=9)==4\n"
        )[0],
    },
    {
        "id": "C3_expr_parser", "cat": "code", "effort": "high", "max_tok": 1024,
        "prompt": "Write a pure-Python function `eval_expr(s: str) -> float` WITHOUT calling `eval`, `exec`, or `ast` that evaluates arithmetic strings supporting `+`, `-`, `*`, `/`, nested parentheses `(...)`, spaces, floats, and unary minus (e.g. `-(3 + 4) * -2`). Output ONLY a ```python``` block.",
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
    {
        "id": "C4_fifo_guard", "cat": "code", "effort": "high", "max_tok": 1024,
        "prompt": "Write a Python function `fifo_cogs(lots, sold_qty)` where `lots` is a list of `(qty, unit_cost)` tuples in chronological order. Return `(cogs, ending_inventory_value)` as floats without mutating input `lots`. Raise `ValueError` if `sold_qty < 0` or `sold_qty > total_qty`. Output ONLY a ```python``` block.",
        "verify": lambda t: _run_py_tests(
            t,
            "orig=[(10,5.0),(20,8.0),(15,10.0)]\n"
            "cogs,endv=fifo_cogs(orig,25)\n"
            "assert abs(cogs-170.0)<1e-6 and abs(endv-190.0)<1e-6 and orig==[(10,5.0),(20,8.0),(15,10.0)]\n"
            "ok=False\n"
            "try: fifo_cogs(orig,50)\n"
            "except ValueError: ok=True\n"
            "assert ok\n"
        )[0],
    },
    {
        "id": "C5_intervals_cov", "cat": "code", "effort": "high", "max_tok": 1024,
        "prompt": "Write Python `interval_summary(intervals)` taking list of `(start, end)` tuples. Return `(merged, gaps, total_covered)` where `merged` merges overlapping or touching intervals, `gaps` are strictly open gaps between consecutive merged intervals, and `total_covered` is sum of lengths of `merged`. Handle empty input cleanly (`([], [], 0)`). Output ONLY a ```python``` block.",
        "verify": lambda t: _run_py_tests(
            t,
            "assert interval_summary([]) == ([], [], 0)\n"
            "m,g,tot = interval_summary([(5,8),(1,3),(3,5),(10,14),(12,15)])\n"
            "assert m == [(1,8),(10,15)] and g == [(8,10)] and tot == 12\n"
        )[0],
    },
    # --- Multi-Step Accounting & Covenants (3) ---
    {
        "id": "B1_wc_cashflow", "cat": "acct", "effort": "high", "max_tok": 700,
        "prompt": "Company starts Q1 with Cash=$80,000. Q1 Net Income=$24,000, Depreciation=$6,000, Accounts Receivable INCREASED by $9,500, Inventory DECREASED by $4,200, Accounts Payable INCREASED by $3,800, CapEx=$15,000, and Debt Repaid=$10,000. Compute Operating Cash Flow (OCF) and Ending Cash exactly. End with `FINAL: OCF=<int>, END_CASH=<int>`.",
        "verify": lambda t: _has_num(t, 28500) and _has_num(t, 83500),
    },
    {
        "id": "B2_covenant", "cat": "acct", "effort": "high", "max_tok": 700,
        "prompt": "Start of year: Cash=40000, NetEquip=60000, Debt=55000, Equity=45000. During the year: Net Income=18000, Dep=8000, CapEx=12000, New Debt Issued=25000, Dividends Paid=5000. Compute Ending Debt, Ending Equity, and Debt-to-Equity ratio. Bank covenant requires Debt/Equity <= 1.35. Does the company PASS or BREACH? End with `FINAL: <PASS|BREACH>, DE=<float>`.",
        # End Debt = 80000, End Equity = 45000 + 18000 - 5000 = 58000, D/E = 80000/58000 = 1.3793 -> BREACH!
        "verify": lambda t: ("breach" in t.lower()) and _has_num(t, 1.38, tol=0.02),
    },
    {
        "id": "B3_2q_acct", "cat": "acct", "effort": "high", "max_tok": 900,
        "prompt": "Q1 start: cash=50000, equip=0, debt=0, equity=50000. Q1: capex=12000, dep=3000, rev=45150, cogs=25200, opex=8500 (so Q1 NI=8450). Q2: capex=0, dep=3000, rev=60300, cogs=38640, opex=8500 (so Q2 NI=10160). Use `<acct>` if helpful and report Q2 Ending Cash and Q2 Ending Equity. End with `FINAL: CASH=<int>, EQUITY=<int>`.",
        "verify": lambda t: _has_num(t, 62610) and _has_num(t, 68610),
    },
    # --- Long-Context Landmark Memory (~5,000 tokens!) (3) ---
    {
        "id": "M1_early_needle", "cat": "memory", "effort": "high", "max_tok": 256,
        "prompt": HAYSTACK + "\nQUESTION: What is the exact primary cryptographic vault override code for Reactor Bay 4? End with `FINAL: <code>`.",
        "verify": lambda t: "OMEGA-7741-KILO" in t.upper(),
    },
    {
        "id": "M2_mid_needle", "cat": "memory", "effort": "high", "max_tok": 256,
        "prompt": HAYSTACK + "\nQUESTION: What is the exact emergency coolant pressure ceiling for Turbine Loop C in kPa? End with `FINAL: <value> kPa`.",
        "verify": lambda t: _has_num(t, 418.5, tol=0.05),
    },
    {
        "id": "M3_all_3_landmarks", "cat": "memory", "effort": "high", "max_tok": 360,
        "prompt": HAYSTACK + "\nQUESTION: List ALL THREE key facts from Sections 1, 2, and 3: (1) Reactor Bay 4 override code, (2) Turbine Loop C pressure ceiling, (3) Chief Safety Officer after 18:00 UTC.",
        "verify": lambda t: ("OMEGA-7741-KILO" in t.upper()) and _has_num(t, 418.5, tol=0.05) and ("nadia kestrel" in t.lower()),
    },
    # --- 2-Pass Verified Tools & Science (2) ---
    {
        "id": "T1_2pass_modexp", "cat": "tool", "effort": "high", "max_tok": 600,
        "prompt": "Compute `pow(137, 2026, 999983)` exactly using `<py>` and `<exec>` (2-pass verified). End with `FINAL: <int>`.",
        "verify": lambda t: _has_num(t, pow(137, 2026, 999983), tol=0.5),
    },
    {
        "id": "S1_physics_range", "cat": "science", "effort": "high", "max_tok": 700,
        "prompt": "A cannonball is launched from a 45 m cliff at 30 m/s at 30 degrees above horizontal (g = 9.81 m/s^2, no air drag). Compute the exact horizontal distance (meters, to 1 decimal place) when it hits y = 0. End with `FINAL: <float>`.",
        # vy0 = 15, vx0 = 25.9808; 45 + 15t - 4.905 t^2 = 0 -> t = (15 + sqrt(225 + 882.9))/9.81 = 4.9220s -> x = 127.88 m
        "verify": lambda t: _has_num(t, 127.9, tol=0.6),
    },
]


def _stream_chat(model_id: str, messages: list, max_tokens: int, effort: str = "high") -> Tuple[str, float, float, int]:
    body: Dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "messages": messages,
    }
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    ttft = None
    chunks = 0
    out = []
    with urllib.request.urlopen(req, timeout=360) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = (json.loads(s[6:])["choices"][0].get("delta") or {})
                    piece = d.get("content") or d.get("reasoning_content") or ""
                    if piece:
                        if ttft is None:
                            ttft = (time.time() - t0) * 1000.0
                        chunks += 1
                        out.append(piece)
                except Exception:
                    pass
    tot_s = max(1e-3, time.time() - t0)
    decode_s = max(1e-3, tot_s - ((ttft or 0.0) / 1000.0))
    tps = chunks / decode_s if chunks > 2 else 0.0
    return "".join(out), round(ttft or 0.0, 1), round(tps, 2), chunks


def main():
    model_id = sys.argv[1] if len(sys.argv) > 1 else "qwen4-35b-a3b-balanced"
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
        launcher.state["active_model"] = model_id
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        if model_id == "qwen4-35b-a3b-balanced":
            launcher.state["qwen4_loop_passes"] = 2
            launcher.state["adaptive_loop"] = False
            launcher.start_qwen4(65536)
        else:
            launcher.start_inkling(16384)

        # 0. Test true Pre-Reading KV RESUME speedup (matching reasoning_effort="off"!)
        print(f"=== STRESS BENCHMARK v2 ({model_id}) — 20 PROBES + PRE-READING KV RESUME ===", flush=True)
        pre_draft = HAYSTACK + "\nQUESTION: Summarize the 3 key facts from Sections 1, 2, and 3 in one sentence. "
        pr = launcher.run_preread_prefill([], pre_draft, source="bench_v2", reasoning_effort="off")
        _, send_ttft, send_tps, _ = _stream_chat(model_id, [{"role": "user", "content": pre_draft + "Be brief."}], 64, "off")
        speedup = round(pr.get("ms", 0.0) / max(1.0, send_ttft), 2) if pr.get("ran") else None
        print(f"  [PREREAD-KV] prewarm={pr.get('ms')}ms -> post-preread Send TTFT={send_ttft}ms (speedup={speedup}x!)", flush=True)

        # 1. Run all 20 probes
        rows = []
        by_cat: Dict[str, List[bool]] = {}
        for prb in PROBES_V2:
            eff = prb["effort"] if model_id == "qwen4-35b-a3b-balanced" else ""
            txt, ttft, tps, nch = _stream_chat(model_id, [{"role": "user", "content": prb["prompt"]}], prb["max_tok"], eff)
            ok = bool(prb["verify"](txt))
            by_cat.setdefault(prb["cat"], []).append(ok)
            rows.append({
                "id": prb["id"], "cat": prb["cat"], "ok": ok,
                "ttft_ms": ttft, "tps": tps, "chunks": nch, "tail": txt[-140:].replace("\n", " "),
            })
            print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:18s} ({prb['cat']:7s}) | ttft={ttft:7.1f}ms | {tps:5.1f} tok/s | chunks={nch:4d}", flush=True)

        total_ok = sum(1 for r in rows if r["ok"])
        cat_summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
        tel = port_cli.read_telemetry()
        summary = {
            "model": model_id,
            "score": total_ok,
            "max_score": len(PROBES_V2),
            "by_category": cat_summary,
            "preread": {"prewarm_ms": pr.get("ms"), "send_ttft_ms": send_ttft, "speedup_x": speedup},
            "gpu_passes": tel.get("total_passes"),
            "active_note_slots": tel.get("active_note_slots"),
            "rows": rows,
        }
        out_p = os.path.join(WSP_DIR, "q4_surgery_ledger" if "qwen4" in model_id else "local_surgery_ledger", f"stress_bench_v2_{model_id}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\n=== RESULT ({model_id}): {total_ok}/{len(PROBES_V2)} | {cat_summary} | saved -> {out_p} ===", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
