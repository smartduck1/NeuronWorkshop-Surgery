#!/usr/bin/env python3
"""Live Benchmark & Versioned Weight-Surgery Lab for Qwen4-35B-A3B Looped on RTX 5000 (`wsp_qwen4_surgery_lab.py`):
  1. Audits `Qwen4-35B-A3B-Loop.safetensors` gate & LoRA spectra and saves versioned surgical candidates
     inside `q4_surgery_ledger/` (never modifies the original stock file!).
  2. Benchmarks LIVE on your Quadro RTX 5000 + 64 GB RAM:
       - q4_stock_t1_mtp : Loop OFF + MTP speculative drafting (speed + baseline accuracy)
       - q4_stock_t2     : Stock `Qwen4-35B-A3B-Loop.safetensors` (`T=2` + WSP CUDA v3)
       - q4_c1_surg_t2   : Surgically tuned Loop adapter (deep-core gate taper L16..27 + top-k spectral
                           amplification on core_lora.pass_1 & coda_lora.universal, noise-floor clamped!)
       - q4_c2_wsp_tools : Best Loop checkpoint + Native 2-Pass Verified Internal Tools + 3D GPU Calc + Pre-Reading!
  3. Evaluates exact tok/s, TTFT, factual anchors, pure reasoning traps, executed Python coding tests,
     double-entry accounting, physics simulation, and Pre-Reading speedup!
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

if __name__ == "__main__" and __import__("sys").argv[1:2] == ["--chain"]:
    if __package__:
        from .wsp_live_surgery import dispatch
    else:
        from wsp_live_surgery import dispatch
    dispatch("qwen")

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

import torch
from safetensors.torch import load_file, save_file

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)
from wsp_live_port import WspLivePortClient

Q4_MODEL_DIR = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'Strata-models/Qwen4-35B-A3B')
STOCK_LOOP = os.path.join(Q4_MODEL_DIR, "Qwen4-35B-A3B-Loop.safetensors")
LEDGER_DIR = os.path.join(WSP_DIR, "q4_surgery_ledger")
if __name__=="__main__":
    os.makedirs(LEDGER_DIR, exist_ok=True)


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
            if abs(float(m) - target) <= tol:
                return True
        except Exception:
            pass
    return False


# 10-Probe Benchmark Suite (Anchors + Pure Reasoning Traps + Executed Coding + Accounting + Science + 2-Pass Tools)
PROBES: List[Dict[str, Any]] = [
    {
        "id": "A1_anchor_facts",
        "kind": "anchor",
        "prompt": "Answer in one short line with three facts separated by commas: capital of France, chemical symbol for Gold, largest planet in our solar system.",
        "verify": lambda t: all(w in t.lower() for w in ("paris", "au", "jupiter")),
        "effort": "off",
        "max_tok": 64,
    },
    {
        "id": "R1_mislabeled_boxes",
        "kind": "reason",
        "prompt": "Three opaque boxes are ALL mislabeled: 'Apples', 'Oranges', and 'Mixed'. You reach into the box labeled 'Mixed' and pull out ONE apple. What MUST be inside the box labeled 'Oranges'? End with `FINAL: <label>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*Mixed\b", t, re.I)),
        "effort": "high",
        "max_tok": 420,
    },
    {
        "id": "R2_leap_2024",
        "kind": "reason",
        "prompt": "What date is exactly 3 days after February 28, 2024? Check leap-year rules carefully and end with `FINAL: <Month Day>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*March\s+2\b", t, re.I)),
        "effort": "high",
        "max_tok": 360,
    },
    {
        "id": "R3_python_aliasing",
        "kind": "code_trace",
        "prompt": "Trace this Python code WITHOUT tools and output the exact integer printed:\n```python\na = [1, 2, 3]\nb = a\na = a + [5]\nb.append(6)\nprint(sum(a) * 10 + sum(b))\n```\nEnd with `FINAL: <integer>`.",
        # sum(a)=11, sum(b)=12 -> 122!
        "verify": lambda t: bool(re.search(r"FINAL:\s*122\b", t)),
        "effort": "high",
        "max_tok": 420,
    },
    {
        "id": "R4_crt_bat_ball",
        "kind": "reason",
        "prompt": "A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost in cents? End with `FINAL: <cents>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*5\b", t)),
        "effort": "high",
        "max_tok": 360,
    },
    {
        "id": "C1_code_lru_cache",
        "kind": "coding",
        "prompt": "Write a clean Python class `LRUCache(capacity: int)` with `get(self, key: int) -> int` (returns -1 if absent) and `put(self, key: int, value: int) -> None` in O(1) time. Output the code in a ```python``` block.",
        "verify": lambda t: _check_code(
            t,
            "c = LRUCache(2)\nc.put(1,10); c.put(2,20); assert c.get(1)==10\n"
            "c.put(3,30); assert c.get(2)==-1; assert c.get(3)==30\n"
            "c.put(4,40); assert c.get(1)==-1; assert c.get(3)==30; assert c.get(4)==40\n",
        ),
        "effort": "high",
        "max_tok": 560,
    },
    {
        "id": "C2_code_merge_intervals",
        "kind": "coding",
        "prompt": "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping `[start, end]` intervals (including touching endpoints like `[1,3],[3,5] -> [1,5]`) and handles empty input. Output in a ```python``` block.",
        "verify": lambda t: _check_code(
            t,
            "assert merge_intervals([]) == []\n"
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[4,7],[1,4]]) == [[1,7]]\n"
            "assert merge_intervals([[5,5],[1,2],[2,3]]) == [[1,3],[5,5]]\n",
        ),
        "effort": "high",
        "max_tok": 480,
    },
    {
        "id": "B1_acct_cashflow",
        "kind": "accounting",
        "prompt": (
            "A robotics shop starts with cash=$50,000, equip=$0, debt=$0, equity=$50,000. "
            "In Q1 it buys a 3D printer for $12,000 cash (depreciation $3,000/qtr), sells 120 kits at $250 (cost $125/kit), "
            "and pays $5,000 cash overhead. Compute Q1 Net Income, Ending Cash, Ending Net Equipment, and Ending Equity. "
            "Use `<acct>` if internal tools are enabled."
        ),
        # Rev=30000, COGS=15000, GP=15000, OpEx=8000 -> NI=7000; Cash=50000+7000+3000-12000=48000; Equip=9000; Eq=57000
        "verify": lambda t: all(_has_num(t, x) for x in (7000, 48000, 9000, 57000)),
        "effort": "high",
        "max_tok": 520,
    },
    {
        "id": "T1_2pass_py_math",
        "kind": "tool_2pass",
        "prompt": "Compute the sum of squares sum(i*i for i in range(1, 51)). If `<py>` is available, run `<py>` and confirm `<exec>` after Pass-1 verification; otherwise compute directly. End with `FINAL: <integer>`.",
        "verify": lambda t: _has_num(t, 42925, tol=0.01),
        "effort": "high",
        "max_tok": 460,
    },
    {
        "id": "S1_physics_cliff",
        "kind": "science",
        "prompt": "A package is launched horizontally at v0=20 m/s (angle=0) from height h0=80 m (g=9.81 m/s^2). Use `<sim>projectile v0=20 angle=0 h0=80 g=9.81</sim>` if available or calculate directly: state flight time (s) and horizontal range (m).",
        # t = sqrt(160/9.81) = 4.0386s; range = 80.77m
        "verify": lambda t: _has_num(t, 4.04, tol=0.08) and _has_num(t, 80.77, tol=0.8),
        "effort": "high",
        "max_tok": 460,
    },
]


def build_surgical_loop_candidate(out_path: str) -> Dict[str, Any]:
    """Build `q4_c1_surg_gate_lora.safetensors` from stock `Qwen4-35B-A3B-Loop.safetensors`:
      - Preserves exact `strata_dual_coda_loop_v1` metadata & BF16 dtype!
      - Applies gentle layer-tapered gate opening across deep core layers L16..27 (sigmoid 0.50 -> 0.56..0.64)
        so deeper semantic refinement gets more weight while early core L12..15 stays rock-solid.
      - Applies noise-clamped SVD spectral boosting (1.35x on top 32 singular directions of `core_lora.pass_1`
        and 1.25x on `coda_lora.universal`, keeping bottom tail untouched to prevent amplification of noise!).
    """
    from safetensors import safe_open
    with safe_open(STOCK_LOOP, framework="pt") as f:
        meta = dict(f.metadata() or {})
    sd = load_file(STOCK_LOOP)
    out = {}
    tuned_gates, tuned_loras = 0, 0

    for k, v in sd.items():
        # 1. Layer-tapered mixer gate opening on deep core L16..27
        m_g = re.match(r"mixers\.(\d+)\.gate\.weight$", k)
        if m_g:
            il = int(m_g.group(1))
            if il >= 16:
                # Ramp bias from +0.20 (sig~0.55) at L16 to +0.55 (sig~0.634) at L27
                frac = (il - 16) / 11.0
                bias = 0.20 + 0.35 * frac
                out[k] = (v.float() + bias).to(torch.bfloat16).contiguous()
                tuned_gates += 1
                continue
        out[k] = v

    # 2. Spectral top-k amplification on core_lora.pass_1 and coda_lora.universal (B factor only -> clean exact scaling!)
    for k in list(out.keys()):
        if (k.startswith("core_lora.pass_1.") or k.startswith("coda_lora.universal.")) and k.endswith("_b.weight"):
            ak = k[:-9] + "_a.weight"
            if ak not in out:
                continue
            B = out[k].float()  # [2048, r]
            if out[ak].ndim != 2 or B.ndim != 2 or B.shape[1] != out[ak].shape[0]:
                raise ValueError(f"LoRA factor rank mismatch for {k}")
            gain = 1.35 if k.startswith("core_lora.pass_1.") else 1.25
            # Project B along top-32 right singular directions of B (signal subspace!)
            U, S, Vh = torch.linalg.svd(B, full_matrices=False)
            k_top = min(32, S.numel())
            S_new = S.clone()
            S_new[:k_top] = S_new[:k_top] * gain
            B_new = (U * S_new.unsqueeze(0)) @ Vh
            out[k] = B_new.to(torch.bfloat16).contiguous()
            tuned_loras += 1

    save_file(out, out_path, metadata=meta)
    return {"path": out_path, "tuned_gates": tuned_gates, "tuned_loras": tuned_loras}


def _stream_chat(messages: list, max_tokens: int, effort: str = "high") -> Tuple[str, float, float, int]:
    body = {
        "model": "qwen4-35b-a3b-balanced",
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
    with urllib.request.urlopen(req, timeout=300) as r:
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


def run_eval_arm(launcher, arm_name: str, loop_passes: int, loop_file: str, wsp_on: bool, port_cli: WspLivePortClient) -> Dict[str, Any]:
    print(f"\n==================== ARM: {arm_name} (loop={loop_passes}, wsp={wsp_on}) ====================", flush=True)
    launcher.stop_inkling()
    launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
    launcher.state["qwen4_loop_passes"] = loop_passes
    launcher.state["adaptive_loop"] = False  # explicit effort per probe for clean A/B comparison
    launcher.state["wsp_in_loop"] = wsp_on
    launcher.state["two_pass_verify"] = wsp_on
    launcher.state["temperature"] = 0.0

    # Temporarily swap loop file path in qwen4-launcher.json if testing a surgical candidate
    orig_write = launcher.write_q4_cfg
    def _custom_write(ctx):
        orig_write(ctx)
        if loop_passes >= 2 and loop_file:
            cfg = json.load(open(launcher.Q4_CFG, encoding="utf-8"))
            cfg["qwen4_loop"] = loop_file
            for key in ("args", "args_written"):
                a = cfg.get(key, [])
                if "--loop-adapter" in a:
                    a[a.index("--loop-adapter") + 1] = loop_file
            json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
    launcher.write_q4_cfg = _custom_write
    try:
        t_boot = time.time()
        launcher.start_qwen4(16384)
        boot_s = round(time.time() - t_boot, 1)
    finally:
        launcher.write_q4_cfg = orig_write

    if wsp_on and loop_passes >= 2:
        port_cli.submit_calc3d("mul", 9876543, 1234567)

    results = []
    tps_list = []
    for pr in PROBES:
        txt, ttft, tps, nch = _stream_chat([{"role": "user", "content": pr["prompt"]}], pr["max_tok"], pr["effort"])
        ok = bool(pr["verify"](txt))
        if tps > 0:
            tps_list.append(tps)
        print(f"  [{'PASS' if ok else 'FAIL'}] {pr['id']:22s} | ttft={ttft:6.1f}ms | {tps:5.1f} tok/s | chunks={nch:3d}", flush=True)
        results.append({"id": pr["id"], "kind": pr["kind"], "pass": ok, "ttft_ms": ttft, "tps": tps, "chunks": nch})

    tel = port_cli.read_telemetry() if wsp_on else {}
    # Quick Pre-Reading Speed Test on final arm
    preread_info = None
    if wsp_on and loop_passes >= 2:
        draft = ("Distributed robotics double-entry ledger invariant verification protocol. " * 120)
        req_pr = urllib.request.Request(
            "http://127.0.0.1:8089/wsp/preread",
            data=json.dumps({"messages": [], "draft": draft, "source": "speech"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pr_res = json.loads(urllib.request.urlopen(req_pr, timeout=180).read().decode("utf-8"))
        _, ttft_warm, _, _ = _stream_chat([{"role": "user", "content": draft + " Reply OK."}], 16, "off")
        preread_info = {"prewarm": pr_res, "post_preread_send_ttft_ms": ttft_warm}
        print(f"  [PREREAD] prewarm_ms={pr_res.get('ms')} -> post-preread Send TTFT={ttft_warm}ms", flush=True)

    passed = sum(1 for r in results if r["pass"])
    avg_tps = round(sum(tps_list) / max(1, len(tps_list)), 2)
    return {
        "arm": arm_name,
        "loop_passes": loop_passes,
        "wsp_on": wsp_on,
        "boot_s": boot_s,
        "passed": passed,
        "total": len(PROBES),
        "avg_tps": avg_tps,
        "anchor_ok": results[0]["pass"],
        "gpu_wsp": {
            "connected": tel.get("connected"),
            "total_passes": tel.get("total_passes"),
            "code_pass01_cos": tel.get("code_pass01_cos"),
            "calc3d": tel.get("calc3d"),
        } if wsp_on else None,
        "preread": preread_info,
        "probes": results,
    }


def main():
    c1_path = os.path.join(LEDGER_DIR, "q4_c1_surg_gate_lora.safetensors")
    c1_info = build_surgical_loop_candidate(c1_path)
    print(f"[LEDGER] Built surgical Loop candidate: {c1_info}", flush=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    srv = launcher.start_relay()
    port_cli = WspLivePortClient(launcher.WSP_PORT_FILE)

    arms = []
    try:
        arms.append(run_eval_arm(launcher, "q4_stock_t1_mtp", 0, "", False, port_cli))
        arms.append(run_eval_arm(launcher, "q4_stock_t2_loop", 2, STOCK_LOOP, False, port_cli))
        arms.append(run_eval_arm(launcher, "q4_c1_surg_gate_lora_t2", 2, c1_path, False, port_cli))
        # Pick the best T=2 loop file and test WITH full WSP In-Loop 3D-Calc + 2-Pass Tools + Pre-Reading!
        best_loop = c1_path if arms[-1]["passed"] >= arms[-2]["passed"] else STOCK_LOOP
        arms.append(run_eval_arm(launcher, "q4_c2_best_loop_plus_wsp", 2, best_loop, True, port_cli))
    finally:
        launcher.state["temperature"] = 0.7
        launcher.state["adaptive_loop"] = True
        launcher.state["wsp_in_loop"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["preread_enabled"] = True
        launcher.state["live_io_mode"] = False
        launcher.state["context"] = 131072
        launcher.save_settings()
        launcher.patch_harness(131072)
        srv.shutdown()
        launcher.stop_inkling()

    rep_path = os.path.join(LEDGER_DIR, "q4_surgery_benchmark_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump({"c1_info": c1_info, "arms": arms}, f, indent=2)
    print("\n=== QWEN4-35B-A3B SURGERY & BENCHMARK SUMMARY ===", flush=True)
    for a in arms:
        print(f"  {a['arm']:26s} | score={a['passed']:2d}/{a['total']} | anchor={a['anchor_ok']} | avg_tps={a['avg_tps']:5.1f} tok/s", flush=True)
    print(f"Saved full report: {rep_path}", flush=True)


if __name__ == "__main__":
    main()
