#!/usr/bin/env python3
"""Live Verification of:
  1. New Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata Speculative Head + `--lookup 4` speed (loop_passes=1)
  2. Separated Goal Token Pools (`<delegate>` isolated worker + `<pool>save/clear</pool>`) on Qwen4 Overseer (loop_passes=2)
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
import subprocess
import sys
import tempfile
import time
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from eval_q4_stitch_project import extract_project_files, stream_chat_split
from local_gpu_guard import ensure_clean_gpu


def main():
    gpu_st = ensure_clean_gpu(min_free_mib=13500, kill_stale=True)
    print(f"=== MTP-PTQ SPECULATIVE + GOAL TOKEN POOLS VERIFICATION | free={gpu_st.get('free_mib')} MiB ===", flush=True)

    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    srv = launcher.start_relay()
    results = {}
    try:
        # ------------------------------------------------------------------
        # TEST 1: New Speculative MTP-ptq Head + `--lookup 4` (loop_passes=1)
        # ------------------------------------------------------------------
        launcher.stop_inkling()
        launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
        launcher.state["qwen4_loop_passes"] = 1
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.start_qwen4(65536)

        eng_log = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/qwen4-engine.log'), encoding="utf-8", errors="replace").read()
        mtp_lines = [ln.strip() for ln in eng_log.splitlines() if "MTP" in ln or "lookup" in ln or "host drafts" in ln or "spec=" in ln][-5:]
        print("  [MTP-PTQ ENGINE LINES]", mtp_lines, flush=True)

        mtp_prompt = (
            "Add a `median(nums)` function to this existing Python file and output the complete updated file cleanly:\n"
            "```python\n"
            "from typing import List\n"
            "def mean(nums: List[float]) -> float:\n"
            "    if not nums: raise ValueError('empty')\n"
            "    return sum(nums) / len(nums)\n"
            "def variance(nums: List[float]) -> float:\n"
            "    m = mean(nums)\n"
            "    return sum((x - m) ** 2 for x in nums) / len(nums)\n"
            "```\n"
        )
        t0 = time.time()
        c_m, r_m, tt_m, tps_m, nch_m, _ = stream_chat_split(
            "qwen4-35b-a3b-balanced",
            [{"role": "user", "content": mtp_prompt}],
            max_tokens=512,
            reasoning_effort="off",
            temperature=0.0,
            max_wall_s=90.0,
        )
        dt_m = round(time.time() - t0, 1)
        print(f"  [MTP-PTQ + LOOKUP 4 SPEED] dt={dt_m}s | ttft={tt_m}ms | speed={tps_m} tok/s | chunks={nch_m}", flush=True)
        results["mtp_ptq_fast_mode"] = {
            "ok": bool("def median" in c_m and tps_m > 0),
            "dt_s": dt_m, "ttft_ms": tt_m, "tps": tps_m, "chunks": nch_m,
            "mtp_log_lines": mtp_lines,
        }

        # ------------------------------------------------------------------
        # TEST 2: Separated Goal Token Pools (`<delegate>` + `<pool>`) on Qwen4 Looped (loop_passes=2)
        # ------------------------------------------------------------------
        launcher.stop_inkling()
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_metacog"] = True
        launcher.state["adaptive_formatting"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        launcher.start_qwen4(65536)

        pool_prompt = (
            "You are acting as the OVERSEER in Separated Goal Token Pool mode for a 2-file Python mini-project (`stats_core.py` and `stats_report.py`).\n"
            "1. IMMEDIATELY delegate building `stats_core.py` to an isolated worker pool using:\n"
            "   `<delegate>worker=self | role=coder | task=Write complete # FILE: stats_core.py defining compute_summary(nums: list[float]) -> dict returning {'count': int, 'min': float, 'max': float, 'mean': float, 'median': float} (raise ValueError on empty list).</delegate>`\n"
            "2. After receiving the clean deliverable from `<delegate>`, save your overseer state with `<pool>save core_done</pool>`.\n"
            "3. Stitch `stats_report.py` on top of `stats_core.py`, defining `format_report(title: str, nums: list[float]) -> str` that imports `compute_summary` from `stats_core` and returns `f\"{title}: n={s['count']} mean={s['mean']:.2f} median={s['median']:.2f} range=[{s['min']:.2f},{s['max']:.2f}]\"`.\n"
            "4. Output BOTH complete files in fenced Python blocks labeled `# FILE: stats_core.py` and `# FILE: stats_report.py`."
        )
        t0 = time.time()
        c_p, r_p, tt_p, tps_p, nch_p, _ = stream_chat_split(
            "qwen4-35b-a3b-balanced",
            [{"role": "user", "content": pool_prompt}],
            max_tokens=4096,
            reasoning_effort="high",
            temperature=0.0,
            max_wall_s=240.0,
        )
        dt_p = round(time.time() - t0, 1)
        st = json.loads(urllib.request.urlopen("http://127.0.0.1:8089/wsp/status", timeout=5).read().decode("utf-8"))
        gp = st.get("goal_pools", {})
        ext = extract_project_files(c_p, r_p, ["stats_core.py", "stats_report.py"])
        code_ok = False
        err_det = ""
        if len(ext) == 2:
            with tempfile.TemporaryDirectory(prefix="q4_pool_") as tmp:
                for fn, src in ext.items():
                    open(str(_nw.safe_path(tmp,fn)), "w", encoding="utf-8").write(src)
                test_py = (
                    "from stats_core import compute_summary\n"
                    "from stats_report import format_report\n"
                    "s = compute_summary([10, 2, 8, 4])\n"
                    "assert s['count'] == 4 and s['min'] == 2 and s['max'] == 10 and abs(s['mean'] - 6.0) < 1e-6 and abs(s['median'] - 6.0) < 1e-6, s\n"
                    "rep = format_report('Latency', [10, 2, 8, 4])\n"
                    "assert rep == 'Latency: n=4 mean=6.00 median=6.00 range=[2.00,10.00]', rep\n"
                    "try:\n"
                    "    compute_summary([]); assert False\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "print('GOAL_POOL_TESTS_PASS!')\n"
                )
                env = dict(os.environ); env["PYTHONPATH"] = tmp
                pr = _nw.evaluate(test_py, cwd=tmp, timeout=6.0)
                code_ok = (pr.returncode == 0)
                err_det = pr.stdout.strip() if code_ok else (pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else "FAIL")
        else:
            err_det = f"extracted={list(ext.keys())}"

        results["goal_token_pools"] = {
            "ok": bool(code_ok and gp.get("delegates_run", 0) >= 1),
            "code_ok": code_ok,
            "dt_s": dt_p, "tps": tps_p,
            "goal_pools_stats": gp,
            "extracted": {k: len(v.splitlines()) for k, v in ext.items()},
            "detail": err_det,
        }
        print(
            f"  [GOAL TOKEN POOLS] ok={results['goal_token_pools']['ok']} | code_ok={code_ok} | "
            f"dt={dt_p}s | delegates={gp.get('delegates_run')} | tokens_offloaded={gp.get('tokens_offloaded')} | "
            f"pool_saves={gp.get('pool_saves')} | detail={err_det}",
            flush=True,
        )

        out_p = os.path.join(Q4_LEDGER, "eval_goal_pools_and_mtp.json")
        json.dump(results, open(out_p, "w", encoding="utf-8"), indent=2)
        print(f"=== SAVED -> {out_p} ===", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()


if __name__ == "__main__":
    main()
