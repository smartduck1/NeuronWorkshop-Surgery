#!/usr/bin/env python3
"""Read-only 28-Probe Full Benchmark (`wsp_stress_bench_v2` 20 + `wsp_count_plan_bench` 8 + Pre-Read KV)
against any surgical Qwen4 adapter in `q4_surgery_ledger/` WITHOUT editing `inkling_launcher.pyw` on disk!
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

import argparse
import importlib.machinery
import importlib.util
import json
import os
import sys
import time
from typing import Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_live_port import WspLivePortClient
from wsp_stress_bench_v2 import HAYSTACK, PROBES_V2, _stream_chat
from wsp_count_plan_bench import PROBES as PROBES_CP


def run_full_28(tag: str, loop_path: str) -> Dict:
    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)

    orig_write = launcher.write_q4_cfg
    def _patched_write(ctx):
        orig_write(ctx)
        cfg = json.load(open(launcher.Q4_CFG, encoding="utf-8"))
        for k in ("args", "args_written"):
            a = cfg.get(k, [])
            if "--loop-adapter" in a:
                a[a.index("--loop-adapter") + 1] = loop_path
        cfg["qwen4_loop"] = loop_path
        json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
    launcher.write_q4_cfg = _patched_write

    port_cli = WspLivePortClient(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_live_port.bin'))
    srv = launcher.start_relay()
    t_start = time.time()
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

        print(f"=== [0/2] PRE-READ KV RESUME TEST ({tag}) ===", flush=True)
        pre_draft = HAYSTACK + "\nQUESTION: Summarize the 3 key facts from Sections 1, 2, and 3 in one sentence. "
        pr = launcher.run_preread_prefill([], pre_draft, source="full28", reasoning_effort="off")
        _, send_ttft, _, _ = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": pre_draft + "Be brief."}], 64, "off")
        speedup = round(pr.get("ms", 0.0) / max(1.0, send_ttft), 2) if pr.get("ran") else None
        print(f"  [PREREAD-KV] prewarm={pr.get('ms')}ms -> post-preread TTFT={send_ttft}ms (speedup={speedup}x)", flush=True)

        print(f"\n=== [1/2] STRESS BENCHMARK v2 — 20 PROBES ({tag}) ===", flush=True)
        v2_rows = []
        by_cat: Dict[str, List[bool]] = {}
        for prb in PROBES_V2:
            t0 = time.time()
            try:
                txt, ttft, tps, nch = _stream_chat(
                    "qwen4-35b-a3b-balanced",
                    [{"role": "user", "content": prb["prompt"]}],
                    prb["max_tok"],
                    prb["effort"],
                )
                ok = bool(prb["verify"](txt))
            except Exception as e:
                txt, ttft, tps, nch, ok = f"ERR: {e}", 0.0, 0.0, 0, False
            dt = round(time.time() - t0, 1)
            by_cat.setdefault(prb["cat"], []).append(ok)
            used_py = "<py>" in txt.lower()
            v2_rows.append({
                "id": prb["id"], "cat": prb["cat"], "ok": ok,
                "dt_s": dt, "ttft_ms": ttft, "tps": tps, "chunks": nch,
                "used_py": used_py, "tail": txt[-140:].replace("\n", " "),
            })
            flag = " [used <py>]" if (prb["id"] == "R4_closure_trap" and used_py) else ""
            print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:18s} ({prb['cat']:7s}) | {dt:5.1f}s | {tps:5.1f} t/s | chunks={nch:4d}{flag}", flush=True)

        v2_score = sum(1 for r in v2_rows if r["ok"])
        v2_cats = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
        print(f"--- STRESS v2 ({tag}): {v2_score}/{len(PROBES_V2)} | {v2_cats} ---", flush=True)

        print(f"\n=== [2/2] COUNT + BATCH + PLAN BENCHMARK — 8 PROBES ({tag}) ===", flush=True)
        cp_rows = []
        for prb in PROBES_CP:
            t0 = time.time()
            try:
                txt, ttft, tps, nch = _stream_chat(
                    "qwen4-35b-a3b-balanced",
                    [{"role": "user", "content": prb["prompt"]}],
                    prb["max_tok"],
                    "high",
                )
                ok = bool(prb["verify"](txt))
            except Exception as e:
                txt, ttft, tps, nch, ok = f"ERR: {e}", 0.0, 0.0, 0, False
            dt = round(time.time() - t0, 1)
            cp_rows.append({
                "id": prb["id"], "cat": prb["cat"], "ok": ok,
                "dt_s": dt, "ttft_ms": ttft, "tps": tps, "chunks": nch,
                "used_count": "<count>" in txt.lower(),
                "tail": txt[-150:].replace("\n", " "),
            })
            print(f"  [{'PASS' if ok else 'FAIL'}] {prb['id']:18s} ({prb['cat']:9s}) | {dt:5.1f}s | {tps:5.1f} t/s | chunks={nch:4d}", flush=True)

        cp_score = sum(1 for r in cp_rows if r["ok"])
        tel = port_cli.read_telemetry()
        out = {
            "tag": tag,
            "loop_path": loop_path,
            "elapsed_s": round(time.time() - t_start, 1),
            "preread": {"prewarm_ms": pr.get("ms"), "send_ttft_ms": send_ttft, "speedup_x": speedup},
            "stress_v2": {"score": v2_score, "max": len(PROBES_V2), "by_category": v2_cats, "rows": v2_rows},
            "count_plan": {"score": cp_score, "max": len(PROBES_CP), "rows": cp_rows},
            "total_score": v2_score + cp_score,
            "total_max": len(PROBES_V2) + len(PROBES_CP),
            "gpu_passes": tel.get("total_passes"),
            "active_note_slots": tel.get("active_note_slots"),
        }
        out_p = os.path.join(Q4_LEDGER, f"full_28probe_{tag}.json")
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\n=== FINAL 28-PROBE ({tag}): {v2_score + cp_score}/28 (Stress {v2_score}/20 + CountPlan {cp_score}/8) in {out['elapsed_s']}s -> {out_p} ===", flush=True)
        return out
    finally:
        srv.shutdown()
        launcher.stop_inkling()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="q4_c5_s1000")
    ap.add_argument("--loop-path", default=os.path.join(Q4_LEDGER, "q4_c5_s1000.safetensors"))
    args = ap.parse_args()
    run_full_28(args.tag, args.loop_path)


if __name__ == "__main__":
    main()
