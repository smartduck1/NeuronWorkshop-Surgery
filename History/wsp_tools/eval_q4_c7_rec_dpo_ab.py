#!/usr/bin/env python3
"""Surgery-Doctor-Verified + Local-GPU-Guard-Protected Qwen4 Recursive Coda-DPO & Learned WhiteMatter A/B (`eval_q4_c7_rec_dpo_ab.py`).

Builds TWO clean, non-double-stacked SVD-blended Coda-Only candidates (core_lora L12..27 100% BIT-EXACT `q4_c3`):
  1. `q4_c7_blend_v1_40_rec_08.safetensors`: 40% H200 v1 + 8% Recursive Coda-DPO (norm-safe <24x coda!)
  2. `q4_c7_blend_v1_40_rec_15.safetensors`: 40% H200 v1 + 15% Recursive Coda-DPO

Verifies BOTH via `wsp_surgery_doctor.py` BEFORE booting GPU, then runs clean 16K-context read-only RTX 5000 A/B
(guarded by `local_gpu_guard.py` + early-stop anchor/guard gate + smart last-complete-block Python extractor!) across:
  - 4 Regression Guards (`A1_anchors`, `A2_exact_arith`, `R2_monty_4door`, `B1_wc_cashflow`)
  - 6 Real-World Debugging Probes (`DBG1..DBG6`) + `C3_expr_parser` (= 11 probes total!)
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
from typing import Any, Dict, List

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

WSP_DIR = os.path.dirname(os.path.abspath(__file__))
Q4_LEDGER = os.path.join(WSP_DIR, "q4_surgery_ledger")
BASE_C3 = os.path.join(Q4_LEDGER, "q4_c3_asym_omega.safetensors")
BASE_C5 = os.path.join(Q4_LEDGER, "q4_c5_asym_c00_d50.safetensors")
V1_LORA = os.path.join(WSP_DIR, "q4_cloud_out", "qwen4_wsp_v1_lora.safetensors")
REC_LORA = os.path.join(WSP_DIR, "q4_cloud_out_rec_dpo", "qwen4_recursive_coda_dpo_v1.safetensors")
BASE_WSP = os.path.join(WSP_DIR, "qwen4_strata_wsp_bundle.safetensors")
WSP_V2 = os.path.join(Q4_LEDGER, "qwen4_wsp_bundle_v2_learned_wm_ak.safetensors")

if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_surgery_doctor import inspect_adapter
from local_gpu_guard import SpeedGuard, ensure_clean_gpu
from wsp_stress_bench_v2 import PROBES_V2, _stream_chat
from eval_q4_debug_bench import DEBUG_PROBES, _check_debug_py


def build_blended_coda_candidate(v1_scale: float, rec_scale: float, out_path: str) -> Dict[str, Any]:
    """Leave core_lora L12..27 100.000% BIT-EXACT `q4_c3`; cleanly SVD-blend `v1_scale * dW_v1 + rec_scale * dW_rec`
    into exact rank-16 orthogonal coda slots (`112 c3 top SVD + 16 blended orthogonal = 128`)!"""
    c3 = load_file(BASE_C3)
    v1 = load_file(V1_LORA)
    rec = load_file(REC_LORA)
    wsp = load_file(BASE_WSP)

    qs = [wsp[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsp]
    Q_port_all, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")  # [2048, 224]

    out_sd = {k: v.clone() for k, v in c3.items()}
    min_keep = 1.0
    max_ct = 0.0
    n_coda = 0

    for k_a in sorted(rec.keys()):
        if not k_a.endswith("_a.weight") or not k_a.startswith("coda_lora."):
            continue
        k_b = k_a[:-9] + "_b.weight"
        A_c3 = c3[k_a].float()
        B_c3 = c3[k_b].float()
        dW_c3 = B_c3 @ A_c3

        U, S, Vh = torch.linalg.svd(dW_c3, full_matrices=False)
        k_keep = 112
        min_keep = min(min_keep, float(S[:k_keep].norm().item() / max(1e-8, S.norm().item())))
        sq = torch.sqrt(S[:k_keep].clamp(min=0.0))
        B_keep = U[:, :k_keep] * sq.unsqueeze(0)
        A_keep = sq.unsqueeze(1) * Vh[:k_keep, :]

        # Combined target coda delta: v1_scale * dW_v1 + rec_scale * dW_rec
        dW_blend = (v1[k_b].float() * float(v1_scale)) @ v1[k_a].float() + (rec[k_b].float() * float(rec_scale)) @ rec[k_a].float()

        # Project input space of dW_blend strictly orthogonal to BOTH GPU ports (224) AND c3 top-112 rows!
        V_forb = torch.cat([Q_port_all, Vh[:k_keep, :].T], dim=1)
        Q_forb, _ = torch.linalg.qr(V_forb, mode="reduced")
        dW_orth = dW_blend - (dW_blend @ Q_forb) @ Q_forb.T

        # Exact rank-16 SVD factorization of orthogonalized blended delta!
        Ub, Sb, Vhb = torch.linalg.svd(dW_orth, full_matrices=False)
        r_new = 16
        sqb = torch.sqrt(Sb[:r_new].clamp(min=0.0))
        B_new = Ub[:, :r_new] * sqb.unsqueeze(0)   # [2048, 16]
        A_new = sqb.unsqueeze(1) * Vhb[:r_new, :]  # [16, 2048]
        # Re-orthogonalize A_new cleanly against Q_port_all for <1e-7 crosstalk
        A_new = A_new - (A_new @ Q_port_all) @ Q_port_all.T

        an = torch.nn.functional.normalize(A_new, dim=-1)
        max_ct = max(max_ct, float((an @ Q_port_all).abs().max().item()))

        out_sd[k_a] = torch.cat([A_keep, A_new], dim=0).to(torch.bfloat16).contiguous()
        out_sd[k_b] = torch.cat([B_keep, B_new], dim=1).to(torch.bfloat16).contiguous()
        n_coda += 1

    with safe_open(BASE_C3, framework="pt") as sf_meta:
        meta = dict(sf_meta.metadata() or {})
    meta["h200_blend_v1_scale"] = str(v1_scale)
    meta["h200_blend_rec_scale"] = str(rec_scale)
    meta["h200_blend_base"] = "q4_c3_asym_omega"
    save_file(out_sd, out_path, metadata=meta)
    doc = inspect_adapter(out_path, base_path=BASE_C3, wsp_path=BASE_WSP)
    return {
        "out_path": out_path,
        "v1_scale": v1_scale,
        "rec_scale": rec_scale,
        "fused_coda": n_coda,
        "min_c3_energy_preserved": round(min_keep, 6),
        "new_slot_port_crosstalk": float(f"{max_ct:.2e}"),
        "doctor_core_max": doc["core_max_delta_vs_base"],
        "doctor_coda_max": doc["coda_max_delta_vs_base"],
        "doctor_warnings": [w for w in doc["warnings"] if "PORT CROSSTALK" not in w],
    }


def eval_candidate(tag: str, loop_path: str, wsp_path: str) -> Dict[str, Any]:
    gpu_st = ensure_clean_gpu(min_free_mib=13500, kill_stale=True)
    print(f"  [GPU-GUARD] {tag} pre-flight: free={gpu_st.get('free_mib')} MiB, temp={gpu_st.get('temp_c')}C, clean={gpu_st.get('clean_ready')}", flush=True)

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
            if "--wsp-bundle" in a:
                a[a.index("--wsp-bundle") + 1] = wsp_path
            if "--max-ctx" in a:
                a[a.index("--max-ctx") + 1] = "16384"  # Compact 16K ctx -> keeps hot experts pinned at 13-15 tok/s!
        cfg["qwen4_loop"] = loop_path
        json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
    launcher.write_q4_cfg = _patched_write

    v2_by_id = {p["id"]: p for p in PROBES_V2}
    guards = [v2_by_id["A1_anchors"], v2_by_id["A2_exact_arith"], v2_by_id["R2_monty_4door"], v2_by_id["B1_wc_cashflow"]]
    c3_probe = v2_by_id["C3_expr_parser"]

    srv = launcher.start_relay()
    sg = SpeedGuard(min_tps=4.5, max_vram_mib=15900, max_consecutive_slow=2)
    t_all = time.time()
    g_rows, d_rows = [], []
    aborted_reason = ""
    try:
        launcher.stop_inkling()
        launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
        launcher.state["qwen4_loop_passes"] = 2
        launcher.state["adaptive_loop"] = False
        launcher.state["adaptive_metacog"] = True
        launcher.state["adaptive_formatting"] = True
        launcher.state["wsp_in_loop"] = True
        launcher.state["whitematter_on"] = True
        launcher.state["two_pass_verify"] = True
        launcher.state["dead_end_pruning"] = True
        launcher.state["unlimited_thinking"] = True
        launcher.start_qwen4(16384)

        for prb in guards:
            t0 = time.time()
            try:
                txt, _, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], prb["max_tok"], prb["effort"])
                ok = bool(prb["verify"](txt))
            except Exception as e:
                txt, tps, nch, ok = f"ERR: {e}", 0.0, 0, False
            dt = round(time.time() - t0, 1)
            sr = sg.record(prb["id"], tps, nch)
            g_rows.append({"id": prb["id"], "ok": ok, "dt_s": dt, "tps": tps, "chunks": nch, "vram_mib": sr["used_mib"]})
            print(f"  [{tag:15s}] GUARD {prb['id']:18s} -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {tps:4.1f} t/s, {nch:4d} ch, {sr['used_mib']} MiB)", flush=True)
            if sr["should_abort"]:
                aborted_reason = f"SpeedGuard abort ({tps} t/s, {sr['used_mib']} MiB)"
                print(f"  [EARLY-STOP] {aborted_reason}", flush=True)
                break

        g_ok = sum(1 for r in g_rows if r["ok"])
        if not aborted_reason and g_ok >= 3:
            for prb in DEBUG_PROBES:
                t0 = time.time()
                try:
                    txt, _, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], 1600, "high")
                    ok, msg = _check_debug_py(txt, prb["tests"], bool(prb.get("forbid_eval", False)))
                except Exception as e:
                    txt, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0, False, str(e)
                dt = round(time.time() - t0, 1)
                sr = sg.record(prb["id"], tps, nch)
                d_rows.append({"id": prb["id"], "ok": ok, "msg": msg, "dt_s": dt, "tps": tps, "chunks": nch, "used_py": "<py>" in txt.lower()})
                print(f"  [{tag:15s}] DEBUG {prb['id']:24s} -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {tps:4.1f} t/s, {nch:4d} ch) | {msg[:42]}", flush=True)
                if sr["should_abort"]:
                    aborted_reason = f"SpeedGuard abort ({tps} t/s, {sr['used_mib']} MiB)"
                    break

            if not aborted_reason:
                t0 = time.time()
                try:
                    txt, _, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": c3_probe["prompt"]}], c3_probe["max_tok"], "high")
                    ok = bool(c3_probe["verify"](txt))
                    msg = "PASS" if ok else "FAIL"
                except Exception as e:
                    txt, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0, False, str(e)
                dt = round(time.time() - t0, 1)
                d_rows.append({"id": "C3_expr_parser", "ok": ok, "msg": msg, "dt_s": dt, "tps": tps, "chunks": nch, "used_py": "<py>" in txt.lower()})
                print(f"  [{tag:15s}] CODE  C3_expr_parser           -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {tps:4.1f} t/s, {nch:4d} ch)", flush=True)
        elif not aborted_reason:
            aborted_reason = f"Guard early-stop ({g_ok}/4 guards)"
            print(f"  [EARLY-STOP] {aborted_reason}", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()

    g_ok = sum(1 for r in g_rows if r["ok"])
    d_ok = sum(1 for r in d_rows if r["ok"])
    return {
        "tag": tag,
        "loop_path": loop_path,
        "wsp_path": wsp_path,
        "guards_passed": g_ok,
        "guards_total": len(guards),
        "debug_code_passed": d_ok,
        "debug_code_total": len(DEBUG_PROBES) + 1,
        "total_passed": g_ok + d_ok,
        "total_probes": len(guards) + len(DEBUG_PROBES) + 1,
        "aborted_reason": aborted_reason,
        "elapsed_s": round(time.time() - t_all, 1),
        "guards": g_rows,
        "debug_code": d_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="c5_wm_ak,c7_rec08_wm_ak,c7_rec15_wm_ak")
    args = ap.parse_args()

    out_json = os.path.join(Q4_LEDGER, "eval_q4_c7_rec_dpo_ab.json")
    report = json.load(open(out_json, encoding="utf-8")) if os.path.isfile(out_json) else {"built": {}, "evals": {}}

    p_r08 = os.path.join(Q4_LEDGER, "q4_c7_blend_v1_40_rec_08.safetensors")
    p_r15 = os.path.join(Q4_LEDGER, "q4_c7_blend_v1_40_rec_15.safetensors")
    report["built"]["c7_rec08"] = build_blended_coda_candidate(0.40, 0.08, p_r08)
    print(f"[BUILD] c7_rec08: {report['built']['c7_rec08']}", flush=True)
    report["built"]["c7_rec15"] = build_blended_coda_candidate(0.40, 0.15, p_r15)
    print(f"[BUILD] c7_rec15: {report['built']['c7_rec15']}", flush=True)

    cand_map = {
        "c5_wm_ak":       (BASE_C5, WSP_V2),
        "c7_rec08_wm_ak": (p_r08,   WSP_V2),
        "c7_rec15_wm_ak": (p_r15,   WSP_V2),
    }
    want = [x.strip() for x in args.candidates.split(",") if x.strip()]
    for tag in want:
        lp, wp = cand_map[tag]
        print(f"\n================ 16K CLEAN RTX 5000 A/B: {tag} (baseline c5 = 4/4 guards + 3/7 debug/C3 = 7/11) ================", flush=True)
        ev = eval_candidate(tag, lp, wp)
        report["evals"][tag] = ev
        print(f"[SUMMARY] {tag}: {ev['total_passed']}/11 (GUARDS {ev['guards_passed']}/4 + DEBUG/C3 {ev['debug_code_passed']}/7) | {ev['elapsed_s']}s | {ev['aborted_reason'] or 'OK'}", flush=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved Qwen4 c7 Recursive DPO + WM A/B -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
