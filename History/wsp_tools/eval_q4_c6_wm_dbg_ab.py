#!/usr/bin/env python3
"""Non-Destructive Qwen4 Learned WhiteMatter + L39 Alpha Keys + Debug Coda LoRA Surgery & Read-Only RTX 5000 A/B!

Builds (in `q4_surgery_ledger/` ONLY — NEVER touches active defaults on disk!):
  1. `qwen4_wsp_bundle_v2_learned_wm_ak.safetensors`:
       - Exact copy of `qwen4_strata_wsp_bundle.safetensors`
       - + Real contrastive `L39` `wsp.alpha_keys` [5, 2048]
       - + Real-gradient `L39->L12` Learned Semantic WhiteMatter `wsp.wm.{Q,K,V,O}` (preserving true trained `wm.O * gate` magnitude, strictly orthogonal to `[Q_port | Q_calc | Q_code]`!)
  2. `q4_c6_dbg_coda25.safetensors` & `q4_c6_dbg_coda50.safetensors`:
       - `core_lora.pass_1.12..27`: 100.000% BIT-EXACT `q4_c5_asym_c00_d50` (= bit-exact `q4_c3_asym_omega`)!
       - `coda_lora.universal.28..39`: exact `112 (c5 top SVD) + 16 (orthogonal Debug Coda LoRA)` fusion!

Evaluates read-only on RTX 5000:
  - 4 Regression Guards (`A1_anchors`, `A2_exact_arith`, `R2_monty_4door`, `B1_wc_cashflow`)
  - 6 Real-World Executable Debugging Probes (`DBG1..DBG6`, baseline `q4_c5_asym_c00_d50` = 3/6!)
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
CLOUD_OUT = os.path.join(WSP_DIR, "q4_cloud_out_wm_dbg")

BASE_C5 = os.path.join(Q4_LEDGER, "q4_c5_asym_c00_d50.safetensors")
BASE_WSP = os.path.join(WSP_DIR, "qwen4_strata_wsp_bundle.safetensors")
DBG_LORA = os.path.join(CLOUD_OUT, "qwen4_debug_coda_v1_lora.safetensors")
WM_FILE = os.path.join(CLOUD_OUT, "qwen4_whitematter_v1.safetensors")
AK_FILE = os.path.join(CLOUD_OUT, "qwen4_l39_alpha_keys.safetensors")

OUT_WSP_V2 = os.path.join(Q4_LEDGER, "qwen4_wsp_bundle_v2_learned_wm_ak.safetensors")

if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_stress_bench_v2 import PROBES_V2, _stream_chat
from eval_q4_debug_bench import DEBUG_PROBES, _check_debug_py


def build_wsp_bundle_v2() -> Dict[str, Any]:
    """Attach real L39 Alpha Keys + Learned Semantic WhiteMatter (`wsp.wm.{Q,K,V,O}` at true trained norm * gate)
    strictly orthogonal to `[Q_port | Q_calc | Q_code]`."""
    wsp = load_file(BASE_WSP)
    wm = load_file(WM_FILE)
    ak = load_file(AK_FILE)

    qs = [wsp[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsp]
    Q_port_all, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")  # [2048, 224]

    out = {k: v.clone() for k, v in wsp.items()}

    # 1. L39 Contrastive Alpha Keys [5, 2048]
    ak_t = ak["wsp.alpha_keys"].float()
    ak_t = ak_t - (ak_t @ Q_port_all) @ Q_port_all.T
    ak_t = torch.nn.functional.normalize(ak_t, dim=-1)
    out["wsp.alpha_keys"] = ak_t.to(torch.float32).contiguous()

    # 2. Learned Semantic WhiteMatter L39->L12 (preserving true trained `wm.O * gate` magnitude — same lesson as Inkling 6/8!)
    gate = float(wm["wsp.wm.gate"].float().item()) if "wsp.wm.gate" in wm else 0.17
    max_wm_ct = 0.0
    for name in ("wsp.wm.Q", "wsp.wm.K", "wsp.wm.V", "wsp.wm.O"):
        M = wm[name].float()  # [2048, 64]
        M = M - Q_port_all @ (Q_port_all.T @ M)
        if name == "wsp.wm.O":
            M = M * gate  # Preserve exact trained delta scale!
        else:
            M = torch.nn.functional.normalize(M, dim=0)
        mn = torch.nn.functional.normalize(M, dim=0)
        max_wm_ct = max(max_wm_ct, float((Q_port_all.T @ mn).abs().max().item()))
        out[name] = M.to(torch.float32).contiguous()

    with safe_open(BASE_WSP, framework="pt") as sf_meta:
        meta = dict(sf_meta.metadata() or {})
    meta["learned_whitematter_l39_l12"] = "true"
    meta["learned_alpha_keys_l39"] = "true"
    meta["wm_gate_baked"] = f"{gate:.4f}"
    save_file(out, OUT_WSP_V2, metadata=meta)
    return {
        "out_path": OUT_WSP_V2,
        "wm_gate": round(gate, 4),
        "wm_O_baked_norm": round(float(out["wsp.wm.O"].norm().item()), 4),
        "max_wm_port_crosstalk": float(f"{max_wm_ct:.2e}"),
        "alpha_keys_shape": list(out["wsp.alpha_keys"].shape),
    }


def build_c6_dbg_coda(scale: float, out_path: str) -> Dict[str, Any]:
    """Leave core_lora.pass_1.12..27 100% bit-exact untouched; orthogonally stack Debug Coda LoRA onto c5 coda!"""
    c5 = load_file(BASE_C5)
    dbg = load_file(DBG_LORA)
    wsp = load_file(BASE_WSP)

    qs = [wsp[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsp]
    Q_port_all, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")

    out_sd = {k: v.clone() for k, v in c5.items()}
    min_keep = 1.0
    max_ct = 0.0
    n_coda = 0

    for k_a in sorted(dbg.keys()):
        if not k_a.endswith("_a.weight") or not k_a.startswith("coda_lora."):
            continue
        k_b = k_a[:-9] + "_b.weight"
        A_c5 = c5[k_a].float()
        B_c5 = c5[k_b].float()
        A_new = dbg[k_a].float()
        B_new = dbg[k_b].float() * float(scale)

        dW_c5 = B_c5 @ A_c5
        U, S, Vh = torch.linalg.svd(dW_c5, full_matrices=False)
        k_keep = 112
        min_keep = min(min_keep, float(S[:k_keep].norm().item() / max(1e-8, S.norm().item())))
        sq = torch.sqrt(S[:k_keep].clamp(min=0.0))
        B_keep = U[:, :k_keep] * sq.unsqueeze(0)
        A_keep = sq.unsqueeze(1) * Vh[:k_keep, :]

        V_forb = torch.cat([Q_port_all, Vh[:k_keep, :].T], dim=1)
        Q_forb, _ = torch.linalg.qr(V_forb, mode="reduced")
        A_orth = A_new - (A_new @ Q_forb) @ Q_forb.T
        orig_rn = A_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        new_rn = A_orth.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        A_orth = A_orth * (orig_rn / new_rn).clamp(max=1.10)

        an = torch.nn.functional.normalize(A_orth, dim=-1)
        max_ct = max(max_ct, float((an @ Q_port_all).abs().max().item()))

        out_sd[k_a] = torch.cat([A_keep, A_orth], dim=0).to(torch.bfloat16).contiguous()
        out_sd[k_b] = torch.cat([B_keep, B_new], dim=1).to(torch.bfloat16).contiguous()
        n_coda += 1

    with safe_open(BASE_C5, framework="pt") as sf_meta:
        meta = dict(sf_meta.metadata() or {})
    meta["h200_debug_coda_scale"] = str(scale)
    meta["h200_debug_base"] = "q4_c5_asym_c00_d50"
    save_file(out_sd, out_path, metadata=meta)
    return {
        "out_path": out_path,
        "debug_coda_scale": scale,
        "fused_coda": n_coda,
        "min_c5_energy_preserved": round(min_keep, 6),
        "max_port_crosstalk": float(f"{max_ct:.2e}"),
    }


def eval_candidate(tag: str, loop_path: str, wsp_path: str) -> Dict[str, Any]:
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
        cfg["qwen4_loop"] = loop_path
        json.dump(cfg, open(launcher.Q4_CFG, "w", encoding="utf-8"), indent=1)
    launcher.write_q4_cfg = _patched_write

    v2_by_id = {p["id"]: p for p in PROBES_V2}
    guards = [v2_by_id["A1_anchors"], v2_by_id["A2_exact_arith"], v2_by_id["R2_monty_4door"], v2_by_id["B1_wc_cashflow"]]

    srv = launcher.start_relay()
    t_all = time.time()
    g_rows, d_rows = [], []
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

        for prb in guards:
            t0 = time.time()
            try:
                txt, _, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], prb["max_tok"], prb["effort"])
                ok = bool(prb["verify"](txt))
            except Exception as e:
                txt, tps, nch, ok = f"ERR: {e}", 0.0, 0, False
            dt = round(time.time() - t0, 1)
            g_rows.append({"id": prb["id"], "ok": ok, "dt_s": dt, "tps": tps, "chunks": nch})
            print(f"  [{tag:16s}] GUARD {prb['id']:18s} -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {nch:4d} ch)", flush=True)

        for prb in DEBUG_PROBES:
            t0 = time.time()
            try:
                txt, _, tps, nch = _stream_chat("qwen4-35b-a3b-balanced", [{"role": "user", "content": prb["prompt"]}], 1600, "high")
                ok, msg = _check_debug_py(txt, prb["tests"], bool(prb.get("forbid_eval", False)))
            except Exception as e:
                txt, tps, nch, ok, msg = f"ERR: {e}", 0.0, 0, False, str(e)
            dt = round(time.time() - t0, 1)
            used_py = "<py>" in txt.lower()
            d_rows.append({"id": prb["id"], "ok": ok, "msg": msg, "dt_s": dt, "tps": tps, "chunks": nch, "used_py": used_py, "tail": txt[-140:].replace("\n", " ")})
            print(f"  [{tag:16s}] DEBUG {prb['id']:24s} -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {nch:4d} ch, py={used_py}) | {msg}", flush=True)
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
        "guards_total": len(g_rows),
        "debug_passed": d_ok,
        "debug_total": len(d_rows),
        "total_passed": g_ok + d_ok,
        "total_probes": len(g_rows) + len(d_rows),
        "elapsed_s": round(time.time() - t_all, 1),
        "guards": g_rows,
        "debug": d_rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="c5_wm_ak,c6_dbg25_wm_ak,c6_dbg50_wm_ak")
    args = ap.parse_args()

    out_json = os.path.join(Q4_LEDGER, "eval_q4_c6_wm_dbg_ab.json")
    report = json.load(open(out_json, encoding="utf-8")) if os.path.isfile(out_json) else {"built": {}, "evals": {}}

    rep_wsp = build_wsp_bundle_v2()
    report["built"]["wsp_v2_wm_ak"] = rep_wsp
    print(f"[BUILD] wsp_v2_wm_ak: {rep_wsp}", flush=True)

    c6_25 = os.path.join(Q4_LEDGER, "q4_c6_dbg_coda25.safetensors")
    c6_50 = os.path.join(Q4_LEDGER, "q4_c6_dbg_coda50.safetensors")
    report["built"]["c6_dbg25"] = build_c6_dbg_coda(0.25, c6_25)
    print(f"[BUILD] c6_dbg25: {report['built']['c6_dbg25']}", flush=True)
    report["built"]["c6_dbg50"] = build_c6_dbg_coda(0.50, c6_50)
    print(f"[BUILD] c6_dbg50: {report['built']['c6_dbg50']}", flush=True)

    cand_map = {
        "c5_wm_ak":       (BASE_C5, OUT_WSP_V2),
        "c6_dbg25_wm_ak": (c6_25,   OUT_WSP_V2),
        "c6_dbg50_wm_ak": (c6_50,   OUT_WSP_V2),
    }
    want = [x.strip() for x in args.candidates.split(",") if x.strip()]
    for tag in want:
        lp, wp = cand_map[tag]
        print(f"\n================ LIVE RTX 5000 A/B: {tag} (baseline c5 = 4/4 guards + 3/6 debug = 7/10) ================", flush=True)
        ev = eval_candidate(tag, lp, wp)
        report["evals"][tag] = ev
        print(f"[SUMMARY] {tag}: {ev['total_passed']}/10 (GUARDS {ev['guards_passed']}/4 + DEBUG {ev['debug_passed']}/6) | {ev['elapsed_s']}s", flush=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"\n[DONE] Saved Qwen4 WM+AK+Debug A/B -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
