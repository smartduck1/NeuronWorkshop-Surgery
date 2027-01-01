#!/usr/bin/env python3
"""Asymmetric Core/Coda Qwen4 H200 Live Weight Surgery & Beat-C3 10-Probe Differentiator!

Why:
  - Uniform `s1000` (36.4x c3 norm in BOTH core L12..27 & coda L28..39) flipped `C1_dijkstra_tie`
    FAIL->PASS (61s vs 333s) and unlocked unprompted `<count>` (14s), BUT over-dosing core L12..27
    truncated multi-step reasoning (`R2`, `R3`, `C4`, `B1`, `B2` regressed).
  - Solution: Keep `core_lora` (`L12..27`) bit-exact (`0.00`) or ultra-gentle (`0.04`/`0.06`),
    and inject orthogonal H200 adapters into `coda_lora` (`L28..39`) at `0.25 / 0.50 / 1.00`!

10-Probe Beat-C3 Differentiator (`q4_c3_asym_omega` baseline = 6/10: 6/6 guards + 0/4 flips):
  - 6 Guards (must stay 6/6 PASS): A1_anchors, R2_monty_4door, R3_logic_grid, C4_fifo_guard, B1_wc_cashflow, B2_covenant
  - 4 Target Flips (c3 FAILED all 4): R4_closure_trap, C1_dijkstra_tie, C3_expr_parser, CNT2_words_and_e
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
H200_LORA = os.path.join(WSP_DIR, "q4_cloud_out", "qwen4_wsp_v1_lora.safetensors")
Q4_WSP_BUNDLE = os.path.join(WSP_DIR, "qwen4_strata_wsp_bundle.safetensors")
if WSP_DIR not in sys.path:
    sys.path.insert(0, WSP_DIR)

from wsp_stress_bench_v2 import PROBES_V2, _stream_chat
from wsp_count_plan_bench import PROBES as PROBES_CP

GUARD_IDS = {"A1_anchors", "R2_monty_4door", "R3_logic_grid", "C4_fifo_guard", "B1_wc_cashflow", "B2_covenant"}
FLIP_IDS = {"R4_closure_trap", "C1_dijkstra_tie", "C3_expr_parser", "CNT2_words_and_e"}


def build_asym_candidate(core_scale: float, coda_scale: float, out_path: str) -> Dict[str, Any]:
    """Fuse H200 LoRA into `q4_c3_asym_omega` with independent core (L12..27) and coda (L28..39) scales.
    When scale == 0.0 for a region, leaves `q4_c3_asym_omega` 100.000% BIT-EXACT in that region!
    """
    c3 = load_file(BASE_C3)
    h200 = load_file(H200_LORA)
    wsp = load_file(Q4_WSP_BUNDLE)

    qs = [wsp[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsp]
    Q_port_all, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")

    out_sd = {k: v.clone() for k, v in c3.items()}
    min_c3_keep = 1.0
    max_port_ct = 0.0
    n_core, n_coda = 0, 0

    for k_a in sorted(h200.keys()):
        if not k_a.endswith("_a.weight"):
            continue
        is_core = k_a.startswith("core_lora.")
        scale = float(core_scale if is_core else coda_scale)
        if scale <= 0.0:
            continue  # Leave c3 100.000% bit-exact untouched!

        k_b = k_a[:-9] + "_b.weight"
        A_c3 = c3[k_a].float()
        B_c3 = c3[k_b].float()
        A_new = h200[k_a].float()
        B_new = h200[k_b].float() * scale

        dW_c3 = B_c3 @ A_c3
        U, S, Vh = torch.linalg.svd(dW_c3, full_matrices=False)
        k_keep = 112
        min_c3_keep = min(min_c3_keep, float(S[:k_keep].norm().item() / max(1e-8, S.norm().item())))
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
        max_port_ct = max(max_port_ct, float((an @ Q_port_all).abs().max().item()))

        out_sd[k_a] = torch.cat([A_keep, A_orth], dim=0).to(torch.bfloat16).contiguous()
        out_sd[k_b] = torch.cat([B_keep, B_new], dim=1).to(torch.bfloat16).contiguous()
        if is_core:
            n_core += 1
        else:
            n_coda += 1

    with safe_open(BASE_C3, framework="pt") as sf_meta:
        meta = dict(sf_meta.metadata() or {})
    meta["h200_wsp_core_scale"] = str(core_scale)
    meta["h200_wsp_coda_scale"] = str(coda_scale)
    meta["h200_wsp_base"] = "q4_c3_asym_omega"
    save_file(out_sd, out_path, metadata=meta)
    return {
        "out_path": out_path,
        "core_scale": core_scale,
        "coda_scale": coda_scale,
        "fused_core": n_core,
        "fused_coda": n_coda,
        "min_c3_energy_preserved": round(min_c3_keep, 6),
        "max_port_crosstalk": float(f"{max_port_ct:.2e}"),
    }


def _get_screen_probes() -> List[Dict[str, Any]]:
    by_id = {p["id"]: dict(p) for p in PROBES_V2}
    for p in PROBES_CP:
        q = dict(p)
        q["effort"] = "high"
        by_id[q["id"]] = q
    order = [
        "A1_anchors", "R2_monty_4door", "R3_logic_grid", "C4_fifo_guard", "B1_wc_cashflow", "B2_covenant",
        "R4_closure_trap", "C1_dijkstra_tie", "C3_expr_parser", "CNT2_words_and_e",
    ]
    return [by_id[k] for k in order]


def eval_screen(tag: str, loop_path: str) -> Dict[str, Any]:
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

    srv = launcher.start_relay()
    t_start = time.time()
    probes = _get_screen_probes()
    rows = []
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

        for prb in probes:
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
            role = "GUARD" if prb["id"] in GUARD_IDS else "FLIP "
            used_cnt = "<count>" in txt.lower()
            used_py = "<py>" in txt.lower()
            extra = ""
            if prb["id"] == "CNT2_words_and_e" and used_cnt:
                extra = " [<count>!]"
            elif prb["id"] == "R4_closure_trap" and used_py:
                extra = " [used <py>]"
            rows.append({
                "id": prb["id"], "role": role.strip(), "ok": ok,
                "dt_s": dt, "tps": tps, "chunks": nch,
                "used_count": used_cnt, "used_py": used_py,
                "tail": txt[-140:].replace("\n", " "),
            })
            print(f"  [{tag:14s}] {role} {prb['id']:17s} -> {'PASS' if ok else 'FAIL'} ({dt:5.1f}s, {nch:4d} ch){extra}", flush=True)
    finally:
        srv.shutdown()
        launcher.stop_inkling()

    guards_ok = sum(1 for r in rows if r["role"] == "GUARD" and r["ok"])
    flips_ok = sum(1 for r in rows if r["role"] == "FLIP" and r["ok"])
    return {
        "tag": tag,
        "loop_path": loop_path,
        "guards_passed": guards_ok,
        "guards_total": len(GUARD_IDS),
        "flips_passed": flips_ok,
        "flips_total": len(FLIP_IDS),
        "total_passed": guards_ok + flips_ok,
        "total_probes": len(probes),
        "elapsed_s": round(time.time() - t_start, 1),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="asym_c00_d50,asym_c00_d100,asym_c04_d25,s060")
    args = ap.parse_args()

    specs = {
        "asym_c00_d25":  (0.00, 0.25),
        "asym_c00_d50":  (0.00, 0.50),
        "asym_c00_d100": (0.00, 1.00),
        "asym_c04_d25":  (0.04, 0.25),
        "asym_c04_d50":  (0.04, 0.50),
        "s060":          (0.06, 0.06),
    }
    want = [x.strip() for x in args.candidates.split(",") if x.strip()]
    out_json = os.path.join(Q4_LEDGER, "eval_q4_c5_beat_c3_screen.json")
    report = json.load(open(out_json, encoding="utf-8")) if os.path.isfile(out_json) else {"built": {}, "evals": {}}

    path_map = {}
    for tag in want:
        out_p = os.path.join(Q4_LEDGER, f"q4_c5_{tag}.safetensors")
        path_map[tag] = out_p
        if not os.path.isfile(out_p):
            cs, ds = specs[tag]
            rep = build_asym_candidate(cs, ds, out_p)
            report["built"][tag] = rep
            print(f"[BUILD] q4_c5_{tag}: {rep}", flush=True)
        else:
            print(f"[BUILD] reusing {out_p}", flush=True)

    for tag in want:
        print(f"\n================ BEAT-C3 10-PROBE SCREEN: {tag} (c3 baseline = 6/6 guards + 0/4 flips) ================", flush=True)
        ev = eval_screen(tag, path_map[tag])
        report["evals"][tag] = ev
        print(f"[SUMMARY] {tag}: {ev['total_passed']}/10 (GUARDS {ev['guards_passed']}/6 + FLIPS {ev['flips_passed']}/4) | {ev['elapsed_s']}s", flush=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"\n[DONE] Saved Beat-C3 screen -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
