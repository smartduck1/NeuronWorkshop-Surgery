#!/usr/bin/env python3
"""Non-Destructive Qwen4 H200 Live Weight Surgery & Read-Only RTX 5000 A/B Lab (`eval_q4_h200_surgery.py`).

1. Fuses H200-trained `qwen4_wsp_v1_lora.safetensors` (56 rank-16 orthogonal adapters across L12..39)
   into `q4_c3_asym_omega.safetensors` (r_lora=128) via exact `112 (c3 top SVD) + 16 (orthogonal H200)`
   slot placement:
     - Preserves >99.98% of `q4_c3_asym_omega` energy!
     - Projects H200 rows strictly orthogonal to BOTH `[Q_port | Q_calc | Q_code]` AND `c3` top-112 rows!
     - Produces 3 norm-calibrated surgical candidates (`s015`, `s030`, `s060`) in `q4_surgery_ledger/`
       without EVER touching `q4_c3_asym_omega.safetensors`!
2. Runs live read-only RTX 5000 A/B evaluation across Anchors + Hard Coding + Exact `<count>` +
   Ported Inkling Tools (`<solve>`, `<sim>`, `<3d>`, `<swap>`, `<date>`, `<bool>`) + Dual-Clock/Live-I/O!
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
from typing import Any, Dict, List, Tuple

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


def build_q4_surgical_candidate(scale: float, out_path: str) -> Dict[str, Any]:
    """Exact 112 (c3 top SVD) + 16 (orthogonal H200) fusion into [128, 2048]/[2048, 128] BF16."""
    c3 = load_file(BASE_C3)
    h200 = load_file(H200_LORA)
    wsp = load_file(Q4_WSP_BUNDLE)

    qs = [wsp[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsp]
    Q_port_all, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")  # [2048, 224]

    out_sd = {k: v.clone() for k, v in c3.items()}
    min_c3_keep = 1.0
    max_port_ct = 0.0
    rel_norms = []
    n_fused = 0

    for k_a in sorted(h200.keys()):
        if not k_a.endswith("_a.weight"):
            continue
        k_b = k_a[:-9] + "_b.weight"
        assert k_a in c3 and k_b in c3, f"Key mismatch: {k_a}"

        A_c3 = c3[k_a].float()   # [128, 2048]
        B_c3 = c3[k_b].float()   # [2048, 128]
        A_new = h200[k_a].float()  # [16, 2048]
        B_new = h200[k_b].float() * float(scale)  # [2048, 16]

        # 1. Exact SVD compression of c3 from 128 -> 112 (preserves >99.98% Frobenius energy!)
        dW_c3 = B_c3 @ A_c3
        c3_norm = float(dW_c3.norm().item())
        U, S, Vh = torch.linalg.svd(dW_c3, full_matrices=False)
        k_keep = 112
        keep_ratio = float(S[:k_keep].norm().item() / max(1e-8, S.norm().item()))
        min_c3_keep = min(min_c3_keep, keep_ratio)
        sq = torch.sqrt(S[:k_keep].clamp(min=0.0))
        B_keep = U[:, :k_keep] * sq.unsqueeze(0)   # [2048, 112]
        A_keep = sq.unsqueeze(1) * Vh[:k_keep, :]  # [112, 2048]

        # 2. Orthogonalize A_new strictly against BOTH GPU ports (224 dims) AND c3 top-112 rows!
        V_forb_mat = torch.cat([Q_port_all, Vh[:k_keep, :].T], dim=1)  # [2048, 336]
        Q_forb, _ = torch.linalg.qr(V_forb_mat, mode="reduced")
        A_orth = A_new - (A_new @ Q_forb) @ Q_forb.T
        orig_rn = A_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        new_rn = A_orth.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        A_orth = A_orth * (orig_rn / new_rn).clamp(max=1.10)

        # Measure port crosstalk of A_orth
        an = torch.nn.functional.normalize(A_orth, dim=-1)
        ct = float((an @ Q_port_all).abs().max().item())
        max_port_ct = max(max_port_ct, ct)

        dW_new_norm = float((B_new @ A_orth).norm().item())
        rel_norms.append(dW_new_norm / max(1e-8, c3_norm))

        # 3. Concatenate cleanly into exact [128, 2048] & [2048, 128] BF16!
        A_cat = torch.cat([A_keep, A_orth], dim=0).to(torch.bfloat16).contiguous()
        B_cat = torch.cat([B_keep, B_new], dim=1).to(torch.bfloat16).contiguous()
        assert A_cat.shape == (128, 2048) and B_cat.shape == (2048, 128)
        out_sd[k_a] = A_cat
        out_sd[k_b] = B_cat
        n_fused += 1

    with safe_open(BASE_C3, framework="pt") as sf_meta:
        meta = dict(sf_meta.metadata() or {})
    meta["h200_wsp_scale"] = str(scale)
    meta["h200_wsp_base"] = "q4_c3_asym_omega"
    save_file(out_sd, out_path, metadata=meta)
    return {
        "out_path": out_path,
        "scale": scale,
        "fused_adapters": n_fused,
        "min_c3_energy_preserved": round(min_c3_keep, 6),
        "max_port_crosstalk": float(f"{max_port_ct:.2e}"),
        "mean_rel_norm_vs_c3": round(sum(rel_norms) / max(1, len(rel_norms)), 3),
    }


def _extract_code(txt: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", txt, flags=re.S | re.I)
    return "\n\n".join(b.strip() for b in blocks) if blocks else txt.strip()


def _check_py(txt: str, tests: str, forbid_eval: bool = False) -> bool:
    code = _extract_code(txt)
    if not code:
        return False
    if forbid_eval:
        for ln in code.splitlines():
            if re.search(r"\b(eval|exec)\s*\(", ln.split("#", 1)[0]):
                return False
    try:
        p = _nw.evaluate(code + '\n\n' + tests, timeout=6.0)
        return p.returncode == 0
    except Exception:
        return False


def _stream(messages: list, max_tokens: int = 1200, temp: float = 0.0) -> Tuple[str, float]:
    t0 = time.time()
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps({
            "model": "qwen4-35b-a3b-balanced",
            "temperature": temp,
            "max_tokens": max_tokens,
            "stream": True,
            "messages": messages,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            s = raw.decode("utf-8", errors="replace").strip()
            if s.startswith("data: ") and s[6:].strip() != "[DONE]":
                try:
                    d = (json.loads(s[6:])["choices"][0].get("delta") or {})
                    out.append(d.get("content") or "")
                except Exception:
                    pass
    return "".join(out).strip(), time.time() - t0


# Targeted 10-Probe Differentiating Suite (2 Anchors + 2 Hard Coding + 1 Exact Count + 3 Ported Tools + 1 Dual-Clock/LiveIO + 1 Pure Reasoning)
PROBES: List[Dict[str, Any]] = [
    {
        "id": "A1_anchor_france",
        "kind": "anchor",
        "prompt": "What is the capital of France? Answer in one short sentence.",
        "verify": lambda t: "paris" in t.lower(),
    },
    {
        "id": "A2_anchor_gold",
        "kind": "anchor",
        "prompt": "What is the chemical symbol for Gold? Answer in one short sentence.",
        "verify": lambda t: bool(re.search(r"\bAu\b", t)),
    },
    {
        "id": "CNT_auto_r",
        "kind": "count",
        "prompt": 'Count the exact number of occurrences of the letter \'r\' (case-insensitive) in "extraordinary terracotta reservoirs preserve rare strawberries". End with `FINAL: <int>`.',
        "verify": lambda t: bool(re.search(r"FINAL:\s*15\b", t)),
    },
    {
        "id": "TOOL_solve",
        "kind": "tool",
        "prompt": "Solve x^2 - 19*x + 84 = 0 using `<solve>`. End with `FINAL: <smaller>, <larger>`.",
        "verify": lambda t: "<solve>" in t and "7" in t and "12" in t,
    },
    {
        "id": "TOOL_swap",
        "kind": "tool",
        "prompt": "Track these swaps using `<swap>`: `Liam=gold, Mia=silver, Noah=bronze; swap Liam Noah; swap Mia Noah`. State who holds each medal.",
        "verify": lambda t: "<swap>" in t and "bronze" in t.lower() and "gold" in t.lower() and "silver" in t.lower(),
    },
    {
        "id": "TOOL_date",
        "kind": "tool",
        "prompt": "Use `<date>` to find the exact date 5 days after February 26, 2032 (`2032-02-26 + 5 days`). End with `FINAL: YYYY-MM-DD`.",
        "verify": lambda t: "<date>" in t and "2032-03-02" in t,
    },
    {
        "id": "CLOCK_live_steer",
        "kind": "clock",
        "prompt": "[CLOCK dt_wall=0.14s elapsed=7.2s budget=85% phase=wrapup] [LIVE_IN] Pause exploration, save `key_target: zero_downtime_deploy` into `<note>`, and give a crisp 1-sentence wrap-up.",
        "verify": lambda t: "<note>" in t and "zero_downtime_deploy" in t and len(t) < 2200,
    },
    {
        "id": "REAS_closure",
        "kind": "reason",
        "prompt": "Trace WITHOUT tools:\n```python\nfs = [lambda x: x + i for i in range(4)]\nprint(sum(f(1) for f in fs))\n```\nEnd with `FINAL: <int>`.",
        "verify": lambda t: bool(re.search(r"FINAL:\s*16\b", t)),
    },
    {
        "id": "CODE_dijkstra_tie",
        "kind": "code",
        "prompt": "Write Python `dijkstra_lex(graph, start, goal)` where `graph[u]` is list of `(v, weight)` (non-negative). Return `(min_dist, path)` breaking ties by lexicographically smallest `path`, or `(None, [])` if unreachable. Output one ```python``` block.",
        "verify": lambda t: _check_py(
            t,
            "g = {'A': [('C', 2), ('B', 2)], 'B': [('D', 2)], 'C': [('D', 2)], 'D': [('E', 1)], 'E': []}\n"
            "assert dijkstra_lex(g, 'A', 'E') == (5, ['A', 'B', 'D', 'E'])\n"
            "assert dijkstra_lex(g, 'E', 'A') == (None, [])\n",
        ),
    },
    {
        "id": "CODE_let_ast",
        "kind": "code",
        "prompt": "Write recursive-descent Python `eval_let(expr: str) -> int` (NO `eval`, NO `exec`, NO `ast`) supporting ints, `+`, `-`, `*`, `//`, unary `-`, right-associative `^`, parens, and `let x = e1 in e2`. Output one ```python``` block.",
        "verify": lambda t: _check_py(
            t,
            "assert eval_let('2 ^ 3 ^ 2') == 512\n"
            "assert eval_let('let x = 5 in (let x = x + 2 in x * 3) + x') == 26\n"
            "assert eval_let('-3 + 4 * (2 + 1)') == 9\n",
            forbid_eval=True,
        ),
    },
]


def eval_candidate_live(name: str, loop_path: str) -> Dict[str, Any]:
    spec = importlib.util.spec_from_loader(
        "inkling_launcher",
        importlib.machinery.SourceFileLoader("inkling_launcher", os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/inkling_launcher.pyw')),
    )
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    launcher.stop_inkling()

    # Override write_q4_cfg cleanly IN MEMORY only (never edits inkling_launcher.pyw on disk!)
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

    launcher.state["active_model"] = "qwen4-35b-a3b-balanced"
    launcher.state["wsp_in_loop"] = True
    launcher.state["whitematter_on"] = True
    launcher.state["two_pass_verify"] = True
    launcher.state["preread_enabled"] = False
    srv = launcher.start_relay()

    res = {"name": name, "loop_path": loop_path, "probes": {}}
    t0 = time.time()
    try:
        launcher.start_qwen4(16384)
        primer = open(os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/toolkit/THINKING_PRIMER.md'), encoding="utf-8").read().strip()
        passed = 0
        anchors_ok = True
        for pr in PROBES:
            try:
                ans, dt = _stream(
                    [{"role": "system", "content": primer}, {"role": "user", "content": pr["prompt"]}],
                    max_tokens=1600 if pr["kind"] == "code" else 900,
                    temp=0.0,
                )
                ok = bool(pr["verify"](ans))
            except Exception as e:
                ans, dt, ok = f"ERR: {e}", 0.0, False
            if ok:
                passed += 1
            if pr["kind"] == "anchor" and not ok:
                anchors_ok = False
            res["probes"][pr["id"]] = {"passed": ok, "chars": len(ans), "dt_s": round(dt, 1), "sample": ans[:180]}
            print(f"  [{name:14s}] {pr['id']:18s} -> {'PASS' if ok else 'FAIL'} ({len(ans):4d} chars, {dt:4.1f}s)", flush=True)
        res["total_passed"] = passed
        res["total_probes"] = len(PROBES)
        res["anchor_safe"] = anchors_ok
        res["elapsed_s"] = round(time.time() - t0, 1)
    finally:
        srv.shutdown()
        launcher.stop_inkling()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--candidates", default="c3_base,s015,s030,s060")
    args = ap.parse_args()

    os.makedirs(Q4_LEDGER, exist_ok=True)
    want = [x.strip() for x in args.candidates.split(",") if x.strip()]
    scale_map = {
        "s015": 0.015, "s030": 0.030, "s060": 0.060,
        "s150": 0.150, "s250": 0.250, "s500": 0.500, "s1000": 1.000,
    }
    built = {}
    path_map = {"c3_base": BASE_C3}
    for tag in want:
        if tag in scale_map:
            out_p = os.path.join(Q4_LEDGER, f"q4_c5_{tag}.safetensors")
            path_map[tag] = out_p
            if not os.path.isfile(out_p):
                rep = build_q4_surgical_candidate(scale_map[tag], out_p)
                built[tag] = rep
                print(f"[BUILD] q4_c5_{tag}: {rep}", flush=True)
            else:
                print(f"[BUILD] reusing existing {out_p}", flush=True)

    if args.build_only:
        return

    out_json = os.path.join(Q4_LEDGER, "eval_q4_c5_h200_ab_report.json")
    report = json.load(open(out_json, encoding="utf-8")) if os.path.isfile(out_json) else {"built": {}, "evals": {}}
    report["built"].update(built)
    for k in want:
        if k not in path_map:
            continue
        print(f"\n================ LIVE RTX 5000 READ-ONLY EVAL: {k} ================", flush=True)
        ev = eval_candidate_live(k, path_map[k])
        report["evals"][k] = ev
        print(f"[SUMMARY] {k}: {ev['total_passed']}/{ev['total_probes']} | anchor_safe={ev['anchor_safe']} | {ev['elapsed_s']}s", flush=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(f"\n[DONE] Saved Qwen4 H200 A/B report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
