"""Spectral capacity estimates and low-rank export.

Use matrix_spectral_stats(W) to measure concentration of singular energy.
Spectral headroom is a proxy. Check activations and held-out behavior before editing.
Use spectral_capacity_audit(model) for a layer report or export_diff_to_lora(base, changed, file).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

LAYER_RE = re.compile(r"layers\.(\d+)\.")


@torch.no_grad()
def matrix_spectral_stats(W: torch.Tensor) -> Dict[str, float]:
    """Compute exact singular-value effective rank, 99% energy rank, and free nullspace ratio."""
    Wf = W.detach().float()
    if Wf.ndim < 2 or not Wf.numel() or not torch.isfinite(Wf).all():
        raise ValueError("Expected non-empty finite matrix")
    if Wf.ndim != 2:
        Wf = Wf.reshape(Wf.shape[0], -1)
    mag = Wf.abs().max()
    if not mag:
        return dict(shape=list(Wf.shape), full_rank=min(Wf.shape), effective_rank=0.,
                    headroom_pct=100., r95=0, r99=0, top1_energy_pct=0., cond_ratio=None, zero=True)
    S = torch.linalg.svdvals(Wf / mag).double()
    full_rank = int(min(Wf.shape[0], Wf.shape[1]))
    e2 = S.square()
    p = e2 / e2.sum()
    ent = float(-(torch.special.xlogy(p, p)).sum().item())
    erank = math.exp(ent)
    cum = torch.cumsum(p, dim=0)
    r95 = int((cum < 0.95).sum().item()) + 1
    r99 = int((cum < 0.99).sum().item()) + 1
    top1_frac = float(p[0].item())
    headroom = max(0.0, 1.0 - erank / max(1, full_rank))
    return {
        "shape": [int(Wf.shape[0]), int(Wf.shape[1])],
        "full_rank": full_rank,
        "effective_rank": round(erank, 1),
        "headroom_pct": round(100.0 * headroom, 1),
        "r95": r95,
        "r99": r99,
        "top1_energy_pct": round(100.0 * top1_frac, 2),
        "cond_ratio": round(float((S[0] / S[-1].clamp_min(1e-8)).item()), 1),
    }


@torch.no_grad()
def spectral_capacity_audit(model: nn.Module, verbose: bool = True) -> Dict[str, Any]:
    """Profile spectral effective rank & free orthogonal headroom across all transformer layers."""
    t0 = time.time()
    by_layer: Dict[int, List[Tuple[str, Dict[str, float]]]] = collections.defaultdict(list)
    for name, mod in model.named_modules():
        if "vision" in name.lower() or "visual" in name.lower():
            continue
        if isinstance(mod, nn.Linear) and mod.weight.is_floating_point() and mod.weight.device.type != "meta":
            m = LAYER_RE.search(name)
            if not m:
                continue
            lidx = int(m.group(1))
            if min(mod.weight.shape) < 64:
                continue
            st = matrix_spectral_stats(mod.weight)
            by_layer[lidx].append((name, st))

    layer_summary = []
    for lidx in sorted(by_layer.keys()):
        items = by_layer[lidx]
        avg_headroom = sum(s["headroom_pct"] for _, s in items) / len(items)
        avg_erank = sum(s["effective_rank"] for _, s in items) / len(items)
        avg_r95_ratio = sum(s["r95"] / s["full_rank"] for _, s in items) / len(items)
        layer_summary.append({
            "layer": lidx,
            "num_matrices": len(items),
            "avg_effective_rank": round(avg_erank, 1),
            "avg_headroom_pct": round(avg_headroom, 1),
            "avg_r95_ratio": round(avg_r95_ratio, 3),
            "matrices": {n: s for n, s in items},
        })

    ranked_headroom = sorted(layer_summary, key=lambda r: r["avg_headroom_pct"], reverse=True)
    if verbose:
        print(f"  Spectral capacity audit finished in {time.time()-t0:.1f}s ({len(layer_summary)} layers):")
        print("  Top-5 Layers With Most Free Orthogonal Headroom (best for grafting / AlphaEdit):")
        for r in ranked_headroom[:5]:
            print(f"    L{r['layer']:2d}: free_headroom={r['avg_headroom_pct']:5.1f}% | avg_erank={r['avg_effective_rank']:6.1f} | 95%_energy_rank={r['avg_r95_ratio']*100:4.1f}%")
        print("  Top-5 Most Spectrally Dense / Saturated Layers (DO NOT over-compress):")
        for r in ranked_headroom[-5:]:
            print(f"    L{r['layer']:2d}: free_headroom={r['avg_headroom_pct']:5.1f}% | avg_erank={r['avg_effective_rank']:6.1f} | 95%_energy_rank={r['avg_r95_ratio']*100:4.1f}%")

    return {
        "layers": layer_summary,
        "best_graft_layers": [r["layer"] for r in ranked_headroom[:5]],
        "most_saturated_layers": [r["layer"] for r in ranked_headroom[-5:]],
    }


@torch.no_grad()
def export_diff_to_lora(
    base_weights: Dict[str, torch.Tensor],
    edited_weights: Dict[str, torch.Tensor],
    out_path: str,
    rank: int = 8,
    min_delta_norm: float = 1e-6,
) -> Dict[str, Any]:
    """Convert any surgical weight-space diff into a compact rank-k LoRA adapter (`.pt` or `.safetensors`)."""
    if not isinstance(rank, int) or rank <= 0 or not math.isfinite(min_delta_norm) or min_delta_norm < 0:
        raise ValueError("Invalid rank or delta threshold")
    out_path = os.fspath(out_path)
    lora_tensors: Dict[str, torch.Tensor] = {}
    stats = {}
    for name, W_ed in edited_weights.items():
        if name not in base_weights:
            continue
        W_base = base_weights[name]
        if W_base.ndim != 2 or W_base.shape != W_ed.shape:
            continue
        diff = W_ed.detach().float() - W_base.detach().float()
        dnorm = float(diff.norm().item())
        if not math.isfinite(dnorm):
            raise ValueError("Invalid delta for " + name)
        if not dnorm or dnorm < min_delta_norm:
            continue
        U, S, Vh = torch.linalg.svd(diff, full_matrices=False)
        r = min(rank, len(S))
        lora_B = (U[:, :r] * S[:r].sqrt().unsqueeze(0)).contiguous().half().cpu()
        lora_A = (S[:r].sqrt().unsqueeze(1) * Vh[:r, :]).contiguous().half().cpu()
        if not torch.isfinite(lora_B).all() or not torch.isfinite(lora_A).all():
            raise ValueError("FP16 export overflow for " + name)
        recon = torch.matmul(lora_B.float(), lora_A.float())
        rel_err = float((diff.cpu() - recon).norm().item() / (dnorm + 1e-12))
        clean_key = name[:-7] if name.endswith(".weight") else name
        lora_tensors[f"{clean_key}.lora_A.weight"] = lora_A
        lora_tensors[f"{clean_key}.lora_B.weight"] = lora_B
        stats[clean_key] = {"rank": r, "delta_norm": round(dnorm, 5), "rel_recon_err": round(rel_err, 6)}

    if out_path.endswith(".safetensors"):
        from safetensors.torch import save_file
        save_file(lora_tensors, out_path)
    else:
        torch.save(lora_tensors, out_path)

    kb = os.path.getsize(out_path) / 1024.0
    return {"path": out_path, "size_kb": round(kb, 1), "num_modules": len(stats), "modules": stats}


def verify(model_id: str) -> bool:
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Spectral Capacity Navigator & LoRA Exporter Verification on {model_id} ({device}) ===")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    audit = spectral_capacity_audit(model, verbose=True)

    # Test diff-to-LoRA export on a synthetic rank-4 surgical edit!
    target_name, target_mod = next(
        (n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and "down_proj" in n
    )
    W0 = target_mod.weight.detach().clone()
    dW = torch.randn(W0.shape[0], 4, device=device) @ torch.randn(4, W0.shape[1], device=device) * 0.01
    W1 = (W0.float() + dW).to(W0.dtype)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out_st = os.path.join(tmp, "test_wsp_export.safetensors")
        exp_info = export_diff_to_lora({target_name + ".weight": W0}, {target_name + ".weight": W1}, out_st, rank=8)
    rel_err = exp_info["modules"][target_name]["rel_recon_err"]
    ok = len(audit["layers"]) >= 12 and exp_info["num_modules"] == 1 and rel_err < 2e-3
    print(f"  Diff->Safetensors LoRA export: size={exp_info['size_kb']} KB, rel_recon_err={rel_err:.2e} {'OK' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Weight-Space Spectral Navigator & LoRA Exporter")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    sys.exit(0 if verify(args.model) else 1)


if __name__ == "__main__":
    main()
