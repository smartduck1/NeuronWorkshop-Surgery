"""Causal Circuit Tracer, Logit Lens & Culprit-Column Blame Finder (wsp_circuit_tracer.py).

Gives Weight-Space Programming direct X-ray vision into HOW and WHERE a transformer
forms answers—or flips from a right answer to a hallucination:

  1. `logit_lens(model, tokenizer, prompt, good_str, bad_str)`:
     Projects every layer's residual stream through the model's final norm + `lm_head`,
     printing the exact layer-by-layer logit margin `logit(good) - logit(bad)` and top-1
     predicted token at every depth (`L0 .. L_N`).
  2. `causal_patch_scan(model, tokenizer, clean_prompt, corrupt_prompt, good_str, bad_str)`:
     True causal activation patching: runs `clean_prompt` to cache every layer's residual
     output, then runs `corrupt_prompt` patching ONE layer at a time from `clean -> corrupt`
     and measuring exact **causal restoration %**:
         restoration(L) = (margin_patched(L) - margin_corrupt) / (margin_clean - margin_corrupt)
     Immediately pinpoints the exact 1-2 decisive circuit layers!
  3. `find_culprit_columns(layer_mod, h_bad, h_good, target_dir, top_k=64)`:
     Pinpoints the exact top-K input columns inside `down_proj` / `o_proj` that push
     activations most strongly in the unwanted direction (directly ready for surgical WSP edits!).

Usage:
    python wsp_tools/wsp_circuit_tracer.py --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def locate_backbone(model: nn.Module) -> Tuple[nn.ModuleList, Optional[nn.Module], nn.Module]:
    """Automatically locate `(layers_ModuleList, final_norm, lm_head)` on any HF CausalLM / MultimodalLM."""
    layers = None
    for path in (
        "model.language_model.layers",
        "language_model.model.layers",
        "model.layers",
        "transformer.h",
        "layers",
    ):
        cur = model
        ok = True
        for p in path.split("."):
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) >= 4:
            layers = cur
            break
    if layers is None:
        cands = [
            (1 if "vis" in n.lower() else 0, -len(m), m)
            for n, m in model.named_modules()
            if isinstance(m, nn.ModuleList) and len(m) >= 4
        ]
        if not cands:
            raise RuntimeError("Could not locate transformer layers ModuleList.")
        cands.sort()
        layers = cands[0][2]

    final_norm = None
    for path in ("model.language_model.norm", "language_model.model.norm", "model.norm", "transformer.ln_f", "norm"):
        cur = model
        ok = True
        for p in path.split("."):
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.Module):
            final_norm = cur
            break

    lm_head = None
    for name, mod in model.named_modules():
        if name.endswith("lm_head") and hasattr(mod, "weight"):
            lm_head = mod
            break
    if lm_head is None:
        raise RuntimeError("Could not locate lm_head.")
    return layers, final_norm, lm_head


def _first_tok_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Empty tokenization for {text!r}")
    return int(ids[0])


@torch.no_grad()
def logit_lens(
    model: nn.Module,
    tokenizer,
    prompt: str,
    good_str: str,
    bad_str: str,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Project every layer's last-token hidden state through `final_norm + lm_head`."""
    layers, final_norm, lm_head = locate_backbone(model)
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    good_id = _first_tok_id(tokenizer, good_str)
    bad_id = _first_tok_id(tokenizer, bad_str)

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for idx, layer in enumerate(layers):
        def _mk(i):
            def _hk(_m, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[i] = hs[0, -1, :].detach()
            return _hk
        hooks.append(layer.register_forward_hook(_mk(idx)))

    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
    _ = model(input_ids=ids)
    for h in hooks:
        h.remove()

    rows = []
    if verbose:
        print(f"\n  [Logit Lens] prompt={prompt!r} | good={good_str!r}({good_id}) vs bad={bad_str!r}({bad_id})")
    for i in range(len(layers)):
        h_vec = captured[i].unsqueeze(0)
        if final_norm is not None:
            h_vec = final_norm(h_vec.to(next(final_norm.parameters()).device))
        logits = lm_head(h_vec.to(lm_head.weight.device))[0].float()
        probs = F.softmax(logits, dim=-1)
        g_logit, b_logit = float(logits[good_id].item()), float(logits[bad_id].item())
        margin = g_logit - b_logit
        top_id = int(logits.argmax().item())
        top_tok = tokenizer.decode([top_id]).replace("\n", "\\n")
        row = {
            "layer": i,
            "margin": round(margin, 3),
            "p_good": round(float(probs[good_id].item()), 5),
            "p_bad": round(float(probs[bad_id].item()), 5),
            "top1_tok": top_tok,
        }
        rows.append(row)
        if verbose and (i % 3 == 0 or i == len(layers) - 1 or abs(margin) > 2.0):
            print(f"    L{i:2d}: margin={margin:+7.3f} | p_good={row['p_good']:.4f} p_bad={row['p_bad']:.4f} | top1={top_tok!r}")
    return rows


@torch.no_grad()
def causal_patch_scan(
    model: nn.Module,
    tokenizer,
    clean_prompt: str,
    corrupt_prompt: str,
    good_str: str,
    bad_str: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Causal activation patching across all transformer layers (last-token residual stream)."""
    layers, _, _ = locate_backbone(model)
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    good_id = _first_tok_id(tokenizer, good_str)
    bad_id = _first_tok_id(tokenizer, bad_str)

    clean_ids = tokenizer(clean_prompt, return_tensors="pt").input_ids.to(dev)
    corrupt_ids = tokenizer(corrupt_prompt, return_tensors="pt").input_ids.to(dev)

    # 1. Clean run: cache every layer's last-token hidden state + clean margin
    clean_cache: Dict[int, torch.Tensor] = {}
    hooks = []
    for idx, layer in enumerate(layers):
        def _mk(i):
            def _hk(_m, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                clean_cache[i] = hs[:, -1, :].detach().clone()
            return _hk
        hooks.append(layer.register_forward_hook(_mk(idx)))
    clean_logits = model(input_ids=clean_ids).logits[0, -1].float()
    for h in hooks:
        h.remove()
    clean_margin = float((clean_logits[good_id] - clean_logits[bad_id]).item())

    # 2. Corrupted baseline margin
    corrupt_logits = model(input_ids=corrupt_ids).logits[0, -1].float()
    corrupt_margin = float((corrupt_logits[good_id] - corrupt_logits[bad_id]).item())
    denom = clean_margin - corrupt_margin
    if abs(denom) < 1e-5:
        denom = 1e-5

    # 3. Patch ONE layer at a time from clean -> corrupt and measure exact restoration!
    per_layer = []
    for idx, layer in enumerate(layers):
        def _patch_hk(_m, _inp, out, target_vec=clean_cache[idx]):
            hs = out[0] if isinstance(out, tuple) else out
            hs = hs.clone()
            hs[:, -1, :] = target_vec.to(device=hs.device, dtype=hs.dtype)
            return (hs,) + out[1:] if isinstance(out, tuple) else hs

        hnd = layer.register_forward_hook(_patch_hk)
        p_logits = model(input_ids=corrupt_ids).logits[0, -1].float()
        hnd.remove()
        p_margin = float((p_logits[good_id] - p_logits[bad_id]).item())
        restoration = (p_margin - corrupt_margin) / denom
        per_layer.append({
            "layer": idx,
            "patched_margin": round(p_margin, 3),
            "restoration": round(restoration, 4),
        })

    ranked = sorted(per_layer, key=lambda r: abs(r["restoration"]), reverse=True)
    if verbose:
        print(f"\n  [Causal Patch Scan] clean_margin={clean_margin:+.3f} | corrupt_margin={corrupt_margin:+.3f}")
        print("  Top-5 Most Causally Decisive Layers:")
        for r in ranked[:5]:
            bar = "█" * int(min(25, max(0, round(r["restoration"] * 25))))
            print(f"    L{r['layer']:2d}: restoration={r['restoration']*100:+6.1f}% (margin={r['patched_margin']:+7.3f}) {bar}")

    return {
        "clean_margin": round(clean_margin, 4),
        "corrupt_margin": round(corrupt_margin, 4),
        "top_layers": ranked[:5],
        "per_layer": per_layer,
    }


@torch.no_grad()
def find_culprit_columns(
    linear_mod: nn.Linear,
    act_bad: torch.Tensor,
    act_good: torch.Tensor,
    target_dir: torch.Tensor,
    top_k: int = 32,
) -> Dict[str, Any]:
    """Identify the exact top-K input columns of a `down_proj` / `o_proj` matrix that contribute
    most strongly to pushing `bad` activations along `target_dir` relative to `good` activations!
    Formula: contribution_j = (mean(act_bad[:, j]) - mean(act_good[:, j])) * dot(W[:, j], target_dir).
    """
    W = linear_mod.weight.detach().float()           # [out, in]
    d = F.normalize(target_dir.detach().float().to(W.device), dim=0)
    col_align = torch.mv(W.T, d)                     # [in]
    act_diff = (act_bad.float().mean(dim=0) - act_good.float().mean(dim=0)).to(W.device)  # [in]
    blame = act_diff * col_align                     # [in]: positive = pushes bad along target_dir!
    k = min(top_k, W.shape[1])
    vals, idxs = torch.topk(blame.abs(), k=k)
    total_abs = float(blame.abs().sum().item()) + 1e-12
    top_share = float(vals.sum().item()) / total_abs
    return {
        "top_k": k,
        "in_dim": W.shape[1],
        "top_indices": idxs.cpu().tolist(),
        "top_scores": [round(float(blame[i].item()), 5) for i in idxs],
        "top_k_blame_share": round(top_share, 4),
    }


def verify(model_id: str) -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== Causal Circuit Tracer Verification on {model_id} ({device}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device).eval()

    # 1. Logit Lens on capital-city factual recall
    lens = logit_lens(model, tok, "The capital of France is", " Paris", " Berlin", verbose=True)

    # 2. Causal Patch Scan: clean ("The capital of France is") vs corrupt ("The capital of Germany is")
    patch = causal_patch_scan(
        model, tok,
        clean_prompt="The capital of France is",
        corrupt_prompt="The capital of Germany is",
        good_str=" Paris",
        bad_str=" Berlin",
        verbose=True,
    )

    # 3. Culprit column finder on the #1 decisive layer's MLP down_proj
    layers, _, _ = locate_backbone(model)
    top_l = patch["top_layers"][0]["layer"]
    dp = getattr(getattr(layers[top_l], "mlp", None), "down_proj", None)
    col_ok = True
    if dp is not None:
        in_d, out_d = dp.weight.shape[1], dp.weight.shape[0]
        a_bad = torch.randn(8, in_d, device=device)
        a_good = torch.randn(8, in_d, device=device)
        t_dir = torch.randn(out_d, device=device)
        # Inject strong blame on column 7 to verify exact recovery!
        a_bad[:, 7] += 20.0 * torch.sign(torch.dot(dp.weight[:, 7].float(), t_dir))
        res = find_culprit_columns(dp, a_bad, a_good, t_dir, top_k=8)
        col_ok = (res["top_indices"][0] == 7)
        print(f"  [Culprit Columns L{top_l}] top_idx={res['top_indices'][:5]} (injected #7 -> {'OK' if col_ok else 'FAIL'}), top8_share={res['top_k_blame_share']*100:.1f}%")

    ok = (
        len(lens) == len(layers)
        and patch["clean_margin"] > 2.0
        and patch["corrupt_margin"] < -2.0
        and patch["top_layers"][0]["restoration"] > 0.5
        and col_ok
    )
    print(f"  Circuit Tracer Verification: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Causal Circuit Tracer & Logit Lens")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    sys.exit(0 if verify(args.model) else 1)


if __name__ == "__main__":
    main()
