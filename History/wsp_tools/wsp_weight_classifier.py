#!/usr/bin/env python3
"""
WSP Weight Type Identification & Sorting Tool (`wsp_weight_classifier.py`)

Scans any `.safetensors` surgical bundle, PyTorch `nn.Module`, or `.strata` manifest and:
  1. Identifies exact structural/functional weight types (Attention Q/K/V/Gate/Out/RelPos,
     Looped-Core Memory Controllers Down/Gain/Forget, MoE Router/Experts, Vision Merger,
     Embed/Unembed, Norms, ShortConv, Orthogonal Port Basis, ReLU Circuit Weights).
  2. Computes exact spectral fingerprints via SVD:
       - Effective Rank (Shannon entropy of normalized singular energies)
       - Rank Utilization & Spectral Headroom (1 - eff_rank / max_rank)
       - Condition Number (s_max / s_min) & Top-1 Spectral Dominance
       - Tail Energy Noise Ratio (fraction of energy in bottom 25% of singular modes)
  3. Sorts all weights into actionable Surgery Tiers:
       - TIER_S_PRIME_SURGICAL   (high headroom, high plasticity, ideal for coding/tool/reasoning implants)
       - TIER_A_SCALPEL_ONLY     (loop controllers or medium headroom; requires anchor-nullspace + trust region)
       - TIER_B_PROTECTED_LOCKED (low headroom / anchor-critical / norms / embed / unembed -> DO NOT EDIT!)
       - TIER_C_NOISY_TAIL       (stacked adapters with high tail variance -> candidate for SVD/Gram-Schmidt cleanup)
       - TIER_M_ACTIVE_CIRCUIT   (orthogonal port bases Q_port/Q_calc/Q_code & exact ReLU circuit weights)
"""
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from safetensors.torch import load_file


@dataclass
class WeightProfile:
    name: str
    layer: Optional[int]
    region: str                # "PRELUDE_L0_5", "LOOP_CORE_L6_17", "CODA_L18_23", "ACTIVE_CIRCUIT", "GLOBAL"
    weight_type: str           # e.g. "ATTENTION_GATE", "LOOP_CTRL_GAIN", "RELU_CIRCUIT", ...
    shape: List[int]
    rank: int
    eff_rank: float
    headroom_pct: float
    fro_norm: float
    top1_dominance: float
    tail_noise_ratio: float
    condition_num: float
    surgery_tier: str
    recommended_action: str


def classify_weight_type(name: str) -> str:
    n = name.lower()
    if n.startswith("wsp.q_"):
        return "ORTHO_PORT_BASIS"
    if n.startswith("wsp.alpha_keys"):
        return "ALPHAEDIT_CAUSAL_KEYS"
    if n.startswith("wsp.calc3d.") or n.startswith("wsp.code."):
        return "RELU_CIRCUIT_WEIGHT"
    if "vision" in n or "merger" in n:
        return "VISION_ENCODER"
    if "embed" in n and "unembed" not in n:
        return "TOKEN_EMBEDDING"
    if "unembed" in n or "lm_head" in n:
        return "LM_UNEMBED_HEAD"
    if "norm" in n or "attn_res" in n:
        return "NORM_OR_DEPTH_RES"
    if "sconv" in n or "short_conv" in n:
        return "SHORT_CONV"
    if "controllers" in n or "message_gate" in n:
        if "gain" in n or "message_gate_proj" in n:
            return "LOOP_CTRL_GAIN"
        if "forget" in n:
            return "LOOP_CTRL_FORGET"
        return "LOOP_CTRL_DOWN"
    if "wq_du" in n or "q_proj" in n:
        return "ATTENTION_QUERY"
    if "wk_dv" in n or "k_proj" in n:
        return "ATTENTION_KEY"
    if "wv_dv" in n or "v_proj" in n:
        return "ATTENTION_VALUE"
    if "gate_attn" in n or "o_proj.gate_proj" in n:
        return "ATTENTION_GATE"
    if "wo_ud" in n or "o_proj.linear" in n or n.endswith("o_proj"):
        return "ATTENTION_OUT"
    if "wr_du" in n or "relative_position_bias" in n:
        return "REL_POS_BIAS"
    if "mlp.gate" in n or "router" in n:
        return "MOE_ROUTER"
    if "expert" in n or "mlp." in n:
        return "MOE_EXPERT_FFN"
    return "OTHER_LINEAR"


def classify_region(name: str, layer: Optional[int]) -> str:
    if name.startswith("wsp."):
        return "ACTIVE_CIRCUIT"
    if layer is None:
        return "GLOBAL"
    if layer < 6:
        return "PRELUDE_L0_5"
    if layer < 18:
        return "LOOP_CORE_L6_17"
    return "CODA_L18_23"


def _spectral_stats(W: torch.Tensor) -> Dict[str, float]:
    M = W.detach().float()
    if M.ndim == 1:
        fro = float(M.norm().item())
        return {
            "rank": 1, "eff_rank": 1.0, "headroom_pct": 0.0,
            "fro_norm": fro, "top1_dom": 1.0, "tail_noise": 0.0, "cond": 1.0,
        }
    S = torch.linalg.svdvals(M)
    nz = S[S > 1e-7]
    r_max = min(int(M.shape[0]), int(M.shape[1]))
    if nz.numel() == 0:
        return {
            "rank": 0, "eff_rank": 0.0, "headroom_pct": 100.0,
            "fro_norm": 0.0, "top1_dom": 0.0, "tail_noise": 0.0, "cond": 1.0,
        }
    s2 = nz ** 2
    tot = float(s2.sum().item())
    p = (s2 / tot).clamp(min=1e-18)
    erank = math.exp(float(-(p * torch.log(p)).sum().item()))
    headroom = max(0.0, (1.0 - erank / max(1.0, float(r_max))) * 100.0)
    top1 = float((s2[0] / tot).item())
    # Tail noise: fraction of energy in bottom 25% of nonzero modes
    k_tail = max(1, nz.numel() // 4)
    tail_e = float((s2[-k_tail:].sum() / tot).item()) if nz.numel() >= 4 else 0.0
    cond = float((nz[0] / nz[-1].clamp(min=1e-7)).item())
    return {
        "rank": int(nz.numel()),
        "eff_rank": erank,
        "headroom_pct": headroom,
        "fro_norm": math.sqrt(tot),
        "top1_dom": top1,
        "tail_noise": tail_e,
        "cond": min(cond, 1e6),
    }


def assign_surgery_tier(wtype: str, region: str, stats: Dict[str, float], is_adapter: bool) -> tuple[str, str]:
    if wtype in ("ORTHO_PORT_BASIS", "RELU_CIRCUIT_WEIGHT", "ALPHAEDIT_CAUSAL_KEYS"):
        return "TIER_M_ACTIVE_CIRCUIT", "Keep strictly orthonormal; edit only via verified circuit packer"
    if wtype in ("TOKEN_EMBEDDING", "LM_UNEMBED_HEAD", "NORM_OR_DEPTH_RES", "SHORT_CONV", "MOE_ROUTER"):
        return "TIER_B_PROTECTED_LOCKED", "LOCKED: load-bearing anchor/routing tensor; do not edit"
    if wtype == "ATTENTION_VALUE" and region == "CODA_L18_23":
        return "TIER_B_PROTECTED_LOCKED", "LOCKED: saturated coda V-proj (<10% headroom); high hallucination risk"
    if wtype in ("LOOP_CTRL_GAIN", "LOOP_CTRL_FORGET", "LOOP_CTRL_DOWN"):
        return "TIER_A_SCALPEL_ONLY", "Loop-memory controller: edit with tight trust-region & anchor nullspace"
    if is_adapter and stats["tail_noise"] > 0.04 and stats["rank"] >= 20:
        return "TIER_C_NOISY_TAIL", "Multi-adapter stack with tail variance: candidate for Gram-Schmidt deconfliction"
    if region == "LOOP_CORE_L6_17" and wtype in ("ATTENTION_GATE", "ATTENTION_OUT", "ATTENTION_QUERY", "REL_POS_BIAS"):
        return "TIER_S_PRIME_SURGICAL", "Prime looped-core coding/reasoning/tool surgical target (3x pass leverage!)"
    if not is_adapter and stats["headroom_pct"] < 12.0:
        return "TIER_B_PROTECTED_LOCKED", "LOCKED: low spectral headroom (<12%)"
    if region == "CODA_L18_23":
        return "TIER_A_SCALPEL_ONLY", "Coda readout layer: anchor-protected AlphaEdit / precision LoRA only"
    return "TIER_S_PRIME_SURGICAL", "Safe surgical target under anchor-nullspace projection"


class WeightTypeClassifier:
    """Identifies, fingerprints, and sorts all weights in a bundle or PyTorch model."""

    def classify_bundle(self, bundle_path: str) -> Dict[str, Any]:
        sd = load_file(bundle_path)
        profiles: List[WeightProfile] = []
        handled = set()

        # 1. Reconstructed LoRA adapter pairs (dW = B @ A)
        lora_bases = sorted(k[:-7] for k in sd if k.endswith(".lora_A"))
        for bname in lora_bases:
            A = sd[bname + ".lora_A"].float()
            B = sd[bname + ".lora_B"].float()
            handled.add(bname + ".lora_A")
            handled.add(bname + ".lora_B")
            dW = B @ A
            m = re.search(r"layers\.(\d+)\.", bname)
            layer = int(m.group(1)) if m else None
            wtype = classify_weight_type(bname)
            region = classify_region(bname, layer)
            st = _spectral_stats(dW)
            tier, rec = assign_surgery_tier(wtype, region, st, is_adapter=True)
            profiles.append(WeightProfile(
                name=bname, layer=layer, region=region, weight_type=wtype,
                shape=[int(B.shape[0]), int(A.shape[1])],
                rank=int(A.shape[0]), eff_rank=round(st["eff_rank"], 2),
                headroom_pct=round(st["headroom_pct"], 1), fro_norm=round(st["fro_norm"], 4),
                top1_dominance=round(st["top1_dom"], 4), tail_noise_ratio=round(st["tail_noise"], 4),
                condition_num=round(st["cond"], 2), surgery_tier=tier, recommended_action=rec,
            ))

        # 2. Standalone tensors (Q_port, Q_calc, Q_code, alpha_keys, ReLU circuit weights)
        for k, v in sorted(sd.items()):
            if k in handled:
                continue
            m = re.search(r"layers\.(\d+)\.", k)
            layer = int(m.group(1)) if m else None
            wtype = classify_weight_type(k)
            region = classify_region(k, layer)
            st = _spectral_stats(v)
            tier, rec = assign_surgery_tier(wtype, region, st, is_adapter=False)
            profiles.append(WeightProfile(
                name=k, layer=layer, region=region, weight_type=wtype,
                shape=list(v.shape), rank=st["rank"], eff_rank=round(st["eff_rank"], 2),
                headroom_pct=round(st["headroom_pct"], 1), fro_norm=round(st["fro_norm"], 4),
                top1_dominance=round(st["top1_dom"], 4), tail_noise_ratio=round(st["tail_noise"], 4),
                condition_num=round(st["cond"], 2), surgery_tier=tier, recommended_action=rec,
            ))

        return self._package_sorted(bundle_path, profiles)

    @torch.no_grad()
    def classify_pytorch_model(self, model: nn.Module, name_tag: str = "pytorch_model") -> Dict[str, Any]:
        profiles: List[WeightProfile] = []
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or not mod.weight.is_floating_point():
                continue
            if mod.weight.device.type == "meta":
                continue
            m = re.search(r"layers\.(\d+)\.", name)
            layer = int(m.group(1)) if m else None
            wtype = classify_weight_type(name)
            region = classify_region(name, layer)
            st = _spectral_stats(mod.weight.cpu())
            tier, rec = assign_surgery_tier(wtype, region, st, is_adapter=False)
            profiles.append(WeightProfile(
                name=name, layer=layer, region=region, weight_type=wtype,
                shape=list(mod.weight.shape), rank=st["rank"], eff_rank=round(st["eff_rank"], 2),
                headroom_pct=round(st["headroom_pct"], 1), fro_norm=round(st["fro_norm"], 4),
                top1_dominance=round(st["top1_dom"], 4), tail_noise_ratio=round(st["tail_noise"], 4),
                condition_num=round(st["cond"], 2), surgery_tier=tier, recommended_action=rec,
            ))
        return self._package_sorted(name_tag, profiles)

    def _package_sorted(self, source: str, profiles: List[WeightProfile]) -> Dict[str, Any]:
        tier_order = {
            "TIER_S_PRIME_SURGICAL": 0,
            "TIER_C_NOISY_TAIL": 1,
            "TIER_A_SCALPEL_ONLY": 2,
            "TIER_M_ACTIVE_CIRCUIT": 3,
            "TIER_B_PROTECTED_LOCKED": 4,
        }
        profiles.sort(key=lambda p: (tier_order.get(p.surgery_tier, 9), -p.fro_norm, p.name))
        by_tier: Dict[str, List[str]] = defaultdict(list)
        by_type: Dict[str, List[str]] = defaultdict(list)
        for p in profiles:
            by_tier[p.surgery_tier].append(p.name)
            by_type[p.weight_type].append(p.name)
        return {
            "source": source,
            "total_weights": len(profiles),
            "counts_by_tier": {k: len(v) for k, v in sorted(by_tier.items())},
            "counts_by_type": {k: len(v) for k, v in sorted(by_type.items())},
            "sorted_by_tier": dict(by_tier),
            "sorted_by_type": dict(by_type),
            "profiles": [asdict(p) for p in profiles],
        }


if __name__ == "__main__":
    bundle = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools/inkling2_strata_wsp_bundle.safetensors')
    clf = WeightTypeClassifier()
    rep = clf.classify_bundle(bundle)
    print(f"=== WSP WEIGHT TYPE CLASSIFIER & SORTER ({os.path.basename(bundle)}) ===")
    print("Counts by Surgery Tier:", rep["counts_by_tier"])
    print("Counts by Weight Type: ", rep["counts_by_type"])
    print("\nSorted Surgery Manifest:")
    for p in rep["profiles"]:
        short = p["name"].replace("model.llm.", "")
        print(
            f"  [{p['surgery_tier']:23s}] {p['weight_type']:21s} | {short:40s} | "
            f"r={p['rank']:3d} erank={p['eff_rank']:5.1f} ||W||={p['fro_norm']:6.3f} tail={p['tail_noise_ratio']:.3f}"
        )
