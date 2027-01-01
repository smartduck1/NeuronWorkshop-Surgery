#!/usr/bin/env python3
"""
WSP Connection & Signal Tracing Tool (`wsp_signal_tracer.py`)

Traces real weight-to-weight signal pathways across Inkling-2-Mini's 3x Looped Core
(Prelude L0..5 -> Core L6..17 x 3 passes with L17->L6 loopback + loop controllers ->
Coda L18..23 -> lm_head) OR across any `.safetensors` surgical implant bundle so edits:
  1. Preserve factual anchor subspaces (`V_anchor`) with near-zero leakage,
  2. Strengthen strongly connected downstream wires (`U_strong`) instead of tearing them,
  3. Detect fragile bottleneck wires & orphaned/dead singular modes before committing edits,
  4. Project any proposed delta `dW` (gradient or direct surgery) through a Damage-Free
     Signal-Preserving Projector with explicit Signal Preservation Ratio (SPR) & Wire Gain metrics.
"""

import math
import os
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file

from wsp_factors import pairs, thin_svd

# Exact Inkling-2-Mini 3x Looped Core causal topology
INKLING2_TOPOLOGY = {
    "prelude": list(range(0, 6)),
    "core": list(range(6, 18)),
    "coda": list(range(18, 24)),
    "num_passes": 3,
    "block_size": 6,
    "loopback_edge": (17, 6),  # end of Pass p feeds back into L6..17 message controllers on Pass p+1!
}


@dataclass
class WireTraceEdge:
    src_module: str
    dst_module: str
    edge_kind: str  # "sequential", "loopback", "controller_gate", "attn_internal", "readout"
    signal_gain: float  # ||W_dst @ U_src||_F / ||U_src||_F (or subspace overlap cosine)
    top_sv_alignment: float  # max cosine between top-k output dirs of src and top-k input dirs of dst
    effective_rank: float
    fragility: float  # 0..1 (higher = load-bearing bottleneck; avoid destructive edits!)
    status: str  # "STRONG_WIRE", "MODERATE_WIRE", "WEAK_ORPHAN", "FRAGILE_BOTTLENECK"


def _effective_rank(S: torch.Tensor) -> float:
    s2 = S.float() ** 2
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = (s2 / tot).clamp(min=1e-18)
    ent = float(-(p * torch.log(p)).sum().item())
    return math.exp(ent)


def _subspace_alignment(U_src: torch.Tensor, V_dst: torch.Tensor) -> Tuple[float, float]:
    """Measure how strongly `U_src` [D, k1] (column space of writer) aligns with `V_dst` [D, k2] (row space of reader).
    Returns `(mean_energy_transfer, max_principal_cosine)` in [0, 1].
    """
    if U_src.shape[0] != V_dst.shape[0] or U_src.numel() == 0 or V_dst.numel() == 0:
        return 0.0, 0.0

    def basis(x):
        u, s, _ = torch.linalg.svd(x.double(), full_matrices=False)
        return u[:, s > s[0] * 1e-7]

    Q1, Q2 = basis(U_src), basis(V_dst)
    if not Q1.size(1) or not Q2.size(1):
        return 0.0, 0.0
    M = Q1.T @ Q2  # [k1, k2], singular values = cosines of principal angles!
    sv = torch.linalg.svdvals(M)
    max_cos = float(sv.max().item()) if sv.numel() > 0 else 0.0
    energy_transfer = float((sv**2).mean().item()) if sv.numel() > 0 else 0.0
    return energy_transfer, max_cos


def _extract_layer_idx(name: str) -> Optional[int]:
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


class SignalConnectionTracer:
    """Traces weight-to-weight signal wires and enforces damage-free surgical projections."""

    def __init__(self, top_k_dirs: int = 16):
        self.top_k_dirs = top_k_dirs

    # ------------------------------------------------------------------
    # Mode A: Trace across a surgical `.safetensors` bundle (local RTX 5000, 0 VRAM!)
    # ------------------------------------------------------------------
    def trace_bundle(self, bundle_path: str) -> Dict[str, Any]:
        sd = load_file(bundle_path)
        lora_bases = pairs(sd)
        if not lora_bases:
            raise ValueError("No supported LoRA pairs to trace")

        # Compute exact SVD factorizations (U_out, S, V_in) of every surgical delta dW = B @ A
        nodes: Dict[str, Dict[str, Any]] = {}
        for name, (ka, kb) in lora_bases.items():
            A, B = sd[ka], sd[kb]
            U, S, Vh = thin_svd(A, B)
            keep = min(self.top_k_dirs, int((S > S[0] * 1e-8).sum()))
            erank = _effective_rank(S)
            fro = float(S.norm().item())
            top1_dom = float((S[0] ** 2 / (S**2).sum().clamp(min=1e-12)).item())
            nodes[name] = {
                "layer": _extract_layer_idx(name),
                "shape": [int(B.shape[0]), int(A.shape[1])],
                "rank": int(A.shape[0]),
                "eff_rank": round(erank, 2),
                "fro_norm": round(fro, 4),
                "top1_dominance": round(top1_dom, 4),
                "U_out": U[:, :keep],  # [N, keep]
                "V_in": Vh[:keep, :].T,  # [K, keep]
                "S": S[:keep],
            }

        # Build causal directed signal edges between compatible output->input dimensions across layers & passes!
        edges: List[WireTraceEdge] = []
        node_names = list(nodes.keys())
        for s_name in node_names:
            sn = nodes[s_name]
            sL = sn["layer"]
            s_out_dim = sn["shape"][0]
            for d_name in node_names:
                if s_name == d_name:
                    continue
                dn = nodes[d_name]
                dL = dn["layer"]
                d_in_dim = dn["shape"][1]
                if s_out_dim != d_in_dim:
                    continue
                # Determine causal edge type in Inkling-2-Mini's 3x loop!
                edge_kind = None
                if sL is not None and dL is not None:
                    if (
                        sL == dL
                        and (".wq_du" in s_name or ".gate_attn" in s_name)
                        and ".wo_ud" in d_name
                    ):
                        edge_kind = "attn_internal"
                    elif sL < dL:
                        edge_kind = "sequential"
                    elif sL >= 11 and dL <= 17 and sL >= dL and ".wo_ud" in s_name:
                        # Pass p -> Pass p+1 loopback through the 3x Looped Core!
                        edge_kind = "loopback"
                if edge_kind is None:
                    continue

                transfer, max_cos = _subspace_alignment(sn["U_out"], dn["V_in"])
                # Fragility: high alignment + high top1 dominance means a narrow bottleneck wire!
                frag = min(1.0, 0.5 * max_cos + 0.5 * sn["top1_dominance"])
                if frag > 0.72 and transfer > 0.25:
                    status = "FRAGILE_BOTTLENECK"
                elif max_cos >= 0.35 or transfer >= 0.08:
                    status = "STRONG_WIRE"
                elif max_cos >= 0.15:
                    status = "MODERATE_WIRE"
                else:
                    status = "WEAK_ORPHAN"

                edges.append(
                    WireTraceEdge(
                        src_module=s_name,
                        dst_module=d_name,
                        edge_kind=edge_kind,
                        signal_gain=round(transfer, 4),
                        top_sv_alignment=round(max_cos, 4),
                        effective_rank=round(min(sn["eff_rank"], dn["eff_rank"]), 2),
                        fragility=round(frag, 3),
                        status=status,
                    )
                )

        # Check cross-talk against orthogonal port manifolds (Q_port, Q_calc, Q_code)!
        port_crosstalk: Dict[str, Dict[str, float]] = {}
        for pname in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code"):
            if pname not in sd:
                continue
            Q = sd[pname].float()  # [2304, d_p]
            hits = {}
            for name, nd in nodes.items():
                if nd["shape"][0] == Q.shape[0]:
                    _, mc = _subspace_alignment(nd["U_out"], Q)
                    hits[name] = mc
                if nd["shape"][1] == Q.shape[0]:
                    _, mc = _subspace_alignment(nd["V_in"], Q)
                    hits[name] = max(hits.get(name, 0.0), mc)
            port_crosstalk[pname] = hits

        edges.sort(key=lambda e: (e.top_sv_alignment, e.signal_gain), reverse=True)
        strong = [e for e in edges if e.status in ("STRONG_WIRE", "FRAGILE_BOTTLENECK")]
        weak = [e for e in edges if e.status == "WEAK_ORPHAN"]

        return {
            "bundle": bundle_path,
            "num_modules": len(nodes),
            "topology": "Inkling"
            if any(n["layer"] is not None for n in nodes.values())
            else "no topology inferred",
            "num_edges_traced": len(edges),
            "strong_wires": len(strong),
            "weak_orphans": len(weak),
            "top_connected_wires": [asdict(e) for e in edges[:12]],
            "port_manifold_max_cosine": {
                p: (max(h.values()) if h else 0.0) for p, h in port_crosstalk.items()
            },
            "modules": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("U_out", "V_in", "S")}
                for k, v in nodes.items()
            },
        }

    # ------------------------------------------------------------------
    # Mode B: Trace across a live PyTorch nn.Module (full HuggingFace model on GPU/CPU!)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def trace_pytorch_model(
        self,
        model: nn.Module,
        target_layers: Sequence[int] = (11, 17, 23),
        anchor_hidden: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Extract connected downstream reader Grams, strong output subspaces, and anchor nullspaces."""
        lin_by_layer: Dict[int, Dict[str, nn.Linear]] = defaultdict(dict)
        for name, mod in model.named_modules():
            if "vision" in name.lower() or not isinstance(mod, nn.Linear):
                continue
            L = _extract_layer_idx(name)
            if L is not None:
                lin_by_layer[L][name] = mod

        plan: Dict[str, Any] = {"layers": {}}
        for L in target_layers:
            # Readers of layer L's residual output: layer L+1 (plus L6 if L == 17 loopback!)
            reader_layers = [L + 1] if (L + 1) in lin_by_layer else []
            if L == 17 and 6 in lin_by_layer:
                reader_layers.append(6)

            reader_mats = []
            for rL in reader_layers:
                for rname, rmod in lin_by_layer[rL].items():
                    if any(
                        t in rname for t in ("q_proj", "k_proj", "v_proj", "gate_proj", "down_weight")
                    ):
                        w = rmod.weight.detach().float().cpu()
                        if w.ndim == 2:
                            reader_mats.append(w)

            U_strong = None
            if reader_mats:
                # Stack compatible readers [sum N_r, D] -> top right singular vectors = strongest downstream receiver wires!
                D = reader_mats[0].shape[1]
                compat = [w for w in reader_mats if w.shape[1] == D]
                if compat:
                    M_read = torch.cat(compat, dim=0)
                    # Fast randomized / Gram eigendecomp on [D, D]
                    G = M_read.T @ M_read
                    evals, evecs = torch.linalg.eigh(G)
                    idx = torch.argsort(evals, descending=True)[: self.top_k_dirs * 2]
                    U_strong = evecs[:, idx].contiguous()  # [D, 2*k]

            V_anchor = None
            if anchor_hidden and L in anchor_hidden:
                H = anchor_hidden[L].detach().float().cpu()
                _, _, Vh = torch.linalg.svd(H, full_matrices=False)
                V_anchor = Vh[: min(32, Vh.shape[0]), :].contiguous()

            plan["layers"][L] = {
                "reader_layers": reader_layers,
                "num_readers": len(reader_mats),
                "has_U_strong": U_strong is not None,
                "has_V_anchor": V_anchor is not None,
                "U_strong": U_strong,
                "V_anchor": V_anchor,
            }
        return plan

    # ------------------------------------------------------------------
    # Damage-Free Surgical Delta Projector (preserves anchors + strengthens wires!)
    # ------------------------------------------------------------------
    @staticmethod
    @torch.no_grad()
    def project_damage_free_delta(
        dW: torch.Tensor,
        V_anchor: Optional[torch.Tensor] = None,
        U_strong: Optional[torch.Tensor] = None,
        U_protected_ports: Optional[torch.Tensor] = None,
        wire_boost: float = 0.25,
        max_fro_norm: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Project proposed delta `dW` [N, K] so it:
        1. Has ZERO projection onto factual anchor input subspace `V_anchor` [r_a, K],
        2. Has ZERO collision with active weight entrance/exit ports `U_protected_ports` [N, r_p],
        3. Reinforces connected downstream wires `U_strong` [N, r_w] by `(1 + wire_boost)`,
        4. Respects exact trust-region Frobenius radius `max_fro_norm`.
        """
        X = dW.detach().float().clone()
        orig_norm = float(X.norm().item()) + 1e-12

        # 1. Input-side anchor nullspace projection: X <- X - (X @ V_anchor^T) @ V_anchor
        anchor_leak_before = 0.0
        anchor_leak_after = 0.0
        if V_anchor is not None and V_anchor.shape[1] == X.shape[1]:
            Va, _ = torch.linalg.qr(V_anchor.float().T, mode="reduced")  # [K, r_a]
            anchor_leak_before = float((X @ Va).norm().item() / orig_norm)
            X = X - (X @ Va) @ Va.T
            anchor_leak_after = float((X @ Va).norm().item() / (float(X.norm().item()) + 1e-12))

        # 2. Output-side protection of orthogonal active ports (Q_port | Q_calc | Q_code)
        port_leak_after = 0.0
        if U_protected_ports is not None and U_protected_ports.shape[0] == X.shape[0]:
            Qp, _ = torch.linalg.qr(U_protected_ports.float(), mode="reduced")  # [N, r_p]
            X = X - Qp @ (Qp.T @ X)
            port_leak_after = float((Qp.T @ X).norm().item() / (float(X.norm().item()) + 1e-12))

        # 3. Output-side wire-strength reinforcement along connected downstream wires U_strong
        wire_gain = 1.0
        if U_strong is not None and U_strong.shape[0] == X.shape[0] and wire_boost > 0.0:
            Qw, _ = torch.linalg.qr(U_strong.float(), mode="reduced")
            proj_w = Qw @ (Qw.T @ X)
            before_w = float(proj_w.norm().item())
            X = X + wire_boost * proj_w
            after_w = float((Qw @ (Qw.T @ X)).norm().item())
            wire_gain = (after_w / (before_w + 1e-12)) if before_w > 1e-9 else 1.0

        # 4. Trust-region Frobenius norm clamp
        final_norm = float(X.norm().item())
        if max_fro_norm is not None and final_norm > max_fro_norm > 0.0:
            X = X * (max_fro_norm / final_norm)
            final_norm = max_fro_norm

        # Signal Preservation Ratio (cosine between original and safe-projected delta)
        spr = float((X * dW.float()).sum().item() / ((final_norm + 1e-12) * orig_norm))
        return X.to(dW.dtype), {
            "orig_norm": round(orig_norm, 5),
            "final_norm": round(final_norm, 5),
            "signal_preservation_ratio": round(spr, 4),
            "anchor_leak_before": round(anchor_leak_before, 6),
            "anchor_leak_after": round(anchor_leak_after, 8),
            "port_leak_after": round(port_leak_after, 8),
            "wire_gain": round(wire_gain, 4),
        }


if __name__ == "__main__":
    bundle = os.path.join(os.environ['WSP_AI_ROOT'], 'wsp_tools/inkling2_strata_wsp_bundle.safetensors')
    tracer = SignalConnectionTracer(top_k_dirs=16)
    rep = tracer.trace_bundle(bundle)
    print(f"=== WSP SIGNAL & CONNECTION TRACE ({os.path.basename(bundle)}) ===")
    print(
        f"Modules: {rep['num_modules']} | Edges traced: {rep['num_edges_traced']} | Strong wires: {rep['strong_wires']} | Weak/orphan: {rep['weak_orphans']}"
    )
    print("Port manifold max cosine crosstalk:", rep["port_manifold_max_cosine"])
    print("\nTop 8 strongest connected signal wires:")
    for e in rep["top_connected_wires"][:8]:
        print(
            f"  [{e['status']:18s}] {e['edge_kind']:14s} | "
            f"{e['src_module'].replace('model.llm.', ''):36s} -> {e['dst_module'].replace('model.llm.', ''):36s} | "
            f"align={e['top_sv_alignment']:.3f} gain={e['signal_gain']:.3f} frag={e['fragility']:.2f}"
        )
