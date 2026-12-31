"""Inspect LoRA subspace alignment and protected projection strength."""

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .wsp_factors import pairs, thin_svd

# Exact Inkling-2-Mini 3x Looped Core causal topology
INKLING2_TOPOLOGY = {
    "prelude": list(range(0, 6)),
    "core": list(range(6, 18)),
    "coda": list(range(18, 24)),
    "num_passes": 3,
    "block_size": 6,
    "loopback_edge": (
        17,
        6,
    ),  # end of Pass p feeds back into L6..17 message controllers on Pass p+1!
}


@dataclass
class WireTraceEdge:
    src_module: str
    dst_module: str
    edge_kind: (
        str  # "sequential", "loopback", "controller_gate", "attn_internal", "readout"
    )
    signal_gain: float  # ||W_dst @ U_src||_F / ||U_src||_F (or subspace overlap cosine)
    top_sv_alignment: (
        float  # max cosine between top-k output dirs of src and top-k input dirs of dst
    )
    effective_rank: float
    fragility: (
        float  # 0..1 (higher = load-bearing bottleneck; avoid destructive edits!)
    )
    status: str
    composed_frobenius: float = 0.0
    output_gain: float = 0.0
    energy_fraction: float = 0.0
    isotropic_ratio: Optional[float] = None


def _effective_rank(S: torch.Tensor) -> float:
    if not S.numel() or S.max()<=0:
        return 0.0
    s2 = (S.double()/S.max()) ** 2
    tot = float(s2.sum().item())
    p = (s2 / tot).clamp(min=1e-18)
    ent = float(-(p * torch.log(p)).sum().item())
    return math.exp(ent)


def _subspace_alignment(
    U_src: torch.Tensor, V_dst: torch.Tensor
) -> Tuple[float, float]:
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
    from .backbones import LAYER_RE
    m = LAYER_RE.search(name)
    return int(m.group(1)) if m else None


class SignalConnectionTracer:
    """Estimate compatibility of singular directions. Confirm actual causality by intervention."""

    def __init__(self, top_k_dirs: int = 16, *, links=()):
        if type(top_k_dirs) is not int or top_k_dirs<=0:
            raise ValueError("A positive number of directions is required")
        self.links=set()
        for start,end in links:
            if type(start) is not int or type(end) is not int or min(start,end)<0:
                raise ValueError("Invalid connection indices")
            self.links.add((start,end))
        self.top_k_dirs = top_k_dirs

    # ------------------------------------------------------------------
    # Mode A: Trace across a surgical `.safetensors` bundle (local RTX 5000, 0 VRAM!)
    # ------------------------------------------------------------------
    def trace_bundle(self, bundle_path: str, *, module_links=None, ports=None) -> Dict[str, Any]:
        """Measure subspace overlaps. Pass named edges to override layer-order heuristics."""
        from .wsp_factors import PORTS,read_scales
        from workshop_core.transmission import coupling
        if ports is None:ports=PORTS
        sd = load_file(bundle_path)
        lora_bases = pairs(sd)
        if not lora_bases:
            raise ValueError("No supported LoRA pairs to trace")

        # Compute exact SVD factorizations (U_out, S, V_in) of every surgical delta dW = B @ A
        scales=read_scales(bundle_path,lora_bases)
        nodes: Dict[str, Dict[str, Any]] = {}
        for name, (ka, kb) in lora_bases.items():
            A, B = sd[ka], sd[kb]
            if not (torch.isfinite(A).all() and torch.isfinite(B).all()):
                raise ValueError("Nonfinite adapter "+name)
            U, S, Vh = thin_svd(A, B.double()*scales[name])
            keep = min(self.top_k_dirs, int((S > S[0] * 1e-8).sum()))
            erank = _effective_rank(S)
            fro = float(S.norm().item())
            top1_dom = float((S[0]/fro).square().item()) if fro else 0.0
            nodes[name] = {
                "layer": _extract_layer_idx(name),
                "shape": [int(B.shape[0]), int(A.shape[1])],
                "rank": int(A.shape[0]),
                "eff_rank": round(erank, 2),
                "fro_norm": fro,
                "scale": scales[name],
                "_energy": (U.numpy(),S.numpy(),Vh.numpy()),
                "top1_dominance": round(top1_dom, 4),
                "U_out": U[:, :keep],  # [N, keep]
                "V_in": Vh[:keep, :].T,  # [K, keep]
                "S": S[:keep],
            }

        explicit=None
        if module_links is not None:
            explicit=set()
            for x,y in module_links:
                if (x not in nodes or y not in nodes or nodes[x]["shape"][0]!=nodes[y]["shape"][1]
                   or (x,y)in explicit):
                    raise ValueError("Unknown, repeated or incompatible signal connection")
                explicit.add((x,y))
        # A matched subspace is a hypothesis. Confirm it with a causal intervention.
        edges: List[WireTraceEdge] = []
        node_names = list(nodes.keys())
        for s_name in node_names:
            sn = nodes[s_name]
            sL = sn["layer"]
            s_out_dim = sn["shape"][0]
            for d_name in node_names:
                if explicit is not None and (s_name,d_name) not in explicit:
                    continue
                if explicit is None and s_name == d_name:
                    continue
                dn = nodes[d_name]
                dL = dn["layer"]
                d_in_dim = dn["shape"][1]
                if s_out_dim != d_in_dim:
                    continue
                # Hypothesize a path using only the supplied model topology.
                edge_kind = None
                if explicit is not None:
                    edge_kind="declared"
                elif sL is not None and dL is not None:
                    if (
                        sL == dL
                        and (".wq_du" in s_name or ".gate_attn" in s_name)
                        and ".wo_ud" in d_name
                    ):
                        edge_kind = "attn_internal"
                    elif sL < dL:
                        edge_kind = "sequential"
                    elif (sL,dL) in self.links:
                        # An explicitly requested return edge.
                        edge_kind = "loopback"
                if edge_kind is None:
                    continue

                transfer, max_cos = _subspace_alignment(sn["U_out"], dn["V_in"])
                # Compare the complete, scaled product with its low-dimensional subspace estimate.
                writer=sn["_energy"]
                reader=dn["_energy"]
                power=coupling(writer[0],writer[1],reader[2],reader[1])
                frag = min(1.0, 0.5 * max_cos + 0.5 * sn["top1_dominance"])
                if power["energy_fraction"]<0.0001:
                    status="WEAK_ORPHAN"
                elif frag > 0.72 and transfer > 0.25:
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
                        **power,
                    )
                )

        # Check cross-talk against orthogonal port manifolds (Q_port, Q_calc, Q_code)!
        port_crosstalk: Dict[str, Dict[str, float]] = {}
        for pname in ports:
            if pname not in sd:
                continue
            Q = sd[pname].float()
            if Q.ndim!=2 or min(Q.shape)<1 or not torch.isfinite(Q).all():
                raise ValueError("Invalid port space")
            hits = {}
            for name, nd in nodes.items():
                if nd["shape"][0] == Q.shape[0]:
                    _, mc = _subspace_alignment(nd["U_out"], Q)
                    hits[name] = mc
                if nd["shape"][1] == Q.shape[0]:
                    _, mc = _subspace_alignment(nd["V_in"], Q)
                    hits[name] = max(hits.get(name, 0.0), mc)
            port_crosstalk[pname] = hits

        edges.sort(key=lambda e: (e.composed_frobenius,e.energy_fraction,e.top_sv_alignment), reverse=True)
        strong = [e for e in edges if e.status in ("STRONG_WIRE", "FRAGILE_BOTTLENECK")]
        weak = [e for e in edges if e.status == "WEAK_ORPHAN"]

        return {
            "bundle": str(bundle_path),
            "interpretation": "Scaled two-factor products in isolation. Actual routes need a full model intervention.",
            "num_modules": len(nodes),
            "topology": "explicit named edges" if explicit is not None else ("ordered layers with explicit links" if self.links else "ordered layer hypothesis")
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
                k: {kk: vv for kk, vv in v.items() if kk not in ("U_out", "V_in", "S", "_energy")}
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
        target_layers: Optional[Sequence[int]] = None,
        anchor_hidden: Optional[Dict[int, torch.Tensor]] = None,
        *, include_vision=True, blocks=None,
    ) -> Dict[str, Any]:
        """Extract connected downstream reader Grams, strong output subspaces, and anchor nullspaces."""
        lin_by_layer: Dict[int, Dict[str, nn.Linear]] = defaultdict(dict)
        for name, mod in model.named_modules():
            if (not include_vision and "vision" in name.lower()) or not isinstance(mod, nn.Linear):
                continue
            if mod.weight.is_meta or not mod.weight.is_floating_point():continue
            L = _extract_layer_idx(name) if blocks is None else blocks.get(name)
            if L is not None:
                lin_by_layer[L][name] = mod

        plan: Dict[str, Any] = {"layers": {}}
        for L in (sorted(lin_by_layer) if target_layers is None else target_layers):
            # Forward adjacency and caller-provided recurrence.
            reader_layers = [L + 1] if (L + 1) in lin_by_layer else []
            reader_layers.extend(dst for source,dst in sorted(self.links)
                               if source==L and dst in lin_by_layer and dst not in reader_layers)

            reader_mats = []
            for rL in reader_layers:
                for rname, rmod in lin_by_layer[rL].items():
                    if any(
                        t in rname
                        for t in (
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "gate_proj",
                            "down_weight","query","key","value","qkv","to_q","to_k","to_v","fc1","intermediate.dense",
                        )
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
                    valid=int((evals>evals.max()*1e-6).sum().item())
                    idx = torch.argsort(evals, descending=True)[:min(valid,self.top_k_dirs * 2)]
                    U_strong = evecs[:, idx].contiguous()  # [D, 2*k]

            V_anchor = None
            if anchor_hidden and L in anchor_hidden:
                H = anchor_hidden[L].detach().float().cpu()
                if H.ndim<2 or not H.numel() or not torch.isfinite(H).all():
                    raise ValueError("Expected finite anchor rows")
                _, s, Vh = torch.linalg.svd(H.reshape(-1,H.shape[-1]), full_matrices=False)
                V_anchor = Vh[: min(32,int((s>s.max()*1e-6).sum())), :].contiguous()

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
        """Protect measured directions, strengthen only the free component, then report stored leakage."""
        if dW.ndim!=2 or not dW.numel() or not dW.is_floating_point() or not torch.isfinite(dW).all():
            raise ValueError("Supply a finite floating matrix")
        if not math.isfinite(wire_boost) or wire_boost<0 or (max_fro_norm is not None and
                (not math.isfinite(max_fro_norm) or max_fro_norm<0)):
            raise ValueError("Invalid gain or norm cap")
        X=dW.detach().to(torch.float32)
        old=X
        orig=float(old.norm())
        def basis(v,n):
            if v is None:return X.new_empty(n,0)
            if v.ndim!=2 or v.shape[0]!=n or not torch.isfinite(v).all():
                raise ValueError("Invalid basis shape or values")
            if not v.numel():return X.new_empty(n,0)
            matrix=v.detach().to(X)
            u,s,_=torch.linalg.svd(matrix,full_matrices=False)
            return u[:,s>s.max()*max(matrix.shape)*torch.finfo(s.dtype).eps]
        va=basis(V_anchor.T if V_anchor is not None else None,X.shape[1])
        qp=basis(U_protected_ports,X.shape[0])
        qw=basis(U_strong,X.shape[0])
        X=X-(X@va)@va.T
        X=X-qp@(qp.T@X)
        before=float((qw.T@X).norm())
        # Boosting a non-orthogonal reader can reintroduce a protected output.
        X=X+wire_boost*(qw@(qw.T@X))
        X=X-qp@(qp.T@X)
        X=X-(X@va)@va.T
        if qp.shape[1]==len(X) or va.shape[1]==X.shape[1]:
            X=torch.zeros_like(X)
        if max_fro_norm is not None:
            X=X*min(1.,max_fro_norm/max(1e-30,float(X.norm())))
            for _ in range(3):
                size=float(X.to(dW.dtype).float().norm())
                if size<=max_fro_norm:break
                X=X*(max_fro_norm/size*max(0.,1-torch.finfo(dW.dtype).eps))
        stored=X.to(dW.dtype)
        X=stored.float()
        final=float(X.norm())
        if not math.isfinite(final) or (max_fro_norm is not None and final>max_fro_norm):
            raise ValueError("The storage dtype cannot satisfy the norm limit")
        return stored,dict(orig_norm=orig,final_norm=final,
            signal_preservation_ratio=float((old*X).sum())/max(orig*final,1e-30),
            anchor_leak_before=float((old@va).norm())/max(orig,1e-30),
            anchor_leak_after=float((X@va).norm())/max(final,1e-30),
            port_leak_after=float((qp.T@X).norm())/max(final,1e-30),
            wire_gain=float((qw.T@X).norm())/before if before>1e-9 else 1.)
