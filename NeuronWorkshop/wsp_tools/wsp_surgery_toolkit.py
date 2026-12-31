"""Diagnose overlapping adapter subspaces and compare matched answer panels."""

from __future__ import annotations
from safetensors.torch import save_file as _write_fresh


import json
from .pack_strata_implants import collect
from .wsp_factors import parse_scales
from workshop_core.common import require,number

from typing import Any, Dict, List, Optional, Tuple

import torch

from safetensors.torch import load_file

from .wsp_factors import (
    PORTS,
    inner,
    metadata,
    new_file,
    norm,
    orth_error,
    pairs,
    port_matrix,
    project,
)

from .wsp_signal_tracer import SignalConnectionTracer, _subspace_alignment

from .wsp_surgery_doctor import inspect_adapter



class AdapterInterferenceAuditor:
    """Measures and resolves cross-adapter collisions across stacked surgical implants."""

    def __init__(self,sources=(),*,names=None,priority=None,min_retained=.01):
        """Choose named adapter files and a priority order for resolving their overlap.

        Pass (label, path, gain) entries. Names map original modules to
        destination modules. The first adapter is preserved by default.
        """
        self.sources=list(sources)
        self.names=names
        labels=[t[0]for t in self.sources]
        self.priority=labels if priority is None else list(priority)
        require(len(set(self.priority))==len(self.priority)and set(self.priority)<=set(labels),
                "Priority names must be distinct source labels")
        require(0<number(min_retained)<=1,"Set a positive retention floor")
        self.floor=min_retained

    def audit_sources(self) -> Dict[str, Any]:
        """Measure directional and principal-angle overlap. Confirm effects with model observations."""
        groups=collect(self.sources,names=self.names)
        by_target={name:[(tag,a,b,(a.double(),b.double()))for tag,a,b in items]
                      for name,items in groups.items()}
        collisions = []
        for tname, items in sorted(by_target.items()):
            if len(items) < 2:
                continue
            for i in range(len(items)):
                for j in range(i + 1, len(items)):
                    t1, A1, B1, dW1 = items[i]
                    t2, A2, B2, dW2 = items[j]
                    n1 = norm(dW1) + 1e-12
                    n2 = norm(dW2) + 1e-12
                    fro_cos = inner(dW1, dW2) / (n1 * n2)
                    _, in_max_cos = _subspace_alignment(A1.T, A2.T)
                    _, out_max_cos = _subspace_alignment(B1, B2)
                    severity = (
                        "OPPOSING_DIRECTIONS"
                        if fro_cos < -0.05
                        else "HIGH_OVERLAP"
                        if max(in_max_cos, out_max_cos) > 0.35
                        else "LOW_OVERLAP"
                    )
                    collisions.append(
                        {
                            "target": tname,
                            "adapter_1": t1,
                            "adapter_2": t2,
                            "fro_cosine": round(fro_cos, 4),
                            "input_max_cos": round(in_max_cos, 4),
                            "output_max_cos": round(out_max_cos, 4),
                            "severity": severity,
                        }
                    )
        return {
            "shared_targets": sum((1 for v in by_target.values() if len(v) >= 2)),
            "total_pairs_checked": len(collisions),
            "high_or_destructive": sum((1 for c in collisions if c["severity"] != "LOW_OVERLAP")),
            "collisions": collisions,
        }

    def build_deconflicted_bundle(
        self, base_bundle_path: Optional[str], out_path: str, protect_ports: bool = True
    ) -> Dict[str, Any]:
        """Build from explicit sources. Pass None as the base for a fresh additive bundle."""

        def basis(mat):
            u, sv, _ = torch.linalg.svd(mat.double(), full_matrices=False)
            return u[:, sv > sv[0] * 1e-07]

        from .wsp_factors import digest
        token = None if base_bundle_path is None else digest(base_bundle_path)
        base_sd={}if base_bundle_path is None else load_file(str(base_bundle_path))
        meta={}if base_bundle_path is None else metadata(base_bundle_path)
        require(base_bundle_path is None or digest(base_bundle_path)==token,"Changed base bundle")
        existing=pairs(base_sd)
        scales=parse_scales(meta.get("wsp_scales"),existing)
        by_target=collect(self.sources,names=self.names)
        prio={t:i for i,t in enumerate(self.priority)}
        out_sd={k:v.clone()for k,v in base_sd.items()}
        for name in by_target:
            if name in existing:
                a,b=existing[name]
                _,aa,bb=by_target[name][0]
                require(out_sd[a].shape[1]==aa.shape[1]and out_sd[b].shape[0]==bb.shape[0],
                        "Adapter replacement dimensions disagree")
                del out_sd[a],out_sd[b]
            scales[name]=1.
        deconflict_log = {}
        for tname, items in sorted(by_target.items()):
            items.sort(key=lambda x: prio.get(x[0], len(prio)))
            if len(items) == 1:
                _, A0, B0 = items[0]
                out_sd[tname + ".lora_A"] = A0.to(torch.float32).contiguous()
                out_sd[tname + ".lora_B"] = B0.to(torch.float32).contiguous()
                continue
            accepted_A: List[torch.Tensor] = []
            accepted_B: List[torch.Tensor] = []
            basis_Q: Optional[torch.Tensor] = None
            retained={items[0][0]:1.}
            overlap_before = 0.0
            overlap_after = 0.0
            for idx, (tag, A, B) in enumerate(items):
                if basis_Q is None:
                    accepted_A.append(A)
                    accepted_B.append(B)
                    basis_Q = basis(A.T)
                else:
                    _, mc_b = _subspace_alignment(A.T, basis_Q)
                    overlap_before = max(overlap_before, mc_b)
                    A_orth = project(A.double(), basis_Q).float()
                    orig_rn = A.norm(dim=-1, keepdim=True).clamp(min=1e-08)
                    new_rn = A_orth.norm(dim=-1, keepdim=True).clamp(min=1e-08)
                    ratio = (orig_rn / new_rn).clamp(max=1.15)
                    A_orth = A_orth * ratio
                    fraction=norm((A_orth.double(),B.double()))/norm((A.double(),B.double()))
                    require(fraction>=self.floor,
                            f"Projection would discard {tag} on {tname}. Choose another target or keep an explicit sum.")
                    retained[tag]=fraction
                    _, mc_a = _subspace_alignment(A_orth.T, basis_Q)
                    overlap_after = max(overlap_after, mc_a)
                    accepted_A.append(A_orth)
                    accepted_B.append(B)
                    basis_Q = basis(torch.cat([basis_Q, A_orth.T.double()], dim=1))
            A_cat = torch.cat(accepted_A, dim=0).to(torch.float32).contiguous()
            B_cat = torch.cat(accepted_B, dim=1).to(torch.float32).contiguous()
            out_sd[tname + ".lora_A"] = A_cat
            out_sd[tname + ".lora_B"] = B_cat
            deconflict_log[tname] = {
                "adapters": [x[0] for x in items],
                "retained_norm_ratio":retained,
                "max_input_overlap_before": round(overlap_before, 4),
                "max_input_overlap_after": round(overlap_after, 6),
                "rank": int(A_cat.shape[0]),
            }
        port_report = {}
        if protect_ports and all((k in out_sd for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code"))):
            port_report = OrthogonalPortCalibrator.recalibrate_ports_zero_crosstalk(out_sd)
        with new_file(out_path) as tmp:
            _write_fresh(
                out_sd,
                tmp,
                metadata={**meta,"format":"workshop.orthogonal.v1","wsp_scales":json.dumps(scales,sort_keys=True)},
            )
            restored=load_file(tmp)
            require(set(restored)==set(out_sd) and all(torch.equal(t,restored[k])for k,t in out_sd.items()),"Stored bundle changed")
            require(set(pairs(restored))==set(scales),"Incomplete stored scales")
        return {
            "out_path": str(out_path),
            "deconflicted_targets": deconflict_log,
            "port_calibration": port_report,
        }


class OrthogonalPortCalibrator:
    """Nearest joint orthonormal frame in the complement of the LoRA factors."""

    @staticmethod
    @torch.no_grad()
    def recalibrate_ports_zero_crosstalk(sd):
        old = port_matrix(sd)
        dim, width = old.shape
        vectors = []
        for a, b in pairs(sd).values():
            for mat in (sd[a].T, sd[b]):
                if mat.size(0) == dim:
                    vectors.append(mat.double())
        if not vectors:
            return {"status": "no_lora_vecs"}
        L = torch.nn.functional.normalize(torch.cat(vectors, dim=1), dim=0)
        u, s, _ = torch.linalg.svd(L, full_matrices=False)
        k = int((s > s[0] * 1e-08).sum())
        if dim - k < width:
            raise ValueError(f"Ports need {width} free dimensions, found {dim - k}")
        v = u[:, :k]

        def overlap(x):
            return float((v.T @ x).abs().max()) if k else 0.0

        left, sv, right = torch.linalg.svd(project(old.T, v).T, full_matrices=False)
        if sv[-1] < 1e-08:
            raise ValueError("Port projection lost rank, cannot preserve channel identities")
        frame = left @ right
        chunks = frame.split([sd[key].size(1) for key in PORTS], dim=1)
        staged = {key: val.to(sd[key].dtype).contiguous() for key, val in zip(PORTS, chunks)}
        stored = port_matrix(staged)
        err, ct = (orth_error(stored), overlap(stored))
        if max(err, ct) >= 1e-05:
            raise ValueError("Stored precision cannot satisfy port constraints")
        sd.update(staged)
        return dict(
            lora_subspace_dim=k,
            free_nullspace_dim=dim - k,
            max_crosstalk_before=overlap(old),
            max_crosstalk_after=ct,
            port_ortho_err=err,
            frame_movement=float((stored - old).norm()),
        )


class SurgeryDiffVerifier:
    @staticmethod
    def verify_answers(parent, proposal, *, references=(), require_gain=True):
        """Evaluate two or more paired passes per model, including alternate correct answers."""
        if __package__:
            from .wsp_live_surgery import paired
        else:
            from .wsp_live_surgery import paired
        return paired(parent, proposal, references, require_gain=require_gain)

    @staticmethod
    def verify_diff(before_path, after_path):
        doc = inspect_adapter(after_path, base_path=before_path)
        if doc["verdict"] == "FAIL":
            raise ValueError("Invalid comparison: " + str(doc["warnings"]))
        tracer = SignalConnectionTracer()
        t0, t1 = (tracer.trace_bundle(p) for p in (before_path, after_path))
        changed = {
            k: dict(rel_drift=r["relative_drift"], cosine_sim=r["cosine"])
            for k, r in doc["modules"].items()
            if r.get("relative_drift", 0) > 1e-05
        }
        for k in doc["added"]:
            changed[k] = {"status": "added"}
        for k in doc["removed"]:
            changed[k] = {"status": "removed"}
        sd0, sd1 = (load_file(before_path), load_file(after_path))
        keys = {key for sd in (sd0, sd1) for p in pairs(sd).values() for key in p}
        other = sorted(
            (
                k
                for k in (sd0.keys() | sd1.keys()) - keys
                if k not in sd0
                or k not in sd1
                or sd0[k].dtype != sd1[k].dtype
                or (not torch.equal(sd0[k], sd1[k]))
            )
        )
        post = t1["port_manifold_max_cosine"]
        ok = (
            doc["verdict"] == "PASS"
            and doc["port_ortho_err"] is not None
            and (len(post) == 3)
            and (max(post.values()) < 0.001)
        )
        return dict(
            before=str(before_path),
            after=str(after_path),
            certificate="PASS_SAFE" if ok else "WARN_REVIEW",
            scope="Numerical checks only. Model quality untested.",
            modules_modified=len(changed),
            modified_details=changed,
            other_changed=other,
            warnings=doc["warnings"],
            max_rel_drift=max(
                (r.get("relative_drift", 0.0) for r in doc["modules"].values()), default=0.0
            ),
            port_ortho_err=doc["port_ortho_err"],
            port_crosstalk_before=t0["port_manifold_max_cosine"],
            port_crosstalk_after=post,
            strong_wires_before=t0["strong_wires"],
            strong_wires_after=t1["strong_wires"],
        )
