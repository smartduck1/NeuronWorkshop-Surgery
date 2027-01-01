#!/usr/bin/env python3
"""Adapter interference, joint port recalibration and before/after verification."""

if __name__ == "__main__" and __import__("sys").argv[1:2] == ["--chain"]:
    if __package__:
        from .wsp_live_surgery import dispatch
    else:
        from wsp_live_surgery import dispatch
    dispatch(None)
import argparse
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file, save_file

from wsp_factors import (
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
from wsp_signal_tracer import SignalConnectionTracer, _subspace_alignment
from wsp_surgery_doctor import inspect_adapter

WSP_DIR = os.path.dirname(os.path.abspath(__file__))


# Priority order when resolving destructive collisions on shared matrices:
# Highest priority first -> preserved 100%; lower priority projected orthogonal to conflicting directions!
DECONFLICT_PRIORITY = [
    "time_and_goal_alphaedit",  # exact 5-ch causal AlphaEdit keys
    "tool_use_v2",  # coding + tool-calling precision
    "l17_antispiral",  # anti-loop stability
    "attn_implant_v2",  # multi-head attention refinement
    "vis_deep_spatial",  # cross-modal spatial boost
]


class AdapterInterferenceAuditor:
    """Measures and resolves cross-adapter collisions across stacked surgical implants."""

    def audit_sources(self) -> Dict[str, Any]:
        from pack_strata_implants import SOURCES, load_pairs, map_hf_to_strata

        by_target: Dict[str, List[Tuple[str, torch.Tensor, torch.Tensor, tuple]]] = defaultdict(list)
        for tag, path, scale in SOURCES:
            pairs = load_pairs(path)
            for hf_mod, (A, B) in pairs.items():
                tname = map_hf_to_strata(hf_mod)
                Bs = (B.float() * scale).contiguous()
                Af = A.float().contiguous()
                dW = (Af.double(), Bs.double())
                by_target[tname].append((tag, Af, Bs, dW))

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
                        "DESTRUCTIVE_CONFLICT"
                        if fro_cos < -0.05
                        else (
                            "HIGH_OVERLAP" if max(in_max_cos, out_max_cos) > 0.35 else "LOW_OVERLAP"
                        )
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
            "shared_targets": sum(1 for v in by_target.values() if len(v) >= 2),
            "total_pairs_checked": len(collisions),
            "high_or_destructive": sum(1 for c in collisions if c["severity"] != "LOW_OVERLAP"),
            "collisions": collisions,
        }

    def build_deconflicted_bundle(
        self,
        base_bundle_path: str,
        out_path: str,
        protect_ports: bool = True,
    ) -> Dict[str, Any]:
        """Rebuild from the five local source adapters and recheck stored ports."""

        def basis(mat):
            u, sv, _ = torch.linalg.svd(mat.double(), full_matrices=False)
            return u[:, sv > sv[0] * 1e-7]

        base_sd = load_file(base_bundle_path)
        from pack_strata_implants import SOURCES, load_pairs, map_hf_to_strata

        by_target: Dict[str, List[Tuple[str, torch.Tensor, torch.Tensor]]] = defaultdict(list)
        for tag, path, scale in SOURCES:
            pairs = load_pairs(path)
            for hf_mod, (A, B) in pairs.items():
                tname = map_hf_to_strata(hf_mod)
                by_target[tname].append(
                    (tag, A.float().contiguous(), (B.float() * scale).contiguous())
                )

        prio = {t: i for i, t in enumerate(DECONFLICT_PRIORITY)}
        out_sd: Dict[str, torch.Tensor] = {k: v.clone() for k, v in base_sd.items()}
        deconflict_log = {}

        for tname, items in sorted(by_target.items()):
            items.sort(key=lambda x: prio.get(x[0], 99))
            if len(items) == 1:
                _, A0, B0 = items[0]
                out_sd[tname + ".lora_A"] = A0.to(torch.float32).contiguous()
                out_sd[tname + ".lora_B"] = B0.to(torch.float32).contiguous()
                continue

            # Gram-Schmidt orthogonalize each lower-priority adapter's input space A_k against all higher-priority A_prev!
            accepted_A: List[torch.Tensor] = []
            accepted_B: List[torch.Tensor] = []
            basis_Q: Optional[torch.Tensor] = None  # [K, r_cum] orthonormal columns
            overlap_before = 0.0
            overlap_after = 0.0

            for idx, (tag, A, B) in enumerate(items):
                if basis_Q is None:
                    accepted_A.append(A)
                    accepted_B.append(B)
                    basis_Q = basis(A.T)
                else:
                    # Measure pre-deconflict overlap
                    _, mc_b = _subspace_alignment(A.T, basis_Q)
                    overlap_before = max(overlap_before, mc_b)
                    # Project A rows strictly orthogonal to higher-priority input basis_Q:
                    # A_orth = A - (A @ Q) @ Q^T  -> exact zero interference on protected inputs!
                    A_orth = project(A.double(), basis_Q).float()
                    # Preserve clean Frobenius scale gently (avoid over-amplifying tiny residuals)
                    orig_rn = A.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    new_rn = A_orth.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    ratio = (orig_rn / new_rn).clamp(max=1.15)
                    A_orth = A_orth * ratio
                    _, mc_a = _subspace_alignment(A_orth.T, basis_Q)
                    overlap_after = max(overlap_after, mc_a)
                    accepted_A.append(A_orth)
                    accepted_B.append(B)
                    # Expand orthonormal basis_Q
                    basis_Q = basis(torch.cat([basis_Q, A_orth.T.double()], dim=1))

            A_cat = torch.cat(accepted_A, dim=0).to(torch.float32).contiguous()
            B_cat = torch.cat(accepted_B, dim=1).to(torch.float32).contiguous()
            out_sd[tname + ".lora_A"] = A_cat
            out_sd[tname + ".lora_B"] = B_cat
            deconflict_log[tname] = {
                "adapters": [x[0] for x in items],
                "max_input_overlap_before": round(overlap_before, 4),
                "max_input_overlap_after": round(overlap_after, 6),
                "rank": int(A_cat.shape[0]),
            }

        # Recalibrate [Q_port | Q_calc | Q_code] strictly orthogonal to ALL 2304-D LoRA subspaces!
        port_report = {}
        if protect_ports and all(k in out_sd for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code")):
            port_report = OrthogonalPortCalibrator.recalibrate_ports_zero_crosstalk(out_sd)

        with new_file(out_path) as tmp:
            save_file(
                out_sd,
                tmp,
                metadata={**metadata(base_bundle_path), "format": "strata_wsp_v3_deconflicted"},
            )
        return {
            "out_path": out_path,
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
        # Normalize first so rescaling one adapter cannot erase another span.
        L = torch.nn.functional.normalize(torch.cat(vectors, dim=1), dim=0)
        u, s, _ = torch.linalg.svd(L, full_matrices=False)
        k = int((s > s[0] * 1e-8).sum())
        if dim - k < width:
            raise ValueError(f"Ports need {width} free dimensions, found {dim - k}")
        v = u[:, :k]

        def overlap(x):
            return float((v.T @ x).abs().max()) if k else 0.0

        left, sv, right = torch.linalg.svd(project(old.T, v).T, full_matrices=False)
        if sv[-1] < 1e-8:
            raise ValueError("Port projection lost rank, cannot preserve channel identities")
        # Polar factor preserves orientation, unlike unconstrained QR sign choices.
        frame = left @ right
        chunks = frame.split([sd[key].size(1) for key in PORTS], dim=1)
        staged = {key: val.to(sd[key].dtype).contiguous() for key, val in zip(PORTS, chunks)}
        stored = port_matrix(staged)
        err, ct = orth_error(stored), overlap(stored)
        if max(err, ct) >= 1e-5:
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
            from wsp_live_surgery import paired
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
            if r.get("relative_drift", 0) > 1e-5
        }
        for k in doc["added"]:
            changed[k] = {"status": "added"}
        for k in doc["removed"]:
            changed[k] = {"status": "removed"}
        sd0, sd1 = load_file(before_path), load_file(after_path)
        keys = {key for sd in (sd0, sd1) for p in pairs(sd).values() for key in p}
        other = sorted(
            k
            for k in (sd0.keys() | sd1.keys()) - keys
            if k not in sd0
            or k not in sd1
            or sd0[k].dtype != sd1[k].dtype
            or not torch.equal(sd0[k], sd1[k])
        )
        post = t1["port_manifold_max_cosine"]
        ok = (
            doc["verdict"] == "PASS"
            and doc["port_ortho_err"] is not None
            and len(post) == 3
            and max(post.values()) < 1e-3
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


def main():
    ap = argparse.ArgumentParser(description="WSP Pro-Grade Weight Surgery Toolkit")
    ap.add_argument(
        "--bundle", default=os.path.join(WSP_DIR, "inkling2_strata_wsp_bundle.safetensors")
    )
    ap.add_argument(
        "--audit",
        action="store_true",
        help="Run full signal trace + weight sort + interference audit",
    )
    ap.add_argument(
        "--deconflict",
        default="",
        help="Write deconflicted + recalibrated bundle to this path",
    )
    ap.add_argument(
        "--verify-diff",
        nargs=2,
        metavar=("BEFORE", "AFTER"),
        help="Verify before/after surgical checkpoints",
    )
    ap.add_argument(
        "--fwsp-profile",
        action="store_true",
        help="Run Forward WSP Stage-1 static outlier profiling (rho/eta/sigma_max)",
    )
    ap.add_argument(
        "--fwsp-fuse",
        nargs=3,
        metavar=("CODING_BUNDLE", "REASONING_BUNDLE", "OUT_BUNDLE"),
        help="Fuse reasoning modes into coding bundle via FWSP Protected FisherGate",
    )
    args = ap.parse_args()

    if args.fwsp_profile:
        from wsp_fwsp import StaticLayerProfiler

        print("=== FORWARD WSP STAGE-1 STATIC OUTLIER PROFILE ===")
        print(json.dumps(StaticLayerProfiler.profile_lora_bundle(args.bundle), indent=2))
        return

    if args.fwsp_fuse:
        from wsp_fwsp import fwsp_fuse_reasoning_into_coding

        print("=== FORWARD WSP PROTECTED FISHERGATE FUSION ===")
        print(
            json.dumps(
                fwsp_fuse_reasoning_into_coding(
                    args.fwsp_fuse[0], args.fwsp_fuse[1], args.fwsp_fuse[2]
                ),
                indent=2,
            )
        )
        return

    if args.audit or (not args.deconflict and not args.verify_diff):
        print("=== 1. ADAPTER INTERFERENCE AUDIT ===")
        aud = AdapterInterferenceAuditor().audit_sources()
        print(
            f"Shared targets: {aud['shared_targets']} | Pairs checked: {aud['total_pairs_checked']} | High/Destructive: {aud['high_or_destructive']}"
        )
        for c in aud["collisions"]:
            print(
                f"  [{c['severity']:20s}] {c['target'].replace('model.llm.', ''):36s} | "
                f"{c['adapter_1']:18s} vs {c['adapter_2']:18s} | fro_cos={c['fro_cosine']:+.3f} "
                f"in_cos={c['input_max_cos']:.3f} out_cos={c['output_max_cos']:.3f}"
            )
        print("\n=== 2. WEIGHT CLASSIFICATION SUMMARY ===")
        from wsp_weight_classifier import WeightTypeClassifier

        clf = WeightTypeClassifier().classify_bundle(args.bundle)
        print("By Tier:", clf["counts_by_tier"])
        print("By Type:", clf["counts_by_type"])

    if args.deconflict:
        print(f"\n=== DECONFLICTING ADAPTERS + PORT CALIBRATION -> {args.deconflict} ===")
        res = AdapterInterferenceAuditor().build_deconflicted_bundle(
            args.bundle, args.deconflict, protect_ports=True
        )
        print(json.dumps(res, indent=2))
        diff = SurgeryDiffVerifier.verify_diff(args.bundle, args.deconflict)
        print("\n=== POST-FLIGHT SURGERY DIFF CERTIFICATE ===")
        print(json.dumps(diff, indent=2))

    if args.verify_diff:
        diff = SurgeryDiffVerifier.verify_diff(args.verify_diff[0], args.verify_diff[1])
        print(json.dumps(diff, indent=2))


if __name__ == "__main__":
    main()
