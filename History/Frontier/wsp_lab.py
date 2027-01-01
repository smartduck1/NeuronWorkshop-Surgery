"""Local experiments for the Antigravity WSP toolkit. Run without arguments for help."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from wsp_factors import digest, new_file
from wsp_fwsp import ProtectedFisherGate, RecursiveRidgePatcher
from wsp_precision import build_coda, mixing_table, refine_c7
from wsp_surgery_doctor import inspect_adapter


def dump(path, data):
    with new_file(path) as tmp:
        Path(tmp).write_text(
            json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8"
        )


def paths(root):
    q = root / "q4_surgery_ledger"
    i = root / "local_surgery_ledger"
    return dict(
        base=q / "q4_c3_asym_omega.safetensors",
        loop=q / "q4_c7_blend_v1_40_rec_15.safetensors",
        ports=q / "qwen4_wsp_bundle_v2_learned_wm_ak.safetensors",
        ink=i / "c12d_c9c_learned_wm.safetensors",
        inkbase=i / "c9c_v3_blackwell_s025.safetensors",
        v1=root / "q4_cloud_out/qwen4_wsp_v1_lora.safetensors",
        rec=root / "q4_cloud_out_rec_dpo/qwen4_recursive_coda_dpo_v1.safetensors",
    )


@torch.inference_mode()
def fit(path, out, rank, ridge):
    """Create an additive sidecar only when validation beats zero and constraints pass."""
    sd = load_file(path)
    required = {"X", "Y_delta", "X_val", "Y_val", "protect"}
    if not required.issubset(sd):
        raise ValueError("Missing keys: " + str(sorted(required - sd.keys())))
    x, y, xv, yv, guard = [sd[k].double() for k in ("X", "Y_delta", "X_val", "Y_val", "protect")]
    if any(
        t.ndim != 2 or min(t.shape) < 1 or not torch.isfinite(t).all() for t in (x, y, xv, yv, guard)
    ):
        raise ValueError("Expected finite, nonempty 2D inputs")
    if xv.size(1) != x.size(1) or yv.shape != (xv.size(0), y.size(1)):
        raise ValueError("Validation dimensions do not match")
    if not yv.norm():
        raise ValueError("Validation deltas are all zero")
    # Detect exact row overlap. Users also need to hold out semantic duplicates.
    seen = {row.numpy().tobytes() for row in x}
    if any(row.numpy().tobytes() in seen for row in xv):
        raise ValueError("Training and validation sets share activation rows")
    gate = ProtectedFisherGate(x.size(1), energy_keep=1.0)
    info = gate.fit_from_rows(guard)
    editor = RecursiveRidgePatcher(x.size(1), y.size(1), ridge_lambda=ridge, gamma=1.0)
    editor.observe(x, y, weights=sd.get("weights"))
    a, b, stats = editor.solve_patch(gate, max_rank=rank)

    def measure(t, u):
        return float(((t @ a.double().T) @ b.double().T - u).square().mean().sqrt())

    base = float(yv.square().mean().sqrt())
    val = measure(xv, yv)
    report = dict(
        protected=info,
        solver=stats,
        train_rmse=measure(x, y),
        validation_rmse=val,
        baseline_rmse=base,
        validation_gain=1 - val / base,
        source_sha256=digest(path),
    )
    ok = val < base and stats["fisher_leakage"] < 1e-5
    report["gate"] = "PASS" if ok else "REJECT"
    if ok:
        with new_file(out / "delta.safetensors") as temp:
            save_file(
                {"delta.lora_A": a, "delta.lora_B": b},
                temp,
                metadata=dict(format="wsp-additive-v1", source_sha256=report["source_sha256"]),
            )
        editor.save_state(out / "stats.safetensors")
    dump(out / "fit.json", report)
    return report


def report(out, data):
    page = Path(__file__).with_name("wsp_report.html").read_text(encoding="utf8")
    text = json.dumps(data, allow_nan=False).replace("<", "\\u003c")
    with new_file(out / "index.html") as temp:
        Path(temp).write_text(page.replace("/*REPORT_DATA*/null", text), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent, help="wsp_tools folder"
    )
    parser.add_argument("--out", type=Path, help="Fresh run folder. Defaults to wsp_runs/TIMESTAMP.")
    cmds = parser.add_subparsers(dest="command", required=True)
    scan = cmds.add_parser("scan", help="Audit the local champions and open a mix preview")
    scan.add_argument("--open", action="store_true", help="Open the local HTML report")
    scan.add_argument(
        "--refine", action="store_true", help="Also write an experimental precision-corrected C7 copy"
    )
    cmds.add_parser("refine", help="Correct stored C7 reserve overlap in a fresh copy")
    mix = cmds.add_parser("blend", help="Build an experimental C3 + two-source coda candidate")
    mix.add_argument("--v1", type=float, default=0.4)
    mix.add_argument("--rec", type=float, default=0.15)
    mix.add_argument("--slots", type=int, default=16, choices=range(1, 33))
    trainer = cmds.add_parser(
        "fit", help="Protected reduced-rank edit from real activation and target batches"
    )
    trainer.add_argument("batch", type=Path)
    trainer.add_argument("--rank", type=int, default=8)
    trainer.add_argument("--ridge", type=float, default=0.01)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    files = paths(args.root)
    out = args.out or args.root / "wsp_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(exist_ok=False, parents=True)
    print("Run folder", out.resolve(), flush=True)
    if args.command == "fit":
        res = fit(args.batch, out, args.rank, args.ridge)
        print(json.dumps(res, indent=2))
        if res["gate"] != "PASS":
            raise SystemExit(2)
        return
    start = time.perf_counter()
    required = {"refine": ["loop", "ports"], "blend": ["base", "ports", "v1", "rec"]}.get(
        args.command, list(files)
    )
    results = dict(
        inputs={k: dict(file=files[k].name, sha256=digest(files[k])) for k in required},
        run=args.command,
    )
    dest = out / "candidate.safetensors"
    if args.command == "blend":
        results["build"] = build_coda(
            files["base"],
            files["v1"],
            files["rec"],
            files["ports"],
            dest,
            args.v1,
            args.rec,
            args.slots,
        )
        print(json.dumps(results["build"], indent=2))
    if args.command == "refine" or (args.command == "scan" and args.refine):
        results["precision"] = refine_c7(files["loop"], files["ports"], dest)
        print(json.dumps({k: v for k, v in results["precision"].items() if k != "layers"}, indent=2))
    if dest.exists():
        results["candidate_sha256"] = digest(dest)
    if args.command == "scan":
        results["qwen"] = inspect_adapter(files["loop"], files["base"], files["ports"])
        results["inkling"] = inspect_adapter(files["ink"], files["inkbase"])
        results["mix"] = mixing_table(files["v1"], files["rec"])
        for key in ("qwen", "inkling"):
            doc = results[key]
            print(key, doc["verdict"], doc["compared"], "pairs", *doc["warnings"])
    results["elapsed_s"] = round(time.perf_counter() - start, 3)
    dump(out / "audit.json", results)
    if args.command == "scan":
        report(out, results)
        if args.open:
            os.startfile((out / "index.html").resolve())
        if any(results[key]["verdict"] == "FAIL" for key in ("qwen", "inkling")):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
