"""Forecast weight changes to two ordinary PyTorch linear layers from a SafeTensors capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from cascade_preview import Cascade, Change
from safetensors.torch import load_file, save_file


def layer(data, name):
    w = data[name + ".weight"]
    b = data.get(name + ".bias")
    if w.ndim != 2 or not w.is_floating_point() or not torch.isfinite(w).all():
        raise ValueError("Invalid layer weight")
    if b is not None and (
        b.shape != (len(w),) or not b.is_floating_point() or not torch.isfinite(b).all()
    ):
        raise ValueError("Invalid bias")
    m = torch.nn.Linear(w.shape[1], w.shape[0], bias=b is not None, dtype=torch.float64)
    with torch.no_grad():
        m.weight.copy_(w)
        if b is not None:
            m.bias.copy_(b)
    return m.eval()


def example(folder):
    folder.mkdir(parents=True, exist_ok=False)
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 2.0]])
    save_file(
        {
            "x": x,
            "in.weight": torch.eye(2),
            "out.weight": torch.eye(2),
            "y": torch.tensor([0, 1, 1, 1]),
        },
        str(folder / "capture.safetensors"),
    )
    plans = {
        "gentle": [["out", 1, 1, 0.2]],
        "costly": [["in", 0, 0, -2.0], ["out", 1, -1, 0.1]],
        "cancel": [["out", 1, 1, -0.1], ["out", 1, 1, 0.1]],
    }
    (folder / "patches.json").write_text(json.dumps(plans, indent=2), encoding="utf8")
    return folder / "capture.safetensors", folder / "patches.json"


@torch.no_grad()
def audit(path, plans, activation="relu"):
    data = load_file(str(path), device="cpu")
    ctx = Cascade(data["x"].double(), layer(data, "in"), layer(data, "out"), activation)
    proposals = json.loads(Path(plans).read_text(encoding="utf8"))
    if not isinstance(proposals, dict) or not proposals:
        raise ValueError("Expected a non-empty named patch list")
    results = {}
    for name, patch in proposals.items():
        edits = [Change(*e) for e in patch]
        row = ctx.inspect(edits, data.get("y"))
        out = ctx.preview(edits)
        if out.shape[1] > 1:
            top = out.topk(2, dim=1).values
            row["near_ties"] = (
                ((top[:, 0] - top[:, 1]) < 1e-6).nonzero().flatten().tolist()
            )
        row.pop("after")
        results[name] = row
    return {"labelled": "y" in data, "positions": len(ctx.x), "forecasts": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path, nargs="?")
    p.add_argument("edits", type=Path, nargs="?")
    p.add_argument("--example", type=Path)
    p.add_argument("--activation", choices=["relu", "gelu", "silu"], default="relu")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.example:
        if args.capture or args.edits:
            p.error("Use --example by itself")
        args.capture, args.edits = example(args.example)
    if not args.capture or not args.edits:
        p.error("Supply a capture and edits, or --example NEW_DIRECTORY")
    out = json.dumps(audit(args.capture, args.edits, args.activation), indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8") as f:
            f.write(out + "\n")
    else:
        print(out)


if __name__ == "__main__":
    main()
