"""Materialize an isolated BF16 Dory file. No replacement parameters, auxiliary inference networks or user data in the directory."""

from pilot import *
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

PREFIX = "backbone.layers.1.mixer."


def build(root, out, run):
    need(not out.exists(), "use a fresh output directory")
    winner = next(r for r in reversed(journal(run)) if r.get("checkpoint"))
    source = root / "copies/dory"
    baseline = source / "model.safetensors"
    parent = read(root / "copies/sources.json")["dory/model.safetensors"]["sha256"]
    need(sha(baseline) == parent, "baseline drift")
    receipt = read(run / "plan.json")
    need(
        all(
            sha(root / f) == h
            for f, h in receipt["files"].items()
            if not f.endswith(".py")
        ),
        "wrong training data",
    )
    parts = load_file(run / winner["checkpoint"]["file"])
    need(
        set(parts)
        == {
            "suv_gate",
            "suv_up",
            "up_proj.weight",
            "gate_proj.weight",
            "down_proj.weight",
        },
        "wrong extension",
    )
    out.mkdir(parents=True)
    width = 4 * winner["params"]["width"]
    shapes = {}
    with safe_open(baseline, framework="pt") as base:
        tensors = {}
        for k in base.keys():
            t = base.get_tensor(k)
            if k.startswith(PREFIX):
                field = k[len(PREFIX) :]
                dim = 1 if field == "down_proj.weight" else 0
                ext = parts[field].to(dtype=t.dtype)
                need(
                    ext.shape[dim] == width and torch.isfinite(ext).all(),
                    "wrong dimensions",
                )
                t = torch.cat((t, ext), dim)
                shapes[k] = list(t.shape)
            tensors[k] = t
        need(len(shapes) == 5, "incorrect physical layer")
        outpath = out / "model.safetensors"
        save_file(
            tensors,
            outpath,
            metadata={
                "format": "pt",
                "architecture": "Dory paired blocks with a wider first FFN",
                "parent": parent,
            },
        )
        with safe_open(outpath, framework="pt") as after:
            need(after.keys() == base.keys(), "key set changed")
            for k in tensors:
                need(torch.equal(after.get_tensor(k), tensors[k]), "changed bytes " + k)
    for file in source.iterdir():
        if file.name not in ("model.safetensors", "README.md", "explainability.md"):
            shutil.copyfile(file, out / file.name)
    immutable(
        out / "experiment.json",
        dict(
            checkpoint=winner["checkpoint"],
            parent=parent,
            model=sha(outpath),
            trained_at_step=winner["step"],
            extra=width,
            shapes=shapes,
            primary=winner["params"],
            version=1,
            keys=len(tensors),
        ),
    )
    print("stored", len(tensors), "tensors", shapes, flush=True)


if __name__ == "__main__":
    build(*[Path(arg) for arg in sys.argv[1:]])
