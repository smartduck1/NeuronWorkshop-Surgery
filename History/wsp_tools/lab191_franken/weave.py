"""Make a fresh combined file after the final language gate passes simulation."""

from pathlib import Path
from safetensors.torch import load_file, save_file
from safetensors import safe_open
from freeze import sha
import sys, torch, json, shutil


def weave(src, branch, out):
    exp = json.loads((src / "experiment.json").read_bytes())
    report = json.loads((branch / "through.json").read_bytes())
    if (
        exp.get("last_width")
        or sha(src / "model.safetensors") != exp["model"]
        or report["parent"] != exp["model"]
        or sha(branch / "last.safetensors") != report["last"]
    ):
        raise ValueError("mismatched experiment")
    out.mkdir(parents=True)
    ext = load_file(branch / "last.safetensors")
    pref = "backbone.layers.71.mixer."
    with safe_open(src / "model.safetensors", framework="pt") as f:
        result = {}
        for k in f.keys():
            a = f.get_tensor(k)
            if k.startswith(pref):
                v = ext.pop(k[len(pref) :])
                dim = 1 if k.endswith("down_proj.weight") else 0
                if v.shape[dim] != 20 or not torch.isfinite(v).all():
                    raise ValueError("unexpected shape")
                a = torch.cat((a, v.bfloat16()), dim)
                exp["shapes"][k] = list(a.shape)
            result[k] = a
        if ext or len(exp["shapes"]) != 10:
            raise ValueError("missing or extra slices")
        save_file(
            result,
            out / "model.safetensors",
            metadata={"format": "pt", "parent": exp["model"]},
        )
        with safe_open(out / "model.safetensors", framework="pt") as g:
            if f.keys() != g.keys() or any(
                not torch.equal(g.get_tensor(k), v) for k, v in result.items()
            ):
                raise ValueError("serialization mismatch")
    for p in src.iterdir():
        if p.name not in ["experiment.json", "model.safetensors"]:
            shutil.copyfile(p, out / p.name)
    exp.update(
        first_model=exp["model"],
        model=sha(out / "model.safetensors"),
        last_width=20,
        route=report["trials"][report["winner"]],
        last=report["last"],
    )
    (out / "experiment.json").write_text(json.dumps(exp, indent=1))
    print("verified", exp["model"])


if __name__ == "__main__":
    weave(*(Path(k) for k in sys.argv[1:]))
