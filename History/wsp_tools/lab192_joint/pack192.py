"""Produce an immutable single tensor store carrying both compute paths and the compiled topology."""

from common192 import *
from safetensors.torch import save_file, load_file
from safetensors import safe_open
import torch


def pack(host, fold, align, out):
    src = host / "model.safetensors"
    m = read(host / "experiment.json")
    integrity = read(fold / "sharing.json")
    need(
        not out.exists()
        and m["model"]
        == integrity["parent"]
        == read(align / "training.json")["parent"]
        == sha(src),
        "parent or branch mismatch",
    )
    need(
        sha(fold / "joint.safetensors") == integrity["weights"]
        and sha(fold / "program.json") == integrity["program"],
        "modified synthesis data",
    )
    w = load_file(fold / "joint.safetensors")
    w.update(load_file(align / "calibrated.safetensors"))
    need(
        not any(
            "char_embedder.weight" in x
            for x in read(fold / "program.json")["text"]["constant"]
        ),
        "retained character table",
    )
    # Lift the scalar masking sentinel into the operation plan. No non-finite model parameter.
    plan = read(fold / "program.json")
    flow = plan["flow"]
    special = "/vector_estimator/vector_field/main_blocks.3/attn/Constant_54_output_0"
    value = w.pop(flow["constant"].pop(special))
    need(value.ndim == 0 and torch.isneginf(value), "unexpected attention mask")
    count = 0
    for q in flow["steps"]:
        if special in q[2]:
            need(q[0] == "Where" and q[2][1] == special, "mask not used for attention")
            q[0] = "BlockAttention"
            q[2].pop(1)
            count += 1
    need(count == 4, "unexpected mask count")
    from machine192 import release

    flow["release"] = release(flow["steps"], flow["result"])
    need(all(torch.isfinite(v).all() for v in w.values()), "invalid tensors")
    out.mkdir()
    for p in host.iterdir():
        if p.name not in ["model.safetensors", "experiment.json"]:
            clone(p, out / p.name)
    clone(LAB / "donor/LICENSE", out / "LICENSE-Supertonic")
    with safe_open(src, framework="pt") as f:
        base = {k: f.get_tensor(k) for k in f.keys()}
        need(len(base) == 507 and not set(base) & set(w), "overlap")
        target = out / "model.safetensors"
        meta = dict(
            format="pt",
            parent=m["model"],
            version="192",
            graph=json.dumps(plan, separators=(",", ":")),
        )
        save_file({**base, **w}, target, metadata=meta)
        with safe_open(target, framework="pt") as joint:
            need(joint.metadata() == meta, "metadata")
            for k, t in {**base, **w}.items():
                need(torch.equal(joint.get_tensor(k), t), "changed " + k)
    manifest = dict(
        format="joint192",
        base=m["model"],
        model=sha(target),
        host_keys=len(base),
        speech_keys=len(w),
        extra=m["extra"],
        last_width=m["last_width"],
        linked_ops=len(integrity["stats"]),
        host_blocks=sorted({s["block"] for s in integrity["stats"]}),
        dependencies={
            p.name: sha(p) for p in out.iterdir() if p.name != "model.safetensors"
        },
    )
    write(out / "experiment.json", manifest)
    print("checked", len(base), len(w), target.stat().st_size, manifest["model"])


if __name__ == "__main__":
    pack(*(Path(x) for x in sys.argv[1:]))
