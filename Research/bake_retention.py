"""Write a separate experimental T5 checkpoint. Verify tensor identity after a full stock reload."""

import argparse
import tempfile
from pathlib import Path

import torch
from deep_data import NAMES, batches, model, real, text_for
from deep_fit import install, restore_delta
from prospective import build, grid
from study import ROOT, file_hash, read, store
from transformers import T5ForConditionalGeneration
from verdict import check


@torch.no_grad()
def bake(src, dest, stage="joint"):
    if dest.exists() or dest.is_relative_to(src.resolve()):
        raise FileExistsError("Use a new directory outside the source")
    e = ROOT / "evidence"
    p = e / "transform"
    tok, m, c = model(src)
    fit = read(p / "fit.json")
    install(m, restore_delta(e, fit["parent"]["weights"]))
    install(m, build(restore_delta(e, fit["change"]["weights"]), grid()["mix17"]))
    if stage in ("pair", "cycle"):
        install(m, restore_delta(e, read(p / "joint-policy.json")["weights"]))
    if stage == "cycle":
        install(m, restore_delta(e, read(p / "pair-policy.json")["weights"]))
    if stage == "packed":
        from bridge_replay import replace

        replace(m, e, read(p / "cycle-bridge.json")["weights"])
    elif stage != "cautious":
        install(m, restore_delta(e, read(p / f"{stage}-policy.json")["weights"]))
    items = list(
        enumerate(
            [
                "Shares rise after a merger",
                "The league champion wins again",
                "A new microchip enters production",
                "Nations sign a peace deal",
            ]
        )
    )
    data = next(batches(tok, text_for(items)))
    before = real(m, *data, c)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        snapshot = Path(tmp) / "checkpoint"
        m.save_pretrained(snapshot, safe_serialization=True)
        tok.save_pretrained(snapshot)
        clone = T5ForConditionalGeneration.from_pretrained(
            snapshot,
            local_files_only=True,
            use_safetensors=True,
            attn_implementation="eager",
        ).eval()
        reference = m.state_dict()
        saved = clone.state_dict()
        check(
            saved.keys() == reference.keys()
            and all(torch.equal(reference[k], v) for k, v in saved.items()),
            "Weight identity failure",
        )
        check(torch.equal(before, real(clone, *data, c)), "Reload mismatch")
        store(
            snapshot / "experiment.json",
            {
                "purpose": "experimental four-way headline classification only",
                "setting": stage,
                "classes": NAMES,
                "token_ids": c.tolist(),
                "prompt": text_for([(0, "{title}")])[0],
                "format": "first decoder step, argmax over the four columns only",
                "base": file_hash(src / "model.safetensors"),
                "files": {
                    z.name: file_hash(z) for z in snapshot.iterdir() if z.is_file()
                },
            },
        )
        if dest.exists():
            raise FileExistsError(dest)
        snapshot.rename(dest)
    print("Verified independent checkpoint", stage, len(saved), "tensors", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage",
        choices=["cautious", "guard", "expanded", "joint", "pair", "cycle", "packed"],
        default="joint",
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    bake(args.source.resolve(), args.output.resolve(), args.stage)
