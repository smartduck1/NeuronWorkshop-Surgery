"""Preview a local T5 edit on fixed prefixes. Optional independent beliefs give estimated changes in correctness."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch
from conserved import assess, distribution
from deep_data import NAMES, batches, text_for
from deep_fit import install, restore_delta
from depth_probes import apply, views
from edit_planner import tally
from prospective import build, grid, load
from safetensors.torch import load_file
from study import ROOT, file_hash, read, store
from transformer_cascade import TransformerCascade
from transformers import T5ForConditionalGeneration


def report(cap, change, belief=None):
    trace = []
    out = cap.preview(change, trace)
    a, b = (x.argmax(-1) for x in (cap.before, out))
    result = {
        "before": a.tolist(),
        "after": b.tolist(),
        "changes": int((a != b).sum()),
        "blocks": trace,
    }
    if belief is not None:
        before = a[:, -1].cpu().numpy()
        after = b[:, -1].cpu().numpy()
        if belief.shape != (len(before), out.shape[-1]):
            raise ValueError("Need a probability for every candidate in each batch row")
        ix, q = assess(belief, before, after)
        result["last_position"] = {
            **tally(before, after, belief),
            "rows": ix.tolist(),
            "neither_loss_gain": q.tolist(),
        }
        for k in ("gain", "loss", "net", "other"):
            result["last_position"][k] = float(result["last_position"][k])
    return result, out


@torch.no_grad()
def validate(m, change, batch, columns, out):
    test = deepcopy(m)
    install(test, change)
    ids, mask, prefix = batch
    actual = test(
        input_ids=ids, attention_mask=mask, decoder_input_ids=prefix, use_cache=False
    ).logits
    if columns is not None:
        actual = actual[:, :, columns]
    torch.testing.assert_close(actual, out, rtol=2e-5, atol=1e-4)
    if not torch.equal(actual.argmax(-1), out.argmax(-1)):
        raise ValueError("Changed argmax on stock execution")
    return {
        "max_absolute_error": float((actual - out).abs().max()),
        "choices_match": True,
    }


@torch.no_grad()
def run(a):
    torch.set_num_threads(3)
    if a.headline:
        if a.capture or a.delta:
            raise ValueError("Use headline mode separately")
        a.folder = ROOT / "evidence"
        a.t5 = a.model
        tok, m, c, d = load(a)
        batch = next(
            batches(tok, text_for(list(enumerate(a.headline))), len(a.headline))
        )
        change = build(d, grid()[a.plan])
        cap = TransformerCascade(m, *batch, c)
        settings = read(a.folder / "transform/search-policy.json")
        w = restore_delta(a.folder, settings["weights"])
        belief = distribution(apply(views(cap, batch[1]), w), settings["internal"])
        meta = {"classes": NAMES, "plan": a.plan, "scales": grid()[a.plan]}
    else:
        if not a.capture or not a.delta:
            raise ValueError("Provide both capture and delta files")
        m = T5ForConditionalGeneration.from_pretrained(
            a.model,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="eager",
            use_safetensors=True,
            dtype=torch.float32,
        ).eval()
        data = load_file(str(a.capture))
        if set(data) - {"ids", "mask", "prefix", "columns", "belief"}:
            raise ValueError("Unexpected capture fields")
        batch = tuple(data[k] for k in ("ids", "mask", "prefix"))
        c = data.get("columns")
        cap = TransformerCascade(m, *batch, c)
        change = load_file(str(a.delta))
        belief = data.get("belief")
        if belief is not None:
            belief = belief.double().numpy()
            if abs(belief.sum(1) - 1).max() > 1e-6:
                raise ValueError("Unnormalized evidence")
            belief = belief / belief.sum(1, keepdims=True)
        meta = {
            "columns": c.tolist() if c is not None else "full vocabulary",
            "capture": file_hash(a.capture),
            "delta": file_hash(a.delta),
        }
    result, out = report(cap, change, belief)
    packet = {**meta, **result}
    if a.output:
        store(a.output, packet)
    print(json.dumps(packet, indent=1), flush=True)
    if a.verify:
        verification = validate(m, change, batch, c, out)
        if a.output:
            store(
                a.output.with_suffix(".check.json"),
                {"forecast": file_hash(a.output), **verification},
            )
        print(json.dumps(verification))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("capture", type=Path, nargs="?")
    p.add_argument("delta", type=Path, nargs="?")
    p.add_argument("--headline", action="append")
    p.add_argument("--plan", choices=grid(), default="mask31")
    p.add_argument("--output", type=Path)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
