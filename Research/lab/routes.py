"""Repack every revision separately. Count real reads for fresh calibrated layouts."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from bench import execute
from branchflow import Pack, Stream, order_for
from precision import MIX, pack, unpack
from retention import attempt


@torch.no_grad()
def probe(model, data):
    # Training-only samples. Each split is read in sequence with a cold application cache.
    calibration = torch.cat([data[k][::101][:640, 1:-1] for k in ("old", "new")])
    h = model.hidden(calibration).numpy()
    order = order_for(h, 8)
    prior = (h[:, order] != 0).reshape(len(h), -1, 8).any(2).mean(0, dtype=np.float32)
    result = {}
    with TemporaryDirectory() as tmp:
        rows = model.b.weight.detach().numpy().T
        pp = Pack.write(Path(tmp) / "rows", rows, order, group=8)
        for side in ("old", "new"):
            x = data[side + "_test"][:384, 1:-1]
            hidden = model.hidden(x)
            full = model.b(hidden)
            reconstructed = []
            with Stream(pp, keep=8, prior=prior) as stream:
                for step in hidden.numpy():
                    ids, weights = stream.gather(step)
                    y = torch.from_numpy(step[ids]) @ torch.from_numpy(weights)
                    reconstructed.append(y + model.b.bias)
                c = stream.counters
                trial = torch.stack(reconstructed)
                if not torch.allclose(full, trial, atol=0.0001, rtol=0.0001):
                    raise ValueError("Reconstruction changed logits outside tolerance")
                result[side] = {
                    "channels": len(rows),
                    "rows_active": c["active"],
                    "rows_total": hidden.numel(),
                    "pages_touched": c["needed"],
                    "pages_total": pp.pages * len(x),
                    "read_bytes": pp.page_bytes * c["late"],
                    "calls": len(x),
                    "changed_choices": int((trial.argmax(1) != full.argmax(1)).sum()),
                    "peak_gather": stream.peak_gather,
                    "max_logit_delta": float((trial - full).abs().max()),
                }
    return result


def run(base, data, seed):
    record, widened = attempt(
        base, data, seed, "split", False, 3, return_candidate=True
    )
    return {
        "original": probe(base, data),
        "mixed_dequantized": probe(unpack(pack(base, MIX)), data),
        "grown": probe(widened, data),
        "chosen_step": record["chosen_step"],
        "test": record["test"],
    }


if __name__ == "__main__":
    execute("routes", run)
