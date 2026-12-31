"""Compare packed arithmetic with a native bitsandbytes CPU runtime on randomly initialized layers.

Run with explicit torch, bitsandbytes and safetensors installations. The portable
decoder does not use bitsandbytes. No pre-existing model or network is needed.
"""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import bitsandbytes as bnb
from workshop_core.common import require
from workshop_core.history import undo, verify_bake

from tempfile import TemporaryDirectory
from safetensors.torch import save_file, load_file
import json
from workshop_core import Project
import numpy as np


def comparisons():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for q in ("nf4", "fp4"):
            for nested in (False, True):
                torch.manual_seed(555)
                with TemporaryDirectory() as d:
                    d = Path(d)
                    p = d / "sample"
                    p.mkdir()
                    m = (
                        bnb.nn.Linear4bit(
                            128,
                            256,
                            compress_statistics=nested,
                            quant_type=q,
                            compute_dtype=dtype,
                            bias=False,
                        )
                        .to(dtype)
                        .to("cpu")
                    )
                    x = torch.randn(10, 128, dtype=dtype)
                    state = {
                        k: v.contiguous().clone() for k, v in m.state_dict().items()
                    }
                    save_file(state, p / "model.safetensors")
                    (p / "config.json").write_text(
                        json.dumps(
                            {
                                "quantization_config": {
                                    "quant_method": "bitsandbytes",
                                    "load_in_4bit": True,
                                    "bnb_4bit_quant_type": q,
                                    "bnb_4bit_use_double_quant": nested,
                                }
                            }
                        )
                    )
                    j = Project(p, d / "history")
                    prior = j.read("weight")
                    ref = (
                        bnb.functional.dequantize_4bit(
                            state["weight"], m.weight.quant_state
                        )
                        .float()
                        .numpy()
                    )
                    err = np.abs(prior - ref).max()
                    mx, my = 178, 85
                    revision = j.stage(
                        {
                            "edits": [
                                {
                                    "op": "set",
                                    "slice": [mx, my],
                                    "target": "weight",
                                    "value": -0.15 if ref[mx, my] >= 0 else 0.15,
                                }
                            ],
                            "limits": {"collateral": 0, "erased": 0},
                        }
                    )
                    j.bake(revision, d / "finish", weights_only=True)
                    table = load_file(d / "finish" / "model" / "model.safetensors")
                    f = bnb.nn.Linear4bit(
                        128,
                        256,
                        compress_statistics=nested,
                        quant_type=q,
                        compute_dtype=dtype,
                        bias=False,
                    )
                    w = bnb.nn.Params4bit.from_prequantized(
                        data=table["weight"],
                        quantized_stats={
                            k: v for k, v in table.items() if k != "weight"
                        },
                        device="cpu",
                        module=f,
                    )
                    f.weight = w
                    after = (
                        bnb.functional.dequantize_4bit(w.data, w.quant_state)
                        .float()
                        .numpy()
                    )
                    comp = np.abs(after - j.read("weight", revision)).max()
                    require(
                        np.argwhere(after != ref).tolist() == [[mx, my]],
                        "Unexpected native edit coordinates",
                    )
                    diff = (f(x).float() - m(x).float()).abs()
                    require(
                        err == comp == 0.0, "The runtime decoded a different weight"
                    )
                    require(
                        torch.all(diff[:, mx] > 0).item()
                        and int((diff != 0).sum()) == len(x),
                        "An unexpected response changed",
                    )
                    verify_bake(d / "finish")
                    receipt = undo(d / "finish", d / "history", d / "back")
                    require(receipt["exact_files"], "Files did not recover")
                    yield dict(
                        type=str(dtype),
                        quantization=q,
                        compressed=nested,
                        native_mismatches=0,
                        output_changes=int((diff != 0).sum()),
                        max_change=float(diff.max()),
                        recovered=True,
                    )


if __name__ == "__main__":
    for record in comparisons():
        print(json.dumps(record), flush=True)
