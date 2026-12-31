"""Exercise a real MLX quantizer, native reload and exact recovery on new weights.

Run with a Python environment that includes NumPy and a working mlx package.
The bundled runtimes do not install MLX. No weights or network access needed.
"""

from pathlib import Path
import argparse
import json
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from workshop_core import Project
from workshop_core.common import publish_dir, require
from workshop_core.history import undo, verify_bake


def exercise(path, bits, *, seed=8388):
    import mlx.core as mx

    cfg = dict(group_size=64, bits=bits, mode="affine")
    rng = np.random.default_rng(seed)
    weights = mx.array(rng.normal(size=(32, 128)).astype("<f4"))
    probe = mx.array(rng.normal(size=(7, 128)).astype("<f4"))
    arrays = mx.quantize(weights, **cfg)
    names = ("layer.weight", "layer.scales", "layer.biases")

    def reload(root):
        saved = mx.load(str(root / "model.safetensors"))
        packed = [saved[n] for n in names]
        numeric = mx.dequantize(*packed, **cfg)
        y = mx.quantized_matmul(probe, *packed, transpose=True, **cfg)
        return np.array(numeric), np.array(y)

    with publish_dir(path) as d:
        base = d / "base"
        base.mkdir()
        mx.save_safetensors(str(base / "model.safetensors"), dict(zip(names, arrays)))
        (base / "config.json").write_text(
            json.dumps({"quantization": cfg}), encoding="utf8"
        )
        project = Project(base, d / "history")
        before, y0 = reload(base)
        a = project.read(names[0])
        np.testing.assert_allclose(a, before, atol=1.0e-6, rtol=3.0e-6)
        i, j = 14, 74
        scale = abs(float(np.array(arrays[1])[i, j // 64]))
        target = float(a[i, j]) + (-scale if a[i, j] >= a[i, 64:].mean() else scale)
        rev = project.stage(
            {
                "edits": [dict(op="set", target=names[0], slice=[i, j], value=target)],
                "limits": {"erased": 0, "collateral": 0},
            }
        )
        project.bake(rev, d / "result", weights_only=True)
        verify_bake(d / "result")
        after, y1 = reload(d / "result/model")
        np.testing.assert_allclose(
            project.read(names[0], rev), after, atol=1.0e-6, rtol=3.0e-6
        )
        require(
            np.argwhere(before != after).tolist() == [[i, j]],
            "Unintended physical update",
        )
        predicted = np.asarray(probe) @ (after - before).T
        require(np.any(y0 != y1), "No native response to the change")
        np.testing.assert_allclose(y1 - y0, predicted, atol=4e-5, rtol=1e-4)
        result = undo(d / "result", d / "history", d / "restored")
        restored, yr = reload(d / "restored/model")
        require(
            result["exact_files"]
            and np.array_equal(before, restored)
            and np.array_equal(yr, y0),
            "File or output recovery failed",
        )
        row = dict(
            bits=bits,
            revision=rev,
            native_changes=int(np.sum(y0 != y1)),
            input_count=len(y0),
            max_difference=float(np.max(np.abs(y1 - y0 - predicted))),
            recovered=True,
        )
        (d / "run.json").write_text(json.dumps(row), encoding="utf8")
        return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    for width in (2, 3, 4, 5, 6, 8):
        print(json.dumps(exercise(args.output / str(width), width)), flush=True)
