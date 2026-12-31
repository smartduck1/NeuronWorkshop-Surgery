"""Check three sets of decisions and all continuous probe scores after removing each observation."""

import json, argparse, statistics
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("primal", "direct", "delete", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    timings = {}
    records = {}
    cfg = None
    for tag in ("primal", "direct", "delete"):
        root = getattr(a, tag)
        run = json.loads((root / "timing.json").read_bytes())
        if cfg is None:
            cfg = run["config"]
        t = run["ns"]
        if cfg != run["config"] or run["mode"] != tag or len(t) != cfg["repeat"] or min(t) <= 0:
            raise ValueError("unmatched measurements")
        timings[tag] = t
        records[tag] = load_file(root / "predictions.safetensors")
    summary = {"timings": timings}
    for tag in ("primal", "direct"):
        v = timings[tag]
        z = timings["delete"]
        item = dict(
            median_speed=statistics.median(v) / statistics.median(z), conservative=min(v) / max(z)
        )
        for name in ("omitted", "views"):
            base = records["direct"][name]
            ref = records[tag][name]
            new = records["delete"][name]
            if not base.shape == ref.shape == new.shape or base.shape[0] != cfg["count"]:
                raise ValueError("shape mismatch")
            if not np.allclose(base, new, atol=1.0e-7, rtol=1.0e-7):
                raise ValueError("inconsistent direct refit")
            item[name] = dict(
                total=int(np.prod(ref.shape[:-1])),
                argmax_changes=int((ref.argmax(-1) != new.argmax(-1)).sum()),
                before_max=float(np.max(abs(ref - base))),
                after_max=float(np.max(abs(new - base))),
            )
        summary[tag] = item
        print(tag, item)
    with a.out.open("x") as f:
        json.dump(summary, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
