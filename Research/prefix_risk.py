"""Forecast new next-character wins and regressions using held-apart continuation counts."""

from __future__ import annotations

import numpy as np
from continuation_inputs import material
from deep_data import arguments
from deep_fit import digest, restore_delta
from risk import estimate, fit, grades
from safetensors.torch import load_file
from study import ROOT, SEEDS, file_hash, read, store
from verdict import check


def lookup(reference, prefixes, left, right):
    # Seven-bit symbols. Contexts are separated by eight nulls; windows never cross through to another text.
    raw = np.frombuffer(b"\0" * 8 + (b"\0" * 8).join(reference), dtype=np.uint8)
    if raw.max() > 127:
        raise ValueError("Expected folded bytes")
    if prefixes.ndim != 2 or prefixes.shape[1] < 8:
        raise ValueError("Need eight prior bytes")
    result = []
    window = raw.astype(np.uint64)
    for n in range(1, 9):
        window = window[1:] | (raw[:-n].astype(np.uint64) << (7 * n))
        if n not in (1, 2, 3, 4, 6, 8):
            continue
        bins = np.sort(window)
        code = np.zeros(len(left), dtype=np.uint64)
        for k in range(n):
            code |= prefixes[:, -1 - k].astype(np.uint64) << (7 * (k + 1))
        total = (
            np.searchsorted(bins, code + 128) - np.searchsorted(bins, code)
        ).astype(float)

        def count(letter, base=code, ordered=bins):
            q = base + letter.astype(np.uint64)
            return np.searchsorted(ordered, q + 1) - np.searchsorted(ordered, q)

        a, b = count(left), count(right)
        result.extend(
            [
                np.log1p(total),
                np.log1p(a),
                np.log1p(b),
                np.log((a + 0.25) / (b + 0.25)),
                a / (total + 2),
                b / (total + 2),
            ]
        )
        del bins
    return np.column_stack(result)


def extract(folder, k, x):
    entry = read(folder / f"transform/byte-{k}-inputs.json")
    check(entry["x"] == digest(x), "Different prefixes")
    parts = [restore_delta(folder, entry["records"][str(s)]) for s in SEEDS]
    d = {name: np.concatenate([v[name].numpy() for v in parts]) for name in parts[0]}
    d["x"] = x[d["pos"]].numpy()
    return d


def run(a):
    f = a.folder
    panels, reference = material(f)
    left = extract(f, "calibration", panels["calibration"][0])
    right = extract(f, "fresh", panels["fresh"][0])
    combined = {
        k: np.concatenate([left[k], right[k]])
        for k in ("x", "left", "right", "feature")
    }
    evidence = lookup(reference, combined["x"], combined["left"], combined["right"])
    old = combined["feature"]
    oldrule = read(ROOT / "evidence/forecast/risk.json")["joint"]
    original = estimate(oldrule, old)
    extended = np.column_stack([old, evidence])
    n = len(left["left"])
    prior = load_file(str(f / "transform/cache/calibration-actual.safetensors"))[
        "target"
    ].numpy()
    y = grades(left["left"], left["right"], prior[left["pos"]])
    rules = {"old": oldrule, "adapted": fit(old[:n], y), "prefix": fit(extended[:n], y)}
    config = f / "transform/byte-policy.json"
    store(
        config,
        {
            "rules": rules,
            "training": np.bincount(y, minlength=3).tolist(),
            "settings": {
                "primary": "prefix",
                "control": "old",
                "budget": 0.05,
                "minimum": 0.8,
            },
            "counts": [len(reference), len(panels["fresh"][0])],
            "sources": {
                k: file_hash(f / f"transform/byte-{k}-inputs.json") for k in panels
            },
        },
    )
    prob = {
        "old": original[n:],
        "adapted": estimate(rules["adapted"], old[n:]),
        "prefix": estimate(rules["prefix"], extended[n:]),
    }
    for k, v in prob.items():
        print(k, len(v), v.sum(0), flush=True)
    store(
        f / "transform/byte-forecast.json",
        {
            "lock": file_hash(config),
            "prefixes": digest(panels["fresh"][0]),
            "pos": right["pos"].tolist(),
            "old": right["left"].tolist(),
            "new": right["right"].tolist(),
            "prob": {k: v.tolist() for k, v in prob.items()},
        },
    )


if __name__ == "__main__":
    run(arguments(__doc__))
