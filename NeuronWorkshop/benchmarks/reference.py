"""Independent float64 checks for a saved benchmark run.

Use NumPy's compact SVD on the original design. No toolbox solver or normal
equations enter these references. Decisions near zero are counted explicitly.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from solver_call import make_data


class Oracle:
    """Reference operators derived from the singular triplets of the raw design."""

    def __init__(self, x, ridge):
        u, s, v = np.linalg.svd(x, full_matrices=False)
        self.x = x
        self.s = s
        self.r = ridge
        self.u = u
        self.v = v
        self.coef = (v.T * (s / (s * s + ridge))) @ u.T
        self.response = (u * (s * s / (s * s + ridge))) @ u.T

    def fit(self, y):
        return self.coef @ y

    def inverse(self, b):
        return (
            b
            - self.v.T
            @ (
                (self.s**2 / (self.s**2 + self.r)).reshape((-1,) + (1,) * (b.ndim - 1))
                * (self.v @ b)
            )
        ) / self.r


def oracle(data):
    x, p, y, w, views, t = [q.numpy().astype(np.float64) for q in data]
    y = y.astype(int)
    labels = np.eye(4)[y]
    outputs = {}
    for name, ridge in (("anchor", 0.05), ("constrained", 0.1)):
        s = Oracle(p, len(p) * ridge * max((p * p).mean(), 1e-10))
        if name == "anchor":
            v = views[0]
            quiet = v * (np.all(p == 0, axis=0))
            a = quiet if np.linalg.norm(quiet) >= 0.25 * np.linalg.norm(v) else s.inverse(v)
            z = a / (a @ v)
        else:
            d = s.inverse(views.T)
            z = d @ np.linalg.solve(views @ d, np.eye(8, 4))
        outputs[name] = {"z": z, "drive": np.vstack([views, p]) @ z}
    joined = np.vstack([x, p])
    s = Oracle(joined, 0.20)
    directions = s.fit(np.vstack([labels - labels.mean(0), np.zeros_like(labels)])).T
    # The reference sampling scheme uses equally many guards and task rows.
    options = [
        (1.0, 0.0),
        (0.75, 0.5),
        (1.0, 0.5),
        (0.75, 1.0),
        (1.0, 1.0),
        (0.5, 1.5),
        (0.75, 1.5),
        (1.0, 2.0),
        (0.5, 2.0),
        (0.25, 2.0),
    ]
    library = np.stack([a * w + b * np.median(np.abs(x @ w.T)) * directions for a, b in options])
    outputs["library"] = {
        "z": library,
        "drive": np.vstack([x, p, views]) @ library.transpose(0, 2, 1),
    }
    s = Oracle(x, 0.005)
    before = labels[:, :3]
    move = (2 * (y % 2) - 1)[:, None]
    target = np.roll(labels, 1, axis=1)[:, :3]
    q = s.fit(np.column_stack([before, move, np.ones(len(x))]))

    def products(a):
        values = a @ q
        u = 0.03 * values[:, None, :]
        pieces = []
        for sign in [1.0, -1.0]:
            g = (a @ t + sign * 4 * values)[:, :, None]
            pieces.append(((g / (1 + np.exp(-np.clip(g, -700, 700)))) * u).reshape(len(a), -1))
        return np.hstack([pieces[0] - pieces[1], pieces[0] + pieces[1]])

    fit = Oracle(products(x), 0.004 * 0.03**2).fit(target)
    outputs["forecast"] = {"q": q, "z": products(np.vstack([x, views, p])) @ fit}
    # Compute each iterative update directly from the high precision SVD.
    s = Oracle(np.vstack([x, 0.9 * p]), 0.007)
    # A negative panel's weight multiplies both design row and target.
    goal = np.concatenate([labels * 55.0 - 35.0, np.full_like(labels, -25.0 * 0.9)])
    weights = s.fit(goal)
    for _ in range(48):
        deficit = np.maximum(np.sign(goal) * (goal - s.x @ weights), 0)
        weights += s.fit(np.sign(goal) * deficit)
    outputs["classify"] = {"z": weights.T}
    s = Oracle(joined, 0.12)
    g = w.T.copy()
    for _ in range(48):
        g -= s.fit(np.vstack([np.zeros_like(labels), np.maximum(p @ g + 32.0, 0.0)]))
    outputs["refit"] = {"z": g.T}
    s = Oracle(x, 0.20)
    z = w.copy()
    for row in z:
        for _ in range(128):
            v = p @ row
            j = v.argmax()
            if v[j] <= -0.95:
                break
            direction = s.inverse(p[j])
            row -= (v[j] + 1.1) * direction / (p[j] @ direction)
    outputs["quiet"] = {"z": z}
    for name in ["classify", "refit", "quiet"]:
        outputs[name]["drive"] = np.vstack([x, p, views]) @ outputs[name]["z"].T
    for name, o in outputs.items():
        if name == "library":
            o["observed"] = o["drive"].argmax(-1)
        elif name == "forecast":
            o["observed"] = o["z"][: len(x)].argmax(1)
        elif name not in ("anchor", "constrained"):
            o["observed"] = (o["drive"] > 0).astype(int)
    return outputs


def score(value, reference, d, n):
    result = {}
    for key, target in reference.items():
        x = value[key]
        if key == "observed":
            result[key] = dict(changes=int((x != target).sum()), total=x.size)
            continue
        err = x.astype(np.float64) - target
        norm = max(np.linalg.norm(target), 1e-15)
        result[key] = dict(
            relative=float(np.linalg.norm(err) / norm), absolute=float(np.max(abs(err)))
        )
    return result


def main():
    from compare import load
    import torch
    from safetensors.numpy import load_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    a, x = load(args.reference)
    b, y = load(args.candidate)
    if (
        a["seed"] != b["seed"]
        or a["real"] != b["real"]
        or a["real"] != bool(args.input)
        or x.keys() != y.keys()
    ):
        raise ValueError("inconsistent settings")
    args.seed = a["seed"]
    out = []
    import hashlib

    for d, n in sorted(set(k[1:] for k in x)):
        v = make_data(torch, args, d, n)
        key = hashlib.sha256(b"".join(z.numpy().tobytes() for z in v)).hexdigest()
        gold = oracle(v)
        for name in gold:
            idx = (name, d, n)
            if idx not in x:
                continue
            if x[idx]["input"] != key or y[idx]["input"] != key:
                raise ValueError("different data")
            row = dict(method=name, d=d, n=n)
            for side, path, table in [("before", args.reference, x), ("after", args.candidate, y)]:
                if "error" in table[idx]:
                    row[side] = None
                    continue
                value = load_file(path / f"{name}_{d}_{n}.safetensors")
                row[side] = score(value, gold[name], d, n)
            out.append(row)
            print(
                name,
                d,
                n,
                *[
                    None
                    if not row[k]
                    else (
                        "%.2g" % row[k]["z"]["relative"],
                        row[k].get("observed", {}).get("changes"),
                    )
                    for k in ("before", "after")
                ],
                flush=True,
            )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(out, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    main()
