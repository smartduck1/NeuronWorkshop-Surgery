"""Fit an arbitrary dense donor operator into a second safetensors model. Inputs are paired activations, not unaligned weight indices."""

from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
import argparse, json, torch, numpy as np, os
from freeze import sha
from surgery import transplant, collapse, need


def tensor(file, name):
    with safe_open(file, framework="pt") as f:
        a = f.get_tensor(name)
        need(
            a.ndim == 2
            and a.is_floating_point()
            and a.numel() > 0
            and torch.isfinite(a).all(),
            "need finite dense floating-point matrix",
        )
        return a


def fit(donor, weight, pairs, *, limit=0.1, leak=0.001, ridge=0.01):
    need(0 < limit <= 1 and 0 <= leak <= 1, "invalid limits")

    def mat(k):
        a = torch.as_tensor(pairs[k], dtype=torch.float64)
        need(a.ndim == 2 and a.numel() > 0 and torch.isfinite(a).all(), k + " invalid")
        return a

    ids = pairs["source_ids"]
    host_ids = pairs["host_ids"]
    split = pairs["holdout"]
    x = mat("source")
    y = mat("host")
    guard = mat("protected")
    need(
        ids.shape == host_ids.shape == split.shape == (len(x),)
        and len(y) == len(x)
        and np.array_equal(ids, host_ids)
        and len(set(ids.tolist())) == len(x),
        "unpaired, duplicate or unsorted IDs",
    )
    need(
        np.isin(split, [0, 1]).all() and min(sum(split == 1), sum(split == 0)) >= 3,
        "need disjoint training and test rows",
    )
    tr = split == 0
    for data in [x, y]:
        rows = data.contiguous().numpy()
        need(
            set(map(bytes, rows[tr])).isdisjoint(map(bytes, rows[~tr])),
            "activation repeated across splits",
        )
    projection = mat("output_map")
    need(
        projection.shape == (len(weight), len(donor))
        and weight.shape[1] == y.shape[1] == guard.shape[1]
        and x.shape[1] == donor.shape[1],
        "wrong activation or output map dimensions",
    )
    mapped = projection @ donor.double()
    # Align the donor response minus the recipient's current response. Both sides share the same anchor projection.
    old = weight.double()
    z = torch.cat((x, y), 1)
    operator = torch.cat((mapped, -old), 1)
    raw = transplant(operator, z[tr], y[tr], guard, ridge=ridge)
    need(old.norm() > 0 and raw.norm() > 1e-12, "zero direction")
    step = min(1.0, float(limit * old.norm() / raw.norm()))
    candidate = (old + step * raw).to(weight.dtype)
    need(torch.isfinite(candidate).all(), "nonfinite stored edit")
    actual = candidate.double() - old
    ratio = float(actual.norm() / old.norm())
    leakage = float(
        (guard @ actual.T).norm(dim=1).max()
        / (guard @ old.T).norm(dim=1).mean().clamp_min(1e-10)
    )
    truth = x[~tr] @ mapped.T
    before = y[~tr] @ old.T
    after = y[~tr] @ candidate.double().T
    flags = collapse(truth.float(), after.float(), gain_max=5.0)
    a, b = [(t - truth).square().mean(1) for t in [before, after]]
    reasons = list(flags["flags"])
    if leakage > leak:
        reasons.append("protected output drift")
    if ratio > limit + 1e-7 or ratio == 0:
        reasons.append("stored norm")
    if b.mean() >= a.mean():
        reasons.append("no held-out gain")
    if (b > a + 1e-8).any():
        reasons.append("worse held-out case")
    return candidate, dict(
        accepted=not reasons,
        reasons=reasons,
        step=step,
        stored_ratio=ratio,
        guard_leak=leakage,
        base_mse=float(a.mean()),
        candidate_mse=float(b.mean()),
        held_out=len(a),
        gains=int((b < a).sum()),
        losses=int((b > a + 1e-8).sum()),
        health=flags,
    )


def apply(donor, key, host, target, pairs, out, **opts):
    need(not out.exists(), "choose a fresh experiment directory")
    origin = {
        k: sha(f) for k, f in [("donor", donor), ("host", host), ("pairs", pairs)]
    }
    with np.load(pairs, allow_pickle=False) as d:
        new, receipt = fit(tensor(donor, key), tensor(host, target), d, **opts)
    for name, f in [("donor", donor), ("host", host), ("pairs", pairs)]:
        need(sha(f) == origin[name], "changed " + name)
    receipt.update(inputs=origin, source=key, target=target, parameters=opts)
    out.mkdir(parents=True)
    if receipt["accepted"]:
        with safe_open(host, framework="pt") as f:
            weights = {k: (new if k == target else f.get_tensor(k)) for k in f.keys()}
            stage = out / ".verified.partial"
            save_file(weights, stage, metadata=f.metadata())
            with safe_open(stage, framework="pt") as check:
                need(
                    check.keys() == f.keys()
                    and all(
                        torch.equal(weights[k], check.get_tensor(k))
                        for k in check.keys()
                    ),
                    "incomplete export",
                )
            need(sha(host) == origin["host"], "changed host")
            os.link(stage, out / "model.safetensors")
            stage.unlink()
            receipt["result"] = sha(out / "model.safetensors")
    (out / "transfer.json").write_text(json.dumps(receipt, indent=1, allow_nan=False))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("donor", "key", "host", "target", "pairs", "out"):
        p.add_argument(name, type=str if name in ("key", "target") else Path)
    for k, x in [("limit", 0.1), ("leak", 0.001), ("ridge", 0.01)]:
        p.add_argument("--" + k, type=float, default=x)
    print(json.dumps(apply(**vars(p.parse_args())), indent=1))
