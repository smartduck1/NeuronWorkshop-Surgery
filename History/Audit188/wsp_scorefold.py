"""Calibrate FP32 classifier probabilities by folding a positive scale into the head.

This edit should leave every top-1 decision alone. A real
consumer that checks confidence, score differences or beam costs can still change.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize_scalar
from onnx import numpy_helper as nh

from wsp_guardedit import (
    fingerprints,
    infer,
    load_bank,
    no_overlap,
    put_weights,
    validated,
)
from wsp_history import History, publish, write
from vision_inputs import read, digest, sha, check


def calibrated(raw, scale):
    check(0.5 <= scale <= 2.0, "inverse temperature out of range")
    m, w, b = validated(raw)
    with np.errstate(over="ignore"):
        weight = (w.astype("d") * scale).astype("f")
        bias = (b.astype("d") * scale).astype("f")
    check(np.isfinite(bias).all(), "invalid folded bias")
    graph, _, _ = validated(put_weights(raw, weight))
    name = graph.graph.node[-1].input[2]
    t = next(t for t in graph.graph.initializer if t.name == name)
    if t.HasField("raw_data"):
        t.raw_data = nh.from_array(bias).raw_data
    else:
        check(len(t.float_data) == bias.size, "bias encoding")
        t.float_data[:] = bias.tolist()
    result = graph.SerializeToString()
    _, a, c = validated(result)
    check(
        weight.tobytes() == a.tobytes() and bias.tobytes() == c.tobytes(),
        "calibration replay failure",
    )
    return result


def losses(z, y):
    lp = log_softmax(z, axis=1)
    ids = np.arange(len(y))
    d = np.exp(lp)
    d[ids, y] -= 1
    return np.stack((-lp[ids, y], np.sum(d * d, axis=1)), axis=1)


def measure(before, after, bank):
    a = losses(before, bank.y)
    b = losses(after, bank.y)
    check(np.isfinite(a).all() and np.isfinite(b).all(), "nonfinite score losses")
    older = before.argmax(1)
    newer = after.argmax(1)

    def summary(k):
        return dict(
            n=int(k.sum()),
            changed=int(np.count_nonzero(newer[k] != older[k])),
            correct_before=int(np.sum(older[k] == bank.y[k])),
            correct_after=int(np.sum(newer[k] == bank.y[k])),
            log_loss_before=float(np.mean(a[k, 0])),
            log_loss_after=float(np.mean(b[k, 0])),
            brier_before=float(np.mean(a[k, 1])),
            brier_after=float(np.mean(b[k, 1])),
            smaller_log_loss=int(np.count_nonzero(a[k, 0] > b[k, 0])),
            larger_log_loss=int(np.count_nonzero(a[k, 0] < b[k, 0])),
            pass_both=bool(
                np.all(np.mean(b[k], axis=0) < np.mean(a[k], axis=0))
                and np.array_equal(older[k], newer[k])
            ),
        )

    total = summary(np.ones(len(bank.y), bool))
    slices = np.asarray(bank.slices)
    total["slices"] = {s: summary(slices == s) for s in sorted(set(bank.slices))}
    total["passed"] = total["pass_both"] and all(
        x["pass_both"] for x in total["slices"].values()
    )
    return total


def interval(before, after, bank, seed=17201, draws=2000):
    # Resample source groups, preserving all examples that share a group.
    delta = losses(after, bank.y) - losses(before, bank.y)
    labels, keys = np.unique(np.asarray(bank.groups), return_inverse=True)
    n = len(labels)
    sizes = np.bincount(keys)
    sums = np.stack([np.bincount(keys, weights=d) for d in delta.T], axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for j in range(draws):
        take = rng.integers(n, size=n)
        samples.append(sums[take].sum(0) / sizes[take].sum())
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return dict(
        groups=n,
        draws=draws,
        seed=seed,
        after_minus_before_95=dict(
            log_loss=[float(lo[0]), float(hi[0])], brier=[float(lo[1]), float(hi[1])]
        ),
    )


def choose(z, bank, curve=None):
    base = losses(z, bank.y)

    def objective(a):
        return float(np.mean(losses(z * a, bank.y)[:, 0]))

    result = minimize_scalar(objective, bounds=(0.5, 2.0), method="bounded")
    check(result.success, "scalar search failed")
    # Shrink the global best toward identity. Each named slice must improve in
    # both proper scores. A conflicting slice blocks a global change.
    group = np.array(bank.slices)
    keys = sorted(set(bank.slices))
    masks = [group == k for k in keys]
    for strength in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
        scale = 1.0 + strength * (float(result.x) - 1.0)
        delta = losses(z * scale, bank.y) - base
        by_slice = {
            name: np.mean(delta[mask], axis=0).tolist()
            for name, mask in zip(keys, masks, strict=True)
        }
        conflicts = [
            name for name, values in by_slice.items() if max(values) >= -1.0e-10
        ]
        if curve is not None:
            curve.append(
                dict(scale=scale, changes_log_loss_brier=by_slice, blocked_by=conflicts)
            )
        if not conflicts:
            return scale
    return None


def programs():
    return dict(**fingerprints(), scorefold=digest(__file__))


def fit(model, guard, test, folder, threads=2):
    check(
        not folder.exists() and 0 < threads <= 128,
        "new directory and 1-128 threads required",
    )
    raw = model.read_bytes()
    _, w, _ = validated(raw)
    bank = load_bank(guard, len(w))
    holdout = digest(test)
    check(holdout != bank.file_sha, "reused guard")
    z = infer(raw, bank.x, threads)
    curve = []
    scale = choose(z, bank, curve)
    row = None
    if scale is not None:
        candidate = calibrated(raw, scale)
        new = infer(candidate, bank.x, threads)
        row = measure(z, new, bank)
        if not row["passed"]:
            scale = None
    check(sha(raw) == digest(model), "parent changed")
    folder.mkdir(parents=True, exist_ok=False)
    lock = dict(
        before=sha(raw),
        after=None,
        guard=bank.file_sha,
        blind=holdout,
        scale=scale,
        programs=programs(),
        threads=threads,
        measurement=row,
        curve=curve,
    )
    if scale is not None:
        write(folder / "keys.json", bank.keys())
        lock["separation"] = digest(folder / "keys.json")
        publish(folder / "candidate.onnx", candidate)
        lock["after"] = sha(candidate)
        vault = History(folder / "vault")
        vault.save("parent", raw, "Original scores")
        vault.save(
            "calibrated",
            candidate,
            "Fold inverse temperature into the head",
            ["parent"],
            dict(scale=scale),
        )
    write(folder / "lock.json", lock)
    return dict(
        scale=scale,
        lock=digest(folder / "lock.json"),
        status="frozen" if scale else "blocked",
    )


def audit(model, test, folder, out, lock=None):
    check(not out.exists(), "new output file required")
    key = digest(folder / "lock.json")
    if lock is not None:
        check(key == lock, "experiment lock changed")
    result = read(folder / "lock.json")
    check(result["scale"] is not None, "no qualified scale")
    check(
        result["programs"] == programs() and result["blind"] == digest(test),
        "code or holdout mismatch",
    )
    raw = model.read_bytes()
    check(result["before"] == sha(raw), "parent changed")
    after = calibrated(raw, result["scale"])
    check(
        sha(after) == digest(folder / "candidate.onnx") == result["after"],
        "candidate changed",
    )
    check(digest(folder / "keys.json") == result["separation"], "separation changed")
    _, w, _ = validated(raw)
    bank = load_bank(test, len(w))
    check(bank.file_sha == result["blind"], "holdout changed")
    no_overlap(read(folder / "keys.json"), bank.keys())
    a, b = [infer(v, bank.x, result["threads"]) for v in (raw, after)]
    report = measure(a, b, bank)
    report.update(
        lock=key,
        scale=result["scale"],
        bootstrap=interval(a, b, bank),
        scope="Top-1 and probability diagnostics only. Check downstream confidence consumers separately.",
    )
    write(out, report)
    return {
        k: report[k]
        for k in (
            "passed",
            "n",
            "changed",
            "log_loss_before",
            "log_loss_after",
            "brier_before",
            "brier_after",
        )
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="op", required=True)
    for verb in ("fit", "audit"):
        s = sub.add_parser(verb)
        s.add_argument("model", type=Path)
        s.add_argument("folder", type=Path)
        s.add_argument("--holdout", type=Path, required=True)
        if verb == "fit":
            s.add_argument("--guard", type=Path, required=True)
            s.add_argument("--threads", type=int, default=2)
        else:
            s.add_argument("--out", type=Path, required=True)
            s.add_argument("--lock")
    a = p.parse_args()
    if a.op == "fit":
        print(fit(a.model, a.guard, a.holdout, a.folder, a.threads))
    else:
        print(audit(a.model, a.holdout, a.folder, a.out, a.lock))


if __name__ == "__main__":
    main()
