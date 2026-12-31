"""Calibrate FP32 classifier probabilities by folding a positive scale into the head."""
from __future__ import annotations
import numpy as np
from scipy.special import log_softmax
from scipy.optimize import minimize_scalar
from onnx import numpy_helper as nh
from workshop_lab.vision.guardedit import put_weights
from workshop_lab.vision.guardedit import validated
from workshop_lab.vision.vision_inputs import check

def calibrated(raw, scale):
    check(0.5 <= scale <= 2.0, 'inverse temperature out of range')
    m, w, b = validated(raw)
    with np.errstate(over='ignore'):
        weight = (w.astype('d') * scale).astype('f')
        bias = (b.astype('d') * scale).astype('f')
    check(np.isfinite(bias).all(), 'invalid folded bias')
    graph, _, _ = validated(put_weights(raw, weight))
    name = graph.graph.node[-1].input[2]
    t = next((t for t in graph.graph.initializer if t.name == name))
    if t.HasField('raw_data'):
        t.raw_data = nh.from_array(bias).raw_data
    else:
        check(len(t.float_data) == bias.size, 'bias encoding')
        t.float_data[:] = bias.tolist()
    result = graph.SerializeToString()
    _, a, c = validated(result)
    check(weight.tobytes() == a.tobytes() and bias.tobytes() == c.tobytes(), 'calibration replay failure')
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
    check(np.isfinite(a).all() and np.isfinite(b).all(), 'nonfinite score losses')
    older = before.argmax(1)
    newer = after.argmax(1)

    def summary(k):
        return dict(n=int(k.sum()), changed=int(np.count_nonzero(newer[k] != older[k])), correct_before=int(np.sum(older[k] == bank.y[k])), correct_after=int(np.sum(newer[k] == bank.y[k])), log_loss_before=float(np.mean(a[k, 0])), log_loss_after=float(np.mean(b[k, 0])), brier_before=float(np.mean(a[k, 1])), brier_after=float(np.mean(b[k, 1])), smaller_log_loss=int(np.count_nonzero(a[k, 0] > b[k, 0])), larger_log_loss=int(np.count_nonzero(a[k, 0] < b[k, 0])), pass_both=bool(np.all(np.mean(b[k], axis=0) < np.mean(a[k], axis=0)) and np.array_equal(older[k], newer[k])))
    total = summary(np.ones(len(bank.y), bool))
    slices = np.asarray(bank.slices)
    total['slices'] = {s: summary(slices == s) for s in sorted(set(bank.slices))}
    total['passed'] = total['pass_both'] and all((x['pass_both'] for x in total['slices'].values()))
    return total

def interval(before, after, bank, seed=17201, draws=2000):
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
    return dict(groups=n, draws=draws, seed=seed, after_minus_before_95=dict(log_loss=[float(lo[0]), float(hi[0])], brier=[float(lo[1]), float(hi[1])]))

def choose(z, bank, curve=None):
    base = losses(z, bank.y)

    def objective(a):
        return float(np.mean(losses(z * a, bank.y)[:, 0]))
    result = minimize_scalar(objective, bounds=(0.5, 2.0), method='bounded')
    check(result.success, 'scalar search failed')
    group = np.array(bank.slices)
    keys = sorted(set(bank.slices))
    masks = [group == k for k in keys]
    for strength in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0625):
        scale = 1.0 + strength * (float(result.x) - 1.0)
        delta = losses(z * scale, bank.y) - base
        by_slice = {name: np.mean(delta[mask], axis=0).tolist() for name, mask in zip(keys, masks, strict=True)}
        conflicts = [name for name, values in by_slice.items() if max(values) >= -1e-10]
        if curve is not None:
            curve.append(dict(scale=scale, changes_log_loss_brier=by_slice, blocked_by=conflicts))
        if not conflicts:
            return scale
    return None

__all__ = ['calibrated', 'losses', 'measure', 'interval', 'choose']
