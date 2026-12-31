"""Fit and audit a bounded, directly edited FP32 ONNX classifier."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import inspect
import math
import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as oh
from onnx import numpy_helper as nh
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.stats import binomtest
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import digest
from workshop_lab.vision.vision_inputs import session
from workshop_lab.vision.vision_inputs import sha
from workshop_lab.vision.channel import raw_parameters
from workshop_lab.vision.history import History
EPS = np.finfo(np.float64).eps

def fingerprints():
    sources = (fingerprints, raw_parameters, History, session)
    paths = [Path(inspect.getsourcefile(obj)).resolve() for obj in sources]
    check(len(set(paths)) == len(sources), 'ambiguous source modules')
    return {p.name: digest(p) for p in paths}

@dataclass
class Bank:
    x: np.ndarray
    y: np.ndarray
    ids: list
    groups: list
    slices: list
    hashes: list
    file_sha: str

    def keys(self):
        return {'id': sorted({sha(i.encode()) for i in self.ids}), 'group': sorted({sha(i.encode()) for i in self.groups}), 'pixels': sorted(set(self.hashes))}

def no_overlap(left, right):
    for k in ('id', 'group', 'pixels'):
        check(set(left[k]).isdisjoint(right[k]), 'split overlap in ' + k)

def validated(raw):
    m = onnx.load_model_from_string(raw)
    w, b = raw_parameters(m)
    check(len(m.graph.input) == 1 and m.graph.input[0].type.tensor_type.elem_type == T.FLOAT, 'one FP32 input required')
    for n in m.graph.node:
        for a in n.attribute:
            for v in ([a.t] if a.HasField('t') else []) + list(a.tensors):
                check(not v.external_data and v.data_location != T.EXTERNAL, 'external Constant')
    onnx.checker.check_model(m)
    return (m, w, b)

def infer(raw, x, threads=2, tap=False):
    m, w, b = validated(raw)
    if tap:
        feature = m.graph.node[-1].input[0]
        m.graph.output.append(oh.make_tensor_value_info(feature, T.FLOAT, [None, w.shape[1]]))
        raw = m.SerializeToString()
    net = session(raw, threads)
    inp = net.get_inputs()[0]
    batch = inp.shape[0]
    step = batch if isinstance(batch, int) else 96
    check(step > 0 and (not isinstance(batch, int) or len(x) % step == 0), 'bank size must divide into complete model batches')
    vals = [net.run(None, {inp.name: x[k:k + step]}) for k in range(0, len(x), step)]
    z = np.concatenate([v[0] for v in vals]).astype(np.float64)
    check(z.shape == (len(x), len(w)) and np.isfinite(z).all(), 'invalid model logits')
    if not tap:
        return z
    f = np.concatenate([v[1] for v in vals]).astype(np.float64)
    check(f.shape == (len(x), w.shape[1]) and np.isfinite(f).all(), 'bad activations')
    check(np.allclose(f @ w.T + b, z, rtol=0.0002, atol=0.0002), 'feature replay mismatch')
    return (z, f)

def put_weights(raw, weight):
    m, w, _ = validated(raw)
    check(weight.dtype == w.dtype and weight.shape == w.shape and np.isfinite(weight).all(), 'invalid new weights')
    name = m.graph.node[-1].input[1]
    tensor = next((t for t in m.graph.initializer if t.name == name))
    if tensor.HasField('raw_data'):
        tensor.raw_data = nh.from_array(weight).raw_data
    else:
        check(len(tensor.float_data) == w.size, 'unsupported weight encoding')
        tensor.float_data[:] = weight.ravel().tolist()
    result = m.SerializeToString()
    _, after, _ = validated(result)
    check(after.tobytes() == weight.tobytes(), 'lossy initializer write')
    return result

def transitions(z, a, y):
    b = z.argmax(1)
    c = a.argmax(1)
    right = b == y
    end = c == y
    return dict(n=len(y), before=int(right.sum()), after=int(end.sum()), fixed=int((~right & end).sum()), lost=int((right & ~end).sum()), wrong_to_other=int(((b != c) & ~right & ~end).sum()))

def paired_test(fixed, lost):
    n = fixed + lost
    return float(binomtest(fixed, n, 0.5, alternative='greater').pvalue) if n else 1.0

def assess(bank, z, a):
    result = transitions(z, a, bank.y)
    result['paired_p'] = paired_test(result['fixed'], result['lost'])
    for name, values in (('by_class', bank.y), ('by_slice', bank.slices)):
        values = np.asarray(values)
        table = {}
        for key in np.unique(values):
            mask = values == key
            table[str(key)] = transitions(z[mask], a[mask], bank.y[mask])
        result[name] = table
    old, new = (z.argmax(1), a.argmax(1))
    g = Counter()
    for key, v in zip(bank.groups, (new == bank.y).astype(int) - (old == bank.y).astype(int), strict=True):
        g[key] += int(v)
    wins = sum((v > 0 for v in g.values()))
    losses = sum((v < 0 for v in g.values()))
    result['groups'] = dict(n=len(g), positive=wins, negative=losses, paired_p=paired_test(wins, losses))
    result['changes'] = [dict(id=bank.ids[i], truth=int(bank.y[i]), before=int(old[i]), after=int(new[i]), slice=bank.slices[i], state='fixed' if new[i] == bank.y[i] else 'lost' if old[i] == bank.y[i] else 'other') for i in np.nonzero(old != new)[0]]
    return result

def intervals(z, slope, y, cap=1.0):
    """Open intervals of strict top-1 correctness, ignoring isolated ties.

    The label wins iff every rival has smaller score. Parallel, permanently
    equal rows respect the lower-index argmax. Each other rival contributes a
    lower or upper bound. A final ONNX replay is required after float32 rounding.
    """
    check(z.ndim == 2 and z.shape == slope.shape and (z.shape[0] == len(y) > 0) and np.isfinite(z).all() and np.isfinite(slope).all() and np.isfinite(cap) and (cap > 0) and (y.shape == (len(z),)) and (y.dtype.kind in 'iu') and np.all((y >= 0) & (y < z.shape[1])), 'invalid margin problem')
    row = np.arange(len(y))
    a = slope[row, y, None] - slope
    b = z - z[row, y, None]
    with np.errstate(over='ignore'):
        cuts = np.divide(b, a, out=np.zeros_like(b, dtype=np.float64), where=a != 0)
    lo = np.maximum(0.0, np.max(np.where(a > 0, cuts, -np.inf), axis=1))
    hi = np.minimum(cap, np.min(np.where(a < 0, cuts, np.inf), axis=1))
    impossible = np.any((a == 0) & ((b > 0) | (b == 0) & (np.arange(z.shape[1]) < y[:, None])), axis=1)
    hi[impossible] = -1.0
    return (lo, hi)

def sweep(z, slope, y, cap=1.0, max_loss=0):
    """Count wins/losses in every non-empty interval in O(n log n)."""
    check(type(max_loss) is int and max_loss >= 0, 'negative loss budget')
    lo, hi = intervals(z, slope, y, cap)
    good = lo < hi
    points = np.unique(np.concatenate(([0.0, cap], lo[good], hi[good])))
    old = z.argmax(1) == y

    def counts(which):
        use = good & which
        a = np.searchsorted(points, lo[use])
        b = np.searchsorted(points, hi[use])
        return np.cumsum(np.bincount(a, minlength=len(points)) - np.bincount(b, minlength=len(points)))[:-1]
    fixed = counts(~old)
    lost = int(old.sum()) - counts(old)
    step = points[:-1] + np.diff(points) / 2
    ok = (lost <= max_loss) & (fixed > lost) & (step > points[:-1]) & (step < points[1:])
    choices = np.flatnonzero(ok)
    if not len(choices):
        return None
    j = choices[np.lexsort((step[choices], lost[choices], (lost - fixed)[choices]))[0]]
    return dict(scale=float(step[j]), low=float(points[j]), high=float(points[j + 1]), fixed=int(fixed[j]), lost=int(lost[j]), regions=len(points) - 1)

def limit(step, radius):
    size = np.linalg.norm(step)
    check(np.isfinite(size), 'non-finite direction')
    return step * (radius / size) if size > radius else step.copy()

def directions(f, z, y, radius, algebra_only=False):
    """Only fitting examples propose a correction. No test labels participate."""
    wdim = f.shape[1]
    strength = max(EPS, (f * f).sum() / wdim)
    gram = f.T @ f
    p = np.linalg.solve(gram + 0.022 * strength * np.eye(wdim), np.eye(wdim))
    n = len(y)
    idx = np.arange(n)
    other = z.copy()
    other[idx, y] = -np.inf
    rival = np.argmax(other, axis=1)
    gap = z[idx, y] - z[idx, rival]
    margin = max(0.001, float(np.median(np.abs(gap))) * 0.18)
    for label, target in (('miss', 0.0), ('margin', margin)):
        val = np.clip(target - gap, 0.0, 3 * margin)
        r = np.zeros_like(z)
        r[idx, y] = val / 2
        r[idx, rival] = -val / 2
        delta = r.T @ f @ p
        if np.linalg.norm(delta) > EPS:
            yield (label, delta * (radius / np.linalg.norm(delta)), p)
    if algebra_only:
        return
    base = log_softmax(z, axis=1)
    u = np.linalg.cholesky(p)
    fc = f @ u
    target = np.eye(z.shape[1])[y]
    for penalty in (0.1, 0.007):

        def objective(t):
            c = t.reshape(z.shape[1], -1)
            lp = log_softmax(z + fc @ c.T, axis=1)
            value = (base[idx, y] - lp[idx, y]).sum() + 0.5 * penalty * (t @ t)
            grad = (np.exp(lp) - target).T @ fc + penalty * c
            return (value, grad.ravel())
        out = minimize(objective, np.zeros(z.shape[1] * wdim), jac=True, method='L-BFGS-B', options={'maxiter': 70, 'ftol': 1e-09})
        check(np.isfinite(out.fun) and np.all(np.isfinite(out.x)), 'unstable proposal')
        delta = out.x.reshape(z.shape[1], -1) @ u.T
        if out.fun < 0 and np.linalg.norm(delta) > EPS:
            yield ('likelihood-' + str(penalty), limit(delta, radius), p)
            left, sigma, right = np.linalg.svd(delta, full_matrices=False)
            yield ('rank1-' + str(penalty), limit(left[:, :1] * sigma[:1] @ right[:1], radius), p)

def project(step, f, z, y, p, radius, retain=0.2, rounds=35):
    """Bend a dense edit back toward halfspaces of previously correct rows.

    At each conflicting (row, rival) apply the least correction in the feature
    metric to the two score vectors. A final interval sweep and replay are
    required. Projection alone is neither a guarantee nor a stopping rule.
    """
    check(0.0 <= retain <= 1 and rounds >= 1 and (radius > 0), 'invalid projection settings')
    d = step.copy()
    old = z.argmax(1) == y
    z, f, y = (z[old], f[old], y[old])
    if not len(y):
        return (limit(d, radius), 0)
    px = f @ p
    denom = 2 * np.einsum('nd,nd->n', px, f)
    base = (1 - retain) * (z - z[np.arange(len(y)), y, None])
    base[np.arange(len(y)), y] = -np.inf
    moves = 0
    for _ in range(rounds):
        changes = f @ d.T
        deficit = base + changes - changes[np.arange(len(y)), y, None]
        rows, rivals = np.nonzero((deficit > 1e-09) & (denom[:, None] > EPS))
        if not len(rows):
            break
        for i, k in zip(rows, rivals, strict=True):
            a = y[i]
            shift = base[i, k] + (d[k] - d[a]) @ f[i]
            if shift > 1e-09:
                corr = px[i] * (shift / denom[i])
                d[a] += corr
                d[k] -= corr
                moves += 1
    return (limit(d, radius), moves)

def robust_directions(f, z, y, radius, buffer, algebra_only):
    """Include single-row corrections when measuring a safety margin."""
    for name, step, metric in directions(f, z, y, radius, algebra_only):
        yield (name, step, metric)
        if buffer > 1 and name == 'margin':
            risk = Counter(z.argmax(1)[z.argmax(1) != y].tolist())
            for k, _ in risk.most_common(16):
                isolated = np.zeros_like(step)
                isolated[k] = step[k]
                yield ('row-' + str(k), isolated, metric)

def propose(w, f, z, y, g, q, t, budget, max_loss, buffer=1.0, reserve=None, algebra_only=False):
    radius = budget * np.linalg.norm(w.astype('d'))
    check(0 < radius < math.inf, 'zero or invalid edit radius')
    out = []
    ranked = []
    use = np.ones(len(t), bool) if reserve is None else ~reserve
    guard_x = np.vstack((f, g[use]))
    guard_z = np.vstack((z, q[use]))
    guard_y = np.concatenate((y, t[use]))
    for name, delta, p in robust_directions(f, z, y, radius, buffer, algebra_only):
        for policy in ('raw', 'fit', 'both'):
            if policy == 'raw':
                step, moves = (delta, 0)
            elif policy == 'fit':
                step, moves = project(buffer * delta, f, z, y, p, buffer * radius)
            else:
                step, moves = project(buffer * delta, guard_x, guard_z, guard_y, p, buffer * radius)
            if policy != 'raw':
                step = step / buffer
            row = dict(direction=name, policy=policy, projections=moves)
            out.append(row)
            slope = g @ step.T
            slope[q.argmax(1) == t] *= buffer
            cut = sweep(q, slope, t, max_loss=max_loss)
            if cut is None:
                row['state'] = 'no positive interval inside guard budget'
                continue
            weight = (w + cut['scale'] * step).astype(np.float32)
            exact = weight.astype('d') - w
            size = float(np.linalg.norm(exact))
            row.update(interval=cut, norm=size, entries=int(np.count_nonzero(exact)))
            if size == 0 or size > radius:
                row['state'] = 'FP32 weight budget'
                continue
            a = q + g @ exact.T
            guard = transitions(q, a, t)
            train = transitions(z, z + f @ exact.T, y)
            row.update(guard=guard, fit=train)
            if guard['lost'] > max_loss or guard['fixed'] <= guard['lost']:
                row['state'] = 'FP32 guard'
                continue
            if train['after'] <= train['before']:
                row['state'] = 'no fitting gain'
                continue
            pivot = 0
            if buffer > 1:
                stress = transitions(q, q + buffer * (g @ exact.T), t)
                row['stress'] = stress
                if stress['lost'] > max_loss or train['lost'] > max_loss:
                    row['state'] = 'outside stress budget'
                    continue
                if reserve is not None:
                    unseen = transitions(q[reserve], a[reserve], t[reserve])
                    row['reserve'] = unseen
                    if unseen['fixed'] <= unseen['lost']:
                        row['state'] = 'no reserve gain'
                        continue
                    pivot = unseen['lost'] - unseen['fixed']
            row['state'] = 'qualified'
            key = (pivot, guard['lost'] - guard['fixed'], guard['lost'], train['lost'], train['lost'] - train['fixed'], size, len(out) - 1)
            ranked.append((key, weight))
    return (sorted(ranked, key=lambda x: x[0]), out)

__all__ = ['fingerprints', 'Bank', 'no_overlap', 'validated', 'infer', 'transitions', 'paired_test', 'assess', 'intervals', 'sweep', 'limit', 'directions', 'project', 'robust_directions', 'propose']
