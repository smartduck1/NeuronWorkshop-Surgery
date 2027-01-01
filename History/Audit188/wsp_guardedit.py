"""Fit and audit a bounded, directly edited FP32 ONNX classifier.

The head must be a private [classes, features] Gemm with transB=1. The stored
edit contains parameter entries only. The bias, input path and graph stay fixed.
See README.md for the NPZ format, locked holdouts and the scope of the checks.
"""

from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import argparse
import io
import inspect
import json
import math

import numpy as np
import onnx
from onnx import TensorProto as T, helper as oh, numpy_helper as nh
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.stats import binomtest

from vision_inputs import check, digest, read, session, sha
from wsp_channel import raw_parameters
from wsp_history import History, publish, write

FORMAT = "wsp.guardedit.1"
EPS = np.finfo(np.float64).eps


def fingerprints():
    # Fingerprint the modules actually imported, including a split installation.
    sources = (fingerprints, raw_parameters, History, session)
    paths = [Path(inspect.getsourcefile(obj)).resolve() for obj in sources]
    check(len(set(paths)) == len(sources), "ambiguous source modules")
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
        # Hash identifiers to keep source strings out of the exported separation check.
        return {
            "id": sorted({sha(i.encode()) for i in self.ids}),
            "group": sorted({sha(i.encode()) for i in self.groups}),
            "pixels": sorted(set(self.hashes)),
        }


def no_overlap(left, right):
    for k in ("id", "group", "pixels"):
        check(set(left[k]).isdisjoint(right[k]), "split overlap in " + k)


def load_bank(file, classes):
    src = digest(file)
    with np.load(file, allow_pickle=False) as d:
        check(
            len(d.files) == len(set(d.files))
            and {"x", "y", "id", "group"} <= set(d.files),
            "NPZ must contain x, y, id and group without duplicate entries",
        )
        x = d["x"]
        y = d["y"]
        n = len(x)
        check(
            x.ndim >= 2
            and x.dtype == np.float32
            and x.size > 0
            and np.isfinite(x).all(),
            "x must be finite float32 and batched",
        )
        check(
            y.shape == (n,)
            and y.dtype.kind in "iu"
            and np.all((y >= 0) & (y < classes)),
            "y must be one integer class per row within range",
        )
        y = y.astype(np.int64)

        def field(name):
            vec = d[name]
            check(
                vec.shape == (n,) and vec.dtype.kind == "U",
                name + " must be a Unicode vector",
            )
            vals = [s.strip() for s in vec.tolist()]
            check(all(vals), "empty " + name)
            return vals

        ids = field("id")
        groups = field("group")
        slices = field("slice") if "slice" in d else ["all"] * n
    check(len(set(ids)) == n, "duplicate id")
    check(src == digest(file), "data changed during read")
    hashes = []
    known = {}
    for row, target in zip(x, y, strict=True):
        # Canonicalize negative zero to catch otherwise identical inputs.
        hx = sha(np.ascontiguousarray(row + np.float32(0)).tobytes())
        check(
            known.setdefault(hx, int(target)) == target, "conflicting duplicate input"
        )
        hashes.append(hx)
    check(len(set(hashes)) == n, "duplicate input in bank")
    return Bank(x, y, ids, groups, slices, hashes, src)


def validated(raw):
    m = onnx.load_model_from_string(raw)
    w, b = raw_parameters(m)
    check(
        len(m.graph.input) == 1
        and m.graph.input[0].type.tensor_type.elem_type == T.FLOAT,
        "one FP32 input required",
    )
    for n in m.graph.node:
        for a in n.attribute:
            for v in ([a.t] if a.HasField("t") else []) + list(a.tensors):
                check(
                    not v.external_data and v.data_location != T.EXTERNAL,
                    "external Constant",
                )
    onnx.checker.check_model(m)
    return m, w, b


def infer(raw, x, threads=2, tap=False):
    m, w, b = validated(raw)
    if tap:
        feature = m.graph.node[-1].input[0]
        m.graph.output.append(
            oh.make_tensor_value_info(feature, T.FLOAT, [None, w.shape[1]])
        )
        raw = m.SerializeToString()
    net = session(raw, threads)
    inp = net.get_inputs()[0]
    batch = inp.shape[0]
    step = batch if isinstance(batch, int) else 96
    check(
        step > 0 and (not isinstance(batch, int) or len(x) % step == 0),
        "bank size must divide into complete model batches",
    )
    vals = [net.run(None, {inp.name: x[k : k + step]}) for k in range(0, len(x), step)]
    z = np.concatenate([v[0] for v in vals]).astype(np.float64)
    check(z.shape == (len(x), len(w)) and np.isfinite(z).all(), "invalid model logits")
    if not tap:
        return z
    f = np.concatenate([v[1] for v in vals]).astype(np.float64)
    check(f.shape == (len(x), w.shape[1]) and np.isfinite(f).all(), "bad activations")
    check(np.allclose(f @ w.T + b, z, rtol=2e-4, atol=2e-4), "feature replay mismatch")
    return z, f


def put_weights(raw, weight):
    m, w, _ = validated(raw)
    check(
        weight.dtype == w.dtype
        and weight.shape == w.shape
        and np.isfinite(weight).all(),
        "invalid new weights",
    )
    name = m.graph.node[-1].input[1]
    tensor = next(t for t in m.graph.initializer if t.name == name)
    if tensor.HasField("raw_data"):
        tensor.raw_data = nh.from_array(weight).raw_data
    else:
        check(len(tensor.float_data) == w.size, "unsupported weight encoding")
        tensor.float_data[:] = weight.ravel().tolist()
    result = m.SerializeToString()
    _, after, _ = validated(result)
    check(after.tobytes() == weight.tobytes(), "lossy initializer write")
    return result


def transitions(z, a, y):
    b = z.argmax(1)
    c = a.argmax(1)
    right = b == y
    end = c == y
    return dict(
        n=len(y),
        before=int(right.sum()),
        after=int(end.sum()),
        fixed=int((~right & end).sum()),
        lost=int((right & ~end).sum()),
        wrong_to_other=int(((b != c) & ~right & ~end).sum()),
    )


def paired_test(fixed, lost):
    n = fixed + lost
    return float(binomtest(fixed, n, 0.5, alternative="greater").pvalue) if n else 1.0


def assess(bank, z, a):
    result = transitions(z, a, bank.y)
    result["paired_p"] = paired_test(result["fixed"], result["lost"])
    for name, values in (("by_class", bank.y), ("by_slice", bank.slices)):
        values = np.asarray(values)
        table = {}
        for key in np.unique(values):
            mask = values == key
            table[str(key)] = transitions(z[mask], a[mask], bank.y[mask])
        result[name] = table
    old, new = z.argmax(1), a.argmax(1)
    # Count whole independent source groups with positive or negative net change.
    g = Counter()
    for key, v in zip(
        bank.groups,
        (new == bank.y).astype(int) - (old == bank.y).astype(int),
        strict=True,
    ):
        g[key] += int(v)
    wins = sum(v > 0 for v in g.values())
    losses = sum(v < 0 for v in g.values())
    result["groups"] = dict(
        n=len(g), positive=wins, negative=losses, paired_p=paired_test(wins, losses)
    )
    result["changes"] = [
        dict(
            id=bank.ids[i],
            truth=int(bank.y[i]),
            before=int(old[i]),
            after=int(new[i]),
            slice=bank.slices[i],
            state="fixed"
            if new[i] == bank.y[i]
            else "lost"
            if old[i] == bank.y[i]
            else "other",
        )
        for i in np.nonzero(old != new)[0]
    ]
    return result


def intervals(z, slope, y, cap=1.0):
    """Open intervals of strict top-1 correctness, ignoring isolated ties.

    The label wins iff every rival has smaller score. Parallel, permanently
    equal rows respect the lower-index argmax. Each other rival contributes a
    lower or upper bound. A final ONNX replay is required after float32 rounding.
    """
    check(
        z.ndim == 2
        and z.shape == slope.shape
        and z.shape[0] == len(y) > 0
        and np.isfinite(z).all()
        and np.isfinite(slope).all()
        and np.isfinite(cap)
        and cap > 0
        and y.shape == (len(z),)
        and y.dtype.kind in "iu"
        and np.all((y >= 0) & (y < z.shape[1])),
        "invalid margin problem",
    )
    row = np.arange(len(y))
    # s * a >= b
    a = slope[row, y, None] - slope
    b = z - z[row, y, None]
    with np.errstate(over="ignore"):
        cuts = np.divide(b, a, out=np.zeros_like(b, dtype=np.float64), where=a != 0)
    lo = np.maximum(0.0, np.max(np.where(a > 0, cuts, -np.inf), axis=1))
    hi = np.minimum(cap, np.min(np.where(a < 0, cuts, np.inf), axis=1))
    impossible = np.any(
        (a == 0) & ((b > 0) | ((b == 0) & (np.arange(z.shape[1]) < y[:, None]))), axis=1
    )
    hi[impossible] = -1.0
    return lo, hi


def sweep(z, slope, y, cap=1.0, max_loss=0):
    """Count wins/losses in every non-empty interval in O(n log n)."""
    check(type(max_loss) is int and max_loss >= 0, "negative loss budget")
    lo, hi = intervals(z, slope, y, cap)
    good = lo < hi
    points = np.unique(np.concatenate(([0.0, cap], lo[good], hi[good])))
    old = z.argmax(1) == y

    def counts(which):
        use = good & which
        a = np.searchsorted(points, lo[use])
        b = np.searchsorted(points, hi[use])
        return np.cumsum(
            np.bincount(a, minlength=len(points))
            - np.bincount(b, minlength=len(points))
        )[:-1]

    fixed = counts(~old)
    lost = int(old.sum()) - counts(old)
    step = points[:-1] + np.diff(points) / 2
    ok = (
        (lost <= max_loss) & (fixed > lost) & (step > points[:-1]) & (step < points[1:])
    )
    choices = np.flatnonzero(ok)
    if not len(choices):
        return None
    # Maximize net gain, prefer fewer regressions, then the smallest interior step.
    j = choices[np.lexsort((step[choices], lost[choices], (lost - fixed)[choices]))[0]]
    return dict(
        scale=float(step[j]),
        low=float(points[j]),
        high=float(points[j + 1]),
        fixed=int(fixed[j]),
        lost=int(lost[j]),
        regions=len(points) - 1,
    )


def limit(step, radius):
    size = np.linalg.norm(step)
    check(np.isfinite(size), "non-finite direction")
    return step * (radius / size) if size > radius else step.copy()


def directions(f, z, y, radius, algebra_only=False):
    """Only fitting examples propose a correction. No test labels participate."""
    wdim = f.shape[1]
    strength = max(EPS, (f * f).sum() / wdim)
    gram = f.T @ f
    # Avoid inversions in dead channels. A small ridge keeps duplicate or
    # very low density directions from dominating.
    p = np.linalg.solve(gram + 0.022 * strength * np.eye(wdim), np.eye(wdim))
    n = len(y)
    idx = np.arange(n)
    other = z.copy()
    other[idx, y] = -np.inf
    rival = np.argmax(other, axis=1)
    gap = z[idx, y] - z[idx, rival]
    margin = max(1.0e-3, float(np.median(np.abs(gap))) * 0.18)
    # Hard examples get a sensitivity cap so one extreme score cannot drive the edit.
    for label, target in (("miss", 0.0), ("margin", margin)):
        val = np.clip(target - gap, 0.0, 3 * margin)
        r = np.zeros_like(z)
        r[idx, y] = val / 2
        r[idx, rival] = -val / 2
        delta = r.T @ f @ p
        if np.linalg.norm(delta) > EPS:
            yield label, delta * (radius / np.linalg.norm(delta)), p
    if algebra_only:
        return
    # Regularized cross-entropy. Precondition with empirical second moments.
    base = log_softmax(z, axis=1)
    u = np.linalg.cholesky(p)
    fc = f @ u
    target = np.eye(z.shape[1])[y]
    for penalty in (0.10, 0.007):

        def objective(t):
            c = t.reshape(z.shape[1], -1)
            lp = log_softmax(z + fc @ c.T, axis=1)
            value = (base[idx, y] - lp[idx, y]).sum() + 0.5 * penalty * (t @ t)
            grad = (np.exp(lp) - target).T @ fc + penalty * c
            return value, grad.ravel()

        out = minimize(
            objective,
            np.zeros(z.shape[1] * wdim),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 70, "ftol": 1.0e-9},
        )
        check(np.isfinite(out.fun) and np.all(np.isfinite(out.x)), "unstable proposal")
        delta = out.x.reshape(z.shape[1], -1) @ u.T
        if out.fun < 0 and np.linalg.norm(delta) > EPS:
            yield "likelihood-" + str(penalty), limit(delta, radius), p
            # Low rank variants act on the most strongly supported joint changes.
            left, sigma, right = np.linalg.svd(delta, full_matrices=False)
            yield (
                "rank1-" + str(penalty),
                limit((left[:, :1] * sigma[:1]) @ right[:1], radius),
                p,
            )


def project(step, f, z, y, p, radius, retain=0.20, rounds=35):
    """Bend a dense edit back toward halfspaces of previously correct rows.

    At each conflicting (row, rival) apply the least correction in the feature
    metric to the two score vectors. A final interval sweep and replay are
    required. Projection alone is neither a guarantee nor a stopping rule.
    """
    check(
        0.0 <= retain <= 1 and rounds >= 1 and radius > 0, "invalid projection settings"
    )
    d = step.copy()
    old = z.argmax(1) == y
    z, f, y = z[old], f[old], y[old]
    if not len(y):
        return limit(d, radius), 0
    px = f @ p
    denom = 2 * np.einsum("nd,nd->n", px, f)
    base = (1 - retain) * (z - z[np.arange(len(y)), y, None])
    base[np.arange(len(y)), y] = -np.inf
    moves = 0
    for _ in range(rounds):
        changes = f @ d.T
        deficit = base + changes - changes[np.arange(len(y)), y, None]
        rows, rivals = np.nonzero((deficit > 1.0e-9) & (denom[:, None] > EPS))
        if not len(rows):
            break
        for i, k in zip(rows, rivals, strict=True):
            a = y[i]
            shift = base[i, k] + (d[k] - d[a]) @ f[i]
            if shift > 1.0e-9:
                corr = px[i] * (shift / denom[i])
                d[a] += corr
                d[k] -= corr
                moves += 1
    return limit(d, radius), moves


def robust_directions(f, z, y, radius, buffer, algebra_only):
    """Include single-row corrections when measuring a safety margin."""
    for name, step, metric in directions(f, z, y, radius, algebra_only):
        yield name, step, metric
        if buffer > 1 and name == "margin":
            risk = Counter(z.argmax(1)[z.argmax(1) != y].tolist())
            for k, _ in risk.most_common(16):
                isolated = np.zeros_like(step)
                isolated[k] = step[k]
                yield "row-" + str(k), isolated, metric


def propose(
    w, f, z, y, g, q, t, budget, max_loss, buffer=1.0, reserve=None, algebra_only=False
):
    radius = budget * np.linalg.norm(w.astype("d"))
    check(0 < radius < math.inf, "zero or invalid edit radius")
    out = []
    ranked = []
    use = np.ones(len(t), bool) if reserve is None else ~reserve
    guard_x = np.vstack((f, g[use]))
    guard_z = np.vstack((z, q[use]))
    guard_y = np.concatenate((y, t[use]))
    for name, delta, p in robust_directions(f, z, y, radius, buffer, algebra_only):
        for policy in ("raw", "fit", "both"):
            if policy == "raw":
                step, moves = delta, 0
            elif policy == "fit":
                step, moves = project(buffer * delta, f, z, y, p, buffer * radius)
            else:
                step, moves = project(
                    buffer * delta, guard_x, guard_z, guard_y, p, buffer * radius
                )
            if policy != "raw":
                step = step / buffer
            row = dict(direction=name, policy=policy, projections=moves)
            out.append(row)
            # An originally correct decision has a single exit along the ray.
            # Shrink its interval by the requested factor, leaving potential
            # corrections at their actual dose. The reserve never steers the
            # gradient or the projection. It does take part in model selection.
            slope = g @ step.T
            slope[q.argmax(1) == t] *= buffer
            cut = sweep(q, slope, t, max_loss=max_loss)
            if cut is None:
                row["state"] = "no positive interval inside guard budget"
                continue
            weight = (w + cut["scale"] * step).astype(np.float32)
            exact = weight.astype("d") - w
            size = float(np.linalg.norm(exact))
            row.update(interval=cut, norm=size, entries=int(np.count_nonzero(exact)))
            if size == 0 or size > radius:
                row["state"] = "FP32 weight budget"
                continue
            a = q + g @ exact.T
            guard = transitions(q, a, t)
            train = transitions(z, z + f @ exact.T, y)
            row.update(guard=guard, fit=train)
            if guard["lost"] > max_loss or guard["fixed"] <= guard["lost"]:
                row["state"] = "FP32 guard"
                continue
            if train["after"] <= train["before"]:
                row["state"] = "no fitting gain"
                continue
            pivot = 0
            if buffer > 1:
                stress = transitions(q, q + buffer * (g @ exact.T), t)
                row["stress"] = stress
                if stress["lost"] > max_loss or train["lost"] > max_loss:
                    row["state"] = "outside stress budget"
                    continue
                if reserve is not None:
                    unseen = transitions(q[reserve], a[reserve], t[reserve])
                    row["reserve"] = unseen
                    if unseen["fixed"] <= unseen["lost"]:
                        row["state"] = "no reserve gain"
                        continue
                    pivot = unseen["lost"] - unseen["fixed"]
            row["state"] = "qualified"
            key = (
                pivot,
                guard["lost"] - guard["fixed"],
                guard["lost"],
                train["lost"],
                train["lost"] - train["fixed"],
                size,
                len(out) - 1,
            )
            ranked.append((key, weight))
    return sorted(ranked, key=lambda x: x[0]), out


def stash(vault, bank, z, after, label):
    examples = [
        dict(id=name, accept=[str(int(y))], group=slice_, exact=True)
        for name, y, slice_ in zip(bank.ids, bank.y, bank.slices, strict=True)
    ]
    vault.suite(label, examples, {"sha256": bank.file_sha})
    for key, preds in (("parent", z), ("edited", after)):
        vault.record(
            label, key, dict(zip(bank.ids, map(str, preds.argmax(1)), strict=True))
        )


def patch_bytes(w, new):
    buf = io.BytesIO()
    i = np.flatnonzero(w.view("u4") != new.view("u4"))
    np.savez_compressed(buf, indices=i, before=w.ravel()[i], after=new.ravel()[i])
    return buf.getvalue()


def apply_patch(parent, patch):
    _, w, _ = validated(parent)
    with np.load(io.BytesIO(patch), allow_pickle=False) as info:
        i, old, new = info["indices"], info["before"], info["after"]
    check(
        i.ndim == 1
        and i.dtype.kind == "i"
        and len(i) > 0
        and i[0] >= 0
        and i[-1] < w.size
        and np.all(i[:-1] < i[1:]),
        "invalid patch indices",
    )
    check(
        old.shape == new.shape == i.shape
        and old.dtype == new.dtype == w.dtype
        and old.tobytes() == w.ravel()[i].tobytes(),
        "patch parent mismatch",
    )
    other = w.copy(order="C")
    other.ravel()[i] = new
    return put_weights(parent, other)


def digest_map(folder, names):
    return {name: digest(folder / name) for name in names}


def fit(
    model,
    train_path,
    protect_path,
    holdout,
    out,
    *,
    budget=0.05,
    max_loss=0,
    threads=2,
    buffer=1.0,
    algebra_only=False,
):
    """Read holdout digests only. Save a complete lock last, after CPU replay."""
    check(not out.exists(), "output already exists")
    check(
        0 < budget <= 1
        and type(max_loss) is int
        and max_loss >= 0
        and 1 <= buffer <= 16
        and 0 < threads <= 128,
        "bad budget or thread count",
    )
    blind = [digest(p) for p in holdout]
    check(bool(blind) and len(set(blind)) == len(blind), "supply distinct holdouts")
    raw = model.read_bytes()
    m, w, _ = validated(raw)
    a = load_bank(train_path, len(w))
    b = load_bank(protect_path, len(w))
    keys = [a.keys(), b.keys()]
    no_overlap(*keys)
    check({a.file_sha, b.file_sha}.isdisjoint(blind), "holdout reused")
    z, f = infer(raw, a.x, threads, True)
    q, g = infer(raw, b.x, threads, True)
    # Tapping an activation can alter graph fusion. All scores that determine
    # the baseline and the final decision come from untapped ONNX files.
    fit_base = infer(raw, a.x, threads)
    guard_base = infer(raw, b.x, threads)
    for base, tapped in ((fit_base, z), (guard_base, q)):
        check(
            np.allclose(base, tapped, atol=2.0e-4, rtol=2.0e-4)
            and np.array_equal(base.argmax(1), tapped.argmax(1)),
            "probe changes predictions",
        )
    reserve = None
    if buffer > 1:
        reserve = np.array(
            [
                int(sha(("wsp-reserve-" + key).encode())[:8], 16) % 4 == 0
                for key in b.groups
            ]
        )
        check(
            np.any(reserve) and not np.all(reserve),
            "buffer mode requires multiple groups for the reserve",
        )
    ranked, trials = propose(
        w,
        f,
        fit_base,
        a.y,
        g,
        guard_base,
        b.y,
        budget,
        max_loss,
        buffer,
        reserve,
        algebra_only,
    )
    chosen = None
    for key, after in ranked:
        index = key[-1]
        row = trials[index]
        candidate = put_weights(raw, after)
        g1 = infer(candidate, b.x, threads)
        check_guard = transitions(guard_base, g1, b.y)
        row["replay_guard"] = check_guard
        if (
            check_guard["lost"] > max_loss
            or check_guard["fixed"] <= check_guard["lost"]
        ):
            row["state"] = "CPU guard rejected"
            continue
        f1 = infer(candidate, a.x, threads)
        check_fit = transitions(fit_base, f1, a.y)
        row["replay_fit"] = check_fit
        if check_fit["before"] >= check_fit["after"]:
            row["state"] = "CPU no fitting gain"
            continue
        if check_guard != row["guard"] or check_fit != row["fit"]:
            row["state"] = "FP32 replay does not match projected transitions"
            continue
        # Tally agreement alone can hide different wrong rows.
        step = after.astype("d") - w
        predicted = (guard_base + g @ step.T).argmax(1)
        if not np.array_equal(g1.argmax(1), predicted) or not np.array_equal(
            f1.argmax(1), (fit_base + f @ step.T).argmax(1)
        ):
            row["state"] = "case identity drift"
            continue
        if buffer > 1:
            enlarged = (w + buffer * step).astype("f")
            stress = infer(put_weights(raw, enlarged), b.x, threads)
            row["stress_replay"] = transitions(guard_base, stress, b.y)
            if row["stress_replay"]["lost"] > max_loss:
                row["state"] = "CPU stress rejected"
                continue
        row["state"] = "selected"
        chosen = index
        break
    check(digest(model) == sha(raw), "parent changed during search")
    meta = dict(
        format=FORMAT,
        programs=fingerprints(),
        parent=sha(raw),
        tensor=m.graph.node[-1].input[1],
        shape=list(w.shape),
        budget=budget,
        max_loss=max_loss,
        buffer=buffer,
        algebra_only=algebra_only,
        threads=threads,
        blind=blind,
        train=a.file_sha,
        guard=b.file_sha,
        selected=chosen,
        model=None,
    )
    out.mkdir(parents=True, exist_ok=False)
    write(out / "search.json", trials)
    if chosen is None:
        meta["files"] = digest_map(out, ["search.json"])
        write(out / "lock.json", meta)
        return dict(status="no qualifying edit", trials=len(trials))
    delta = patch_bytes(w, after)
    check(apply_patch(raw, delta) == candidate, "patch failed byte replay")
    vault = History(out / "vault")
    vault.save("parent", raw, "Unchanged model before fitting")
    vault.save(
        "edited",
        candidate,
        "Direct weight correction after guard checks",
        ["parent"],
        {"tensor": meta["tensor"], "trial": chosen, "patch": sha(delta)},
    )
    stash(vault, a, fit_base, f1, "train")
    stash(vault, b, guard_base, g1, "guard")
    publish(out / "patch.npz", delta)
    publish(out / "candidate.onnx", candidate)
    write(out / "separation.json", keys)
    write(out / "train.json", assess(a, fit_base, f1))
    write(out / "guard.json", assess(b, guard_base, g1))
    meta["model"] = sha(candidate)
    meta["files"] = digest_map(
        out,
        [
            "search.json",
            "patch.npz",
            "candidate.onnx",
            "separation.json",
            "train.json",
            "guard.json",
        ],
    )
    write(out / "lock.json", meta)
    return dict(
        status="frozen",
        trial=chosen,
        trials=len(trials),
        train=check_fit,
        guard=check_guard,
        edited_tensor=meta["tensor"],
        entries=row["entries"],
        lock=digest(out / "lock.json"),
    )


def replay(folder, model, expected=None):
    lock = digest(folder / "lock.json")
    if expected is not None:
        check(expected == lock, "lock digest mismatch")
    meta = read(folder / "lock.json")
    check(
        meta["format"] == FORMAT and meta["programs"] == fingerprints(),
        "program or format changed",
    )
    check(meta["model"] is not None, "no model was selected")
    names = [
        "search.json",
        "patch.npz",
        "candidate.onnx",
        "separation.json",
        "train.json",
        "guard.json",
    ]
    check(
        meta["files"] == digest_map(folder, names),
        "stored evidence or candidate changed",
    )
    raw = model.read_bytes()
    check(sha(raw) == meta["parent"], "original model changed")
    new = apply_patch(raw, (folder / "patch.npz").read_bytes())
    check(
        sha(new) == meta["model"] == meta["files"]["candidate.onnx"],
        "reconstruction drift",
    )
    vault = History(folder / "vault")
    check(
        vault.model("parent") == raw and vault.model("edited") == new,
        "history mismatch",
    )
    m, w, _ = validated(raw)
    check(
        m.graph.node[-1].input[1] == meta["tensor"] and list(w.shape) == meta["shape"],
        "head mismatch",
    )
    _, after, _ = validated(new)
    ratio = float(np.linalg.norm(after.astype("d") - w) / np.linalg.norm(w.astype("d")))
    check(0 < ratio <= meta["budget"] <= 1, "relative weight budget exceeded")
    return meta, raw, new, ratio


def audit(folder, model, holdout, out, *, expected=None):
    check(not out.exists(), "audit destination exists")
    meta, raw, new, ratio = replay(folder, model, expected)
    check(
        [digest(p) for p in holdout] == meta["blind"],
        "holdout set, order or bytes changed",
    )
    keys = read(folder / "separation.json")
    # Validate all splits against each other before emitting any test score.
    banks = []
    for path, h in zip(holdout, meta["blind"], strict=True):
        bank = load_bank(path, meta["shape"][0])
        check(bank.file_sha == h, "holdout changed during load")
        now = bank.keys()
        for prev in keys:
            no_overlap(prev, now)
        keys.append(now)
        banks.append(bank)
    table = []
    answers = []
    all_pass = True
    for i, bank in enumerate(banks):
        a = infer(raw, bank.x, meta["threads"])
        b = infer(new, bank.x, meta["threads"])
        answers.append((bank, a, b))
        result = assess(bank, a, b)
        result["sha256"] = bank.file_sha
        result["slot"] = i
        result["guard_pass"] = (
            result["lost"] <= meta["max_loss"] and result["fixed"] > result["lost"]
        )
        result["group_p_adjusted"] = min(1.0, len(banks) * result["groups"]["paired_p"])
        result["supported"] = (
            result["guard_pass"] and result["group_p_adjusted"] <= 0.05
        )
        all_pass = all_pass and result["supported"]
        table.append(result)
    check(digest(model) == meta["parent"], "parent changed during audit")
    check(replay(folder, model, expected)[0] == meta, "evidence changed during audit")
    report = dict(
        format=FORMAT,
        lock=digest(folder / "lock.json"),
        model=meta["model"],
        parent=meta["parent"],
        relative_norm=ratio,
        max_loss=meta["max_loss"],
        supported_on_all=all_pass,
        holdouts=table,
        test="One-sided paired sign test on group net changes. Bonferroni across bound banks.",
        scope="Only the supplied cases and group definitions were checked. No automatic promotion.",
    )
    out.mkdir(parents=True, exist_ok=False)
    history = History(out / "vault")
    history.save("parent", raw, "Bound parent model")
    history.save(
        "edited",
        new,
        "Frozen model evaluated on independent data",
        ["parent"],
        {"lock": report["lock"]},
    )
    for i, (bank, a, b) in enumerate(answers):
        stash(history, bank, a, b, "blind" + str(i))
    write(out / "report.json", report)
    return {
        **{k: report[k] for k in ("relative_norm", "supported_on_all", "lock")},
        "holdouts": [
            {
                k: v
                for k, v in row.items()
                if k
                in (
                    "slot",
                    "n",
                    "before",
                    "after",
                    "fixed",
                    "lost",
                    "guard_pass",
                    "group_p_adjusted",
                )
            }
            for row in table
        ],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    for op in ("fit", "verify", "audit"):
        c = sub.add_parser(op)
        c.add_argument("model", type=Path, help="untouched parent .onnx")
        c.add_argument("folder", type=Path, help="experiment directory")
        if op == "fit":
            c.add_argument("--train", type=Path, required=True)
            c.add_argument("--guard", type=Path, required=True)
            c.add_argument(
                "--budget", type=float, default=0.05, help="maximum ||dW||F / ||W||F"
            )
            c.add_argument(
                "--max-loss",
                type=int,
                default=0,
                help="allowed correct-to-wrong rows per guard or holdout",
            )
            c.add_argument(
                "--buffer",
                type=float,
                default=1.0,
                help="1 to 16. Above one requires a separate reserve gain and tests an enlarged delta on guard inputs",
            )
            c.add_argument(
                "--algebra-only",
                action="store_true",
                help="closed-form directions and geometric projections only. No likelihood optimizer",
            )
            c.add_argument("--threads", type=int, default=2)
        else:
            c.add_argument(
                "--lock", help="SHA-256 printed by fit. Keep it outside the experiment"
            )
        if op != "verify":
            c.add_argument(
                "--holdout",
                type=Path,
                nargs="+",
                required=True,
                help="predeclare all test banks in order. Fit reads their SHA-256 only",
            )
        if op == "audit":
            c.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.operation == "fit":
        answer = fit(
            args.model,
            args.train,
            args.guard,
            args.holdout,
            args.folder,
            budget=args.budget,
            max_loss=args.max_loss,
            buffer=args.buffer,
            algebra_only=args.algebra_only,
            threads=args.threads,
        )
    elif args.operation == "verify":
        meta, _, _, ratio = replay(args.folder, args.model, args.lock)
        answer = {"verified": meta["model"], "relative_norm": ratio}
    else:
        answer = audit(
            args.folder, args.model, args.holdout, args.out, expected=args.lock
        )
    print(json.dumps(answer, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
