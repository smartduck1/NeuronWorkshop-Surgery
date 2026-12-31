"""Fit one shared readout across caller-supplied page, segment or batch grouping conditions.

Every data source used here belongs to development. Choose which groups may
gain and guard all the others. Keep an independent test set for release.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from workshop_core.common import (
    require as check,
    hashfile,
    as_int,
    load,
    inside,
    json_new,
    name_ok,
    publish_dir,
)
from workshop_core.partition import training_keys
from .route_repair import project as project_cuts, boundary, _inputs, _whiten, _layouts
from .page_trace import cache, route, flatten, policy, pooled


def sensitivity(z, **settings):
    """Compute the leading pooled probability and its gradient for each row."""
    z = np.asarray(z)
    check(z.ndim == 2, "Use one row per observation")
    mapping = policy(z.shape[1], **settings)[0]
    p, s, _ = pooled(z, **settings)
    k = s.argmax(1)
    v = s.max(1)
    return v, p * ((mapping[None, :] == k[:, None]) - v[:, None])


def causes(a, b, r, ix, goal, changed, **settings):
    """Test each single-row swap for sufficiency on the affected group."""
    result = set()
    for i, j in np.argwhere(changed[ix]):
        group = ix[i]
        n = len(group)
        z = np.where(np.eye(n, dtype=bool)[:, :, None], b[group][None], a[group][None])
        y = route(z, r[group][None].repeat(n, axis=0), **settings)[:, j]
        result.update(map(int, group[y == goal[group[j]]]))
    return result


def _prepare(sources, eligible, prior, pages, size, seed, settings):
    check(
        type(sources) is dict and sources and not isinstance(eligible, str),
        "Choose development data and a list of eligible groups",
    )
    eligible = set(eligible)
    check(
        eligible and eligible <= set(sources),
        "Name at least one eligible development group",
    )
    result = []
    cov = 0
    original = donor = None
    if pages is not None:
        check(
            type(pages) is dict and set(pages) == set(sources),
            "Supply layouts per source",
        )
    for name, d in sources.items():
        check("/" not in name_ok(name), "Use simple group names")
        a, b, y, f, w, u, r = _inputs(d)
        if original is None:
            original, donor = w, u
        check(
            np.array_equal(original, w) and np.array_equal(donor, u),
            "Mismatched readout checkpoints",
        )
        prev = w if prior is None else np.asarray(prior, float)
        check(
            prev.shape == w.shape and np.isfinite(prev).all(), "Invalid prior readout"
        )
        c = a + f @ (prev - w).T
        good = (a.argmax(1) == y) | (b.argmax(1) == y) | (c.argmax(1) == y)
        target = policy(a.shape[1], **settings)[0][y]
        duties = []
        allow = set()
        for kind, ix in _layouts(
            y, None if pages is None else pages[name], size, seed
        ).items():
            old, new = (flatten(ix, x, r, **settings) for x in (a, b))
            gain = (target == new) & (old != target) & (name in eligible)
            goal = np.where(gain, new, old)
            allow.update(causes(a, b, r, ix, goal, gain, **settings))
            duties.append((kind, ix, goal, gain))
        cov += f.T @ f / len(y)
        result.append((name, a, b, c, f, r, y, good, duties, allow))
    return original, donor, result, _whiten(cov)


def fit_arrays(
    sources,
    eligible,
    *,
    prior=None,
    pages=None,
    size=8,
    seed=195502,
    steps=12,
    storage="float32",
    preserve_confidence=True,
    verbose=False,
    **settings,
):
    """Require original and donor raw successes and all protected vote decisions across sources."""
    w, u, datasets, inv = _prepare(
        sources, eligible, prior, pages, size, seed, settings
    )
    store = np.dtype(storage)
    check(
        store.kind == "f"
        and store.itemsize in (2, 4, 8)
        and type(preserve_confidence) is bool,
        "Invalid storage or flag",
    )
    cuts, rhs, history = [], [], []
    cur = w.copy()
    for step in range(as_int(steps, "step budget", 1, 1000) + 1):
        cur = cur.astype(store).astype(float)
        stats = {}

        def constrain(normal, threshold):
            g = (normal @ inv.T).ravel()
            n = np.linalg.norm(g)
            check(n > 0 and np.isfinite(n), "Flat surface")
            cuts.append(g / n)
            rhs.append((threshold + np.sum((cur - w) * normal)) / n)

        for name, a, b, c, f, r, y, good, duties, allow in datasets:
            z = a + f @ (cur - w).T
            check(np.isfinite(z).all(), "Readout overflow")
            raw = z.argmax(1)
            bad = np.flatnonzero(good & (raw != y))
            stats[name + "/raw"] = len(bad)
            for i in bad:
                pos, neg = y[i], raw[i]
                m = np.zeros_like(w)
                m[pos], m[neg] = f[i], -f[i]
                margin = max(
                    x[i, pos] - x[i, neg] for x in (a, b, c) if x[i].argmax() == pos
                )
                constrain(
                    m, z[i, neg] - z[i, pos] + max(1.0e-6, min(0.001, 0.25 * margin))
                )
            if preserve_confidence:
                old, _ = sensitivity(a, **settings)
                score, g = sensitivity(z, **settings)
                for t in (0.6, 0.8, 0.97):
                    changed = (score >= t) != (old >= t)
                    if t != 0.97:
                        changed &= r >= 2.5
                    if allow:
                        changed[list(allow)] = False
                    stats[name + "/threshold " + str(t)] = int(changed.sum())
                    for i in np.flatnonzero(changed):
                        direction = 1 if old[i] >= t else -1
                        constrain(
                            direction * np.outer(g[i], f[i]),
                            abs(score[i] - t) + min(0.0001, 0.3 * abs(old[i] - t)),
                        )
            for kind, ix, goal, gain in duties:
                changed = np.argwhere(route(z[ix], r[ix], **settings) != goal[ix])
                stats[name + "/layout " + kind] = len(changed)
                for page, slot in changed:
                    idx = ix[page]
                    i = idx[slot]
                    ref = b if gain[i] else a
                    n, margin, pivot = boundary(
                        z[idx],
                        ref[idx],
                        r[idx],
                        slot,
                        goal[i],
                        f[idx],
                        return_offset=True,
                        **settings,
                    )
                    constrain(n, pivot + margin)
        history.append(
            dict(violations=sum(stats.values()), counts=stats, cuts=len(cuts))
        )
        if verbose:
            print("Iteration", step, sum(stats.values()), len(cuts))
        if not any(stats.values()):
            return cur.astype(store), dict(
                history=history,
                training=[row[0] for row in datasets],
                allowed={row[0]: sorted(row[-1]) for row in datasets},
            )
        if step == steps:
            break
        cur = w + project_cuts(cuts, rhs).reshape(w.shape) @ inv
    raise ValueError("No joint readout survived the stored decision checks")


def fit(folder, first, out, *, names=None, eligible=None, **options):
    """Read manifest.json and named NPZs. Recheck a prior selection from fit.json and write a fresh folder."""
    folder, first = Path(folder), Path(first)
    previous = inside(first, "fit.json")
    manifest = inside(folder, "manifest.json")
    groups = load(manifest)["files"]
    if names is None:
        names = list(groups)
    check(
        type(names) in (list, tuple)
        and names
        and len(set(names)) == len(names)
        and set(names) <= set(groups),
        "Choose distinct training group names",
    )
    pick = load(previous)["selected"]
    path = inside(first, pick["file"])
    check(hashfile(path) == pick["sha"], "Input drift")
    prior = np.load(path, allow_pickle=False)
    if eligible is None:
        eligible = ["blind"] if "blind" in names else [names[0]]
    sources = {k: cache(folder, k) for k in names}
    if (
        "mapping" not in options
        and "blind" in names
        and sources[names[0]]["w"].shape[0] == 7
    ):
        options["mapping"] = "scripts"
    new, info = fit_arrays(sources, eligible, prior=prior, **options)
    w = sources[names[0]]["w"]
    with publish_dir(Path(out)) as dest:
        path = dest / "step0.npy"
        np.save(path, new)
        note = dict(
            selected=dict(
                file=path.name,
                sha=hashfile(path),
                moved=int((new != w).sum()),
                norm=float(np.linalg.norm(new - w)),
                history=info["history"],
            ),
            cache=groups[names[0]]["cache"],
            sources=hashfile(manifest),
            training=info["training"],
            prior=hashfile(previous),
            allowed=info["allowed"],
        )
        json_new(dest / "fit.json", note)
    return note


def stage(project, target, sources, eligible, *, parent="base", inputs=None, **options):
    """Fit and commit a reversible readout only if its actual decoded bytes reproduce the tested matrix."""
    original = project.read(target, parent)
    check(
        all(np.array_equal(v["w"], original) for v in sources.values()),
        "Checkpoint differs from development cache",
    )
    if "storage" not in options:
        options["storage"] = original.dtype if original.dtype.kind == "f" else "float32"
    new, info = fit_arrays(sources, eligible, **options)
    check(not np.array_equal(new, original), "No measured weight change")
    exclude = training_keys(
        [row for data in sources.values() for row in np.asarray(data["f"]).tolist()]
    )
    if inputs is not None:
        check(
            set(inputs) == set(sources)
            and all(len(inputs[k]) == len(sources[k]["f"]) for k in sources),
            "Supply each original training input",
        )
        exclude = sorted(
            set(exclude)
            | set(training_keys([row for k in sources for row in inputs[k]]))
        )
    recipe = dict(
        label="Guarded shared readout",
        exclude=exclude,
        edits=[dict(op="set", target=target, value=new)],
    )

    def verify(pending):
        check(
            np.array_equal(pending.read(target), new),
            "Stored weight differs from the tested readout",
        )
        return True

    revision = project.stage(recipe, parent=parent, validate=verify)
    return dict(revision=revision, **info)


def from_plan(project, plan, *, parent="base", source_dir=None):
    """Read relative development caches and options from a JSON file, then stage a revision."""
    from workshop_core.common import keys

    if isinstance(plan, (str, Path)):
        path = Path(plan)
        plan = load(path)
        if source_dir is None:
            source_dir = path.resolve().parent
    keys(
        plan,
        ["target", "sources", "eligible"],
        [
            "pages",
            "mapping",
            "rare",
            "fallback",
            "storage",
            "size",
            "seed",
            "steps",
            "preserve_confidence",
            "inputs",
        ],
        label="vote repair",
    )
    check(source_dir is not None, "Choose the data directory")
    refs = plan["sources"]
    check(type(refs) is dict and refs, "Supply named NPZ caches")
    sources = {}
    files = {}
    for name, source in refs.items():
        if type(source) is str:
            source = {"file": source}
        keys(source, ["file"], ["sha256"], label="cache")
        file = inside(source_dir, source["file"])
        files[name] = hashfile(file)
        check(source.get("sha256", files[name]) == files[name], "Data digest mismatch")
        with np.load(file, allow_pickle=False) as z:
            check(
                len(z.files) == len(set(z.files))
                and set("abyfwu") | {"ratio"} <= set(z.files),
                "Missing or repeated cache column",
            )
            sources[name] = {k: z[k] for k in (*"abyfwu", "ratio")}
        check(hashfile(file) == files[name], "Cache changed while opening")
    result = stage(
        project,
        plan["target"],
        sources,
        plan["eligible"],
        parent=parent,
        **{k: v for k, v in plan.items() if k not in ("sources", "eligible", "target")},
    )
    return dict(result, development_sha256=files)


__all__ = ["sensitivity", "causes", "fit_arrays", "fit", "stage", "from_plan"]
