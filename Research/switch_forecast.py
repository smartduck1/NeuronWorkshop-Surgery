"""Grade-free inference for an old/new score pair. Train once on separate labeled examples."""

from __future__ import annotations

import numpy as np
from deep_data import arguments, digest_items, roster, train_y
from risk import estimate, fit, grades
from scipy.special import softmax
from study import file_hash, read, store

VIEWS = {
    "confidence": (),
    "internal": ("early", "late", "decoder"),
    "language": ("flan",),
    "text": ("lexical",),
    "all": ("early", "late", "decoder", "flan", "lexical"),
}
POLICY = {
    "primary": "full",
    "predictor": "all",
    "internal": "internal",
    "minimum": 0.8,
    "rule": "Call gain or loss only if that category has probability at least 0.80. Report all others as undecided.",
    "budget": 0.2,
    "net": "sum(P(gain)-P(loss)) over all changed positions",
    "classes": ["neither", "loss", "gain"],
    "split": "risk labels only. Distinct panel headlines, deduplicated before training.",
    "prospective": ["blind", "reserve"],
    "control": "confidence",
    "rank": "top 20% of switches by loss probability",
}


def available(folder, key):
    return [
        folder / f"transform/{key}-preview.json",
        folder / f"external/{key}.json",
        folder / f"external/{key}-lexical.json",
        folder / f"external/{key}-probes.json",
    ]


def evidence(folder, key):
    paths = available(folder, key)
    a, b, c, d = [read(p) for p in paths]
    if len({r["items"] for r in (a, b, c, d)}) != 1:
        raise ValueError("Independent input views do not align")
    aux = {"flan": b["scores"], "lexical": c["scores"], **d["scores"]}
    return (
        {k: np.asarray(v) for k, v in a["scores"].items()},
        {k: np.asarray(v) for k, v in aux.items()},
        a["items"],
    )


def compare(scores, old, new):
    prob = softmax(scores, axis=1)
    i = np.arange(len(old))
    a, b = prob[i, old], prob[i, new]
    q = scores[i, new] - scores[i, old]
    other = prob.copy()
    other[i, old] = 0
    other[i, new] = 0
    return np.column_stack(
        (
            a,
            b,
            q,
            np.clip(q, -2, 2),
            other.max(1),
            -(prob * np.log(prob + 1e-30)).sum(1),
        )
    )


def features(before, after, aux, names):
    if before.ndim != 2 or before.shape != after.shape or before.shape[1] < 2:
        raise ValueError("Expected matched class scores")
    for value in [before, after, *[aux[k] for k in names]]:
        if value.shape != before.shape or not np.isfinite(value).all():
            raise ValueError("Nonfinite or misaligned evidence")
    left = before.argmax(1)
    right = after.argmax(1)
    ix = np.flatnonzero(left != right)
    a, b = left[ix], right[ix]
    feats = [compare(s[ix], a, b) for s in [before, after, *[aux[k] for k in names]]]
    return ix, np.column_stack(feats)


def train(before, candidates, aux, y, views=VIEWS):
    if (
        len(y) != len(before)
        or y.ndim != 1
        or (y < 0).any()
        or (y >= before.shape[1]).any()
    ):
        raise ValueError("One training answer per row is required")
    result = {}
    for name, inputs in views.items():
        xx = []
        yy = []
        for after in candidates:
            # Mirror orientation so a preference does not come from the old/new order alone.
            for l, r in ((before, after), (after, before)):
                ix, f = features(l, r, aux, inputs)
                xx.append(f)
                yy.append(grades(l[ix].argmax(1), r[ix].argmax(1), y[ix]))
        if not sum(map(len, yy)):
            raise ValueError("No changes to learn from")
        result[name] = {
            "views": list(inputs),
            "coefficients": fit(np.vstack(xx), np.concatenate(yy)),
        }
    return result


def forecast(before, after, aux, trained):
    """No labels accepted. Return locations and three probabilities per proposed change."""
    names = trained["views"]
    ix, x = features(before, after, aux, names)
    if not len(ix):
        return ix, np.empty((0, 3))
    _, y = features(after, before, aux, names)
    direct = estimate(trained["coefficients"], x)
    swapped = estimate(trained["coefficients"], y)[:, [0, 2, 1]]
    return ix, (direct + swapped) * 0.5


def predict_panel(folder, key, coeff):
    candidates, aux, items = evidence(folder, key)
    before = candidates.pop("base")
    table = {}
    for name, after in candidates.items():
        variants = {}
        for family, rule in coeff.items():
            ix, p = forecast(before, after, aux, rule)
            variants[family] = p.tolist()
        table[name] = {
            "ix": ix.tolist(),
            "new": after[ix].argmax(1).tolist(),
            "prob": variants,
        }
    return {
        "items": items,
        "before": before.argmax(1).tolist(),
        "edits": table,
        "inputs": {f.name: file_hash(f) for f in available(folder, key)},
    }


def run(a):
    f = a.folder
    train_items = roster(f)["risk"]
    y = train_y(f, train_items).numpy()
    logits, aux, key = evidence(f, "risk")
    if key != digest_items(train_items):
        raise ValueError("Calibration mismatch")
    before = logits.pop("base")
    rules = train(before, list(logits.values()), aux, y)
    pre = f / "transform/policy.json"
    store(
        pre,
        {
            "rules": rules,
            "policy": POLICY,
            "trained_on": key,
            "n": len(y),
            "prior": file_hash(f / "transform/fit.json"),
            "source": {p.name: file_hash(p) for p in available(f, "risk")},
        },
    )
    paths = {}
    for panel in POLICY["prospective"]:
        dst = f / f"transform/{panel}-forecast.json"
        table = predict_panel(f, panel, rules)
        store(dst, {"policy": file_hash(pre), **table})
        paths[panel] = file_hash(dst)
        q = np.array(table["edits"]["full"]["prob"]["all"])
        print(
            panel,
            "switches",
            len(q),
            "predicted totals",
            q.sum(0).round(1),
            "calls",
            np.sum(q >= 0.8, 0),
            flush=True,
        )
    store(f / "transform/sealed.json", {"plans": paths, "policy": file_hash(pre)})


if __name__ == "__main__":
    run(arguments(__doc__))
