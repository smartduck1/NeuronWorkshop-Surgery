"""Freeze all topic forecasts on a third set of documents before grading any of them."""

import numpy as np
from conserved import assess, distribution, train_evidence
from deep_data import arguments, digest_items, model, roster, train_y
from deep_fit import install, restore_delta
from depth_probes import apply, collect
from study import file_hash, read, store
from switch_forecast import forecast
from verdict import check

METHODS = {
    "confidence": ["base", "full"],
    "internal": ["early", "late", "decoder"],
    "lexical": ["lexical"],
    "all": ["early", "late", "decoder", "flan", "lexical"],
}


def inputs(folder, k):
    files = [
        folder / f"external/{k}{suffix}.json"
        for suffix in ("-internal", "", "-lexical")
    ] + [folder / f"transform/{k}-preview.json"]
    internal, flan, lexical, main = [read(path) for path in files]
    check(
        len({v["items"] for v in (internal, flan, lexical, main)}) == 1,
        "Inconsistent item hashes",
    )
    source = {
        **internal["scores"],
        "flan": flan["scores"],
        "lexical": lexical["scores"],
        **main["scores"],
    }
    return (
        {k: np.array(v) for k, v in source.items()},
        main,
        {p.name: file_hash(p) for p in files},
    )


def run(a):
    f = a.folder
    parts = roster(f)
    y = train_y(f, parts["risk"]).numpy()
    training, cal, train_sources = inputs(f, "risk")
    check(cal["items"] == digest_items(parts["risk"]), "Calibration inputs changed")
    models = {k: train_evidence(training, v, y) for k, v in METHODS.items()}
    proto = f / "transform/second-policy.json"
    store(
        proto,
        {
            "policy": {
                "minimum": 0.8,
                "budget": 0.2,
                "primary": "full",
                "predictor": "all",
                "control": "original",
                "low_risk": "keep proposed change unless P(loss) > P(gain)",
                "evaluation": "fresh 2048, select best proposal by expected net change, ties favor original order",
            },
            "models": models,
            "sources": train_sources,
            "policy_v1": file_hash(f / "transform/policy.json"),
        },
    )
    data, table, test_sources = inputs(f, "future")
    check(table["items"] == digest_items(parts["future"]), "Trial order mismatch")
    original = read(f / "transform/policy.json")["rules"]["all"]
    path = f / "external/future-probes.json"
    if not path.exists():
        tok, m, c = model(a.t5)
        parent = read(f / "transform/fit.json")["parent"]["weights"]
        install(m, restore_delta(f, parent))
        w = restore_delta(f, read(f / "external/risk-probes.json")["probes"])
        acts = collect(m, tok, c, parts["future"])
        store(
            path,
            {
                "items": table["items"],
                "scores": {k: v.tolist() for k, v in apply(acts, w).items()},
            },
        )
    prior = read(path)
    check(prior["items"] == table["items"], "Prior evidence mismatch")
    aux = {
        **{k: np.array(v) for k, v in prior["scores"].items()},
        "flan": data["flan"],
        "lexical": data["lexical"],
    }
    test_sources[path.name] = file_hash(path)
    p = {k: distribution(data, spec) for k, spec in models.items()}
    before = data["base"].argmax(1)
    plans = {}
    for name in table["scores"]:
        if name == "base":
            continue
        after = data[name].argmax(1)
        ix, q = forecast(data["base"], data[name], aux, original)
        results = {"original": q.tolist()}
        for label, prob in p.items():
            j, probabilities = assess(prob, before, after)
            check(np.array_equal(ix, j), "Position mismatch")
            results[label] = probabilities.tolist()
        plans[name] = {"ix": ix.tolist(), "new": after[ix].tolist(), "prob": results}
        print(
            name,
            len(ix),
            "forecast net",
            round(float((probabilities[:, 2] - probabilities[:, 1]).sum()), 2),
            flush=True,
        )
    store(
        f / "transform/future-forecast.json",
        {
            "policy": file_hash(proto),
            "before": before.tolist(),
            "items": table["items"],
            "inputs": test_sources,
            "edits": plans,
        },
    )


if __name__ == "__main__":
    run(arguments(__doc__))
