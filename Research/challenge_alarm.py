"""Independent title evidence for cases where the internal teacher agrees with a bad edit. Tested without labels for the new sample."""

import numpy as np
from conserved import distribution, train_evidence
from deep_data import arguments, digest_items, roster, train_y
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from study import file_hash, read, store


def heldout(ds):
    return ds["reference"][32000:34048]


def blend(original, other):
    # Geometric pooling weights are fitted only on the original calibration examples.
    return {
        "internal": np.log(np.asarray(original).clip(1e-12)),
        "independent": np.asarray(other),
    }


def run(a):
    f = a.folder
    p = f / "transform"
    ds = roster(f)
    h = heldout(ds)
    cal = ds["risk"]
    train = ds["reference"][:28000]
    predict = lexical(f, train)
    return calibrate(f, ds, h, cal, train, p, predict)


def lexical(f, train):
    v = [
        TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=80000
        ),
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=3,
            max_features=70000,
        ),
    ]
    texts = [t for _, t in train]
    X = hstack([item.fit_transform(texts) for item in v], format="csr")
    m = SGDClassifier(
        loss="log_loss",
        alpha=0.000025,
        random_state=5601,
        tol=None,
        max_iter=22,
        n_jobs=1,
    )
    m.fit(X, train_y(f, train).numpy())

    def predict(items):
        return m.decision_function(
            hstack([item.transform([t for _, t in items]) for item in v], format="csr")
        )

    return predict


def calibrate(f, ds, h, cal, train, p, predict):
    internal = read(p / "search-policy.json")["internal"]
    raw = read(f / "external/risk-internal.json")["scores"]
    q = distribution(raw, internal)
    mix = blend(q, predict(cal))
    rules = {
        k: train_evidence(mix, names, train_y(f, cal).numpy())
        for k, names in [
            ("independent", ["independent"]),
            ("both", ["internal", "independent"]),
        ]
    }
    settings = {
        "rules": rules,
        "train": digest_items(train),
        "cal": digest_items(cal),
        "n": len(h),
        "novel": digest_items(h),
        "search": digest_items(ds["search"]),
        "threshold": 0.8,
        "budget": 0.2,
        "plan": "compare the base, original, cautious, first and expanded on fresh titles. Evaluate alarms on parent to original and cautious to expanded.",
    }
    store(p / "alarm-plan.json", settings)
    store(
        p / "alarm-scores.json",
        {
            "lock": file_hash(p / "alarm-plan.json"),
            "search": predict(ds["search"]).tolist(),
            "novel": predict(h).tolist(),
        },
    )
    print("Locked", len(h), rules, flush=True)


if __name__ == "__main__":
    run(arguments(__doc__))
