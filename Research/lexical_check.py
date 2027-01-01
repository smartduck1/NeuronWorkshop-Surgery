"""Train an independent headline reference, using only the disjoint remainder of the training split."""

from deep_data import arguments, digest_items, roster, train_y
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from study import store


def run(a):
    parts = roster(a.folder)
    examples = parts["reference"]
    print("Reference training examples", len(examples), flush=True)
    train = [t for _, t in examples]
    target = train_y(a.folder, examples).numpy()
    views = [
        TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200000
        ),
        TfidfVectorizer(
            ngram_range=(3, 5),
            analyzer="char_wb",
            min_df=3,
            max_features=150000,
            sublinear_tf=True,
        ),
    ]
    x = hstack([v.fit_transform(train) for v in views], format="csr")
    model = SGDClassifier(
        loss="log_loss",
        alpha=0.000012,
        random_state=64321,
        tol=None,
        max_iter=20,
        n_jobs=1,
    )
    model.fit(x, target)
    for p in ("risk", "blind", "reserve", "future"):
        items = parts[p]
        z = hstack([v.transform([t for _, t in items]) for v in views], format="csr")
        result = model.decision_function(z)
        store(
            a.folder / f"external/{p}-lexical.json",
            {
                "train_n": len(examples),
                "train": digest_items(examples),
                "items": digest_items(items),
                "scores": result.tolist(),
            },
        )


if __name__ == "__main__":
    run(arguments(__doc__))
