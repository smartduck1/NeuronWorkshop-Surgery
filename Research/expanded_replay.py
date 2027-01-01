"""Validate the full 5,933 decisions on a fresh copy of the T5 parent. Grade a further title sample separately."""

import torch
from deep_data import arguments, batches, digest_items, real, roster, text_for
from deep_fit import EDIT, install, restore_delta
from prospective import build, grid, load
from study import file_hash, read, store
from verdict import check


def run(a):
    p = a.folder / "transform"
    lock = read(p / "expanded-policy.json")
    ds = roster(a.folder)
    prev = read(p / "guard-preview.json")["panels"]
    patch = restore_delta(a.folder, lock["weights"])
    guesses = {}
    for k in lock["protected"]:
        r = read(p / f"features-{k}.json")
        h = restore_delta(a.folder, r["record"])
        q = (h["y"] + h["x"] @ patch[EDIT[-1]].T) @ h["head"].T
        check(digest_items(ds[k]) == r["items"] == prev[k]["items"], "Wrong cases")
        guesses[k] = q.argmax(1).tolist()
    store(
        p / "expanded-preview.json",
        {"lock": file_hash(p / "expanded-policy.json"), "guesses": guesses},
    )
    tok, m, c, d = load(a)
    install(m, build(d, grid()["mix17"]))
    install(m, patch)
    for key, predictions in guesses.items():
        path = p / f"expanded-{key}.json"
        if path.exists():
            continue
        actual = torch.cat(
            [real(m, *b, c) for b in batches(tok, text_for(ds[key]), 37)]
        )
        votes = actual.argmax(1).tolist()
        check(
            torch.isfinite(actual).all() and votes == predictions, "Changed decisions"
        )
        y = read(p / f"guard-{key}.json")["truth"]
        lost = [i for i in lock["protected"][key] if y[i] != votes[i]]
        store(
            path,
            {
                "lock": file_hash(p / "expanded-preview.json"),
                "actual": votes,
                "lost": lost,
            },
        )
        print(
            "Stock model",
            key,
            len(votes),
            "lost",
            len(lost),
            "right",
            sum(a == b for a, b in zip(votes, y, strict=True)),
            flush=True,
        )
        check(not lost, "Failed to retain all protected answers")


if __name__ == "__main__":
    run(arguments(__doc__))
