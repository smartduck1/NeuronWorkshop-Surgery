"""End-to-end replay of the selective, thresholded changes across every familiar panel."""

import torch
from anticipate import capture
from observations import load, panels, parent_refs
from preview import unpacked
from study import SEEDS, file_hash, predict, read, restore, setup, store


@torch.no_grad()
def run(folder, agreement=False):
    record = folder / (
        "forecast/agree-lock.json" if agreement else "forecast/selective-lock.json"
    )
    models = read(record)["models"]
    plan = read(
        folder
        / ("forecast/agree-plans.json" if agreement else "forecast/selective.json")
    )
    edits = plan["records"]
    scores = {}
    for name, x, y, _ in panels(folder):
        results = {}
        for s in SEEDS:
            checked = restore(folder, models[str(s)])
            parent = restore(folder, parent_refs(folder, s)[0])
            left = predict(parent, x).argmax(1)
            actual = predict(checked, x, 256).argmax(1)
            before = left.clone()
            predicted = left.clone()
            g = load(folder, name, s)
            before[g["pos"]] = g["after"]
            p = capture(checked, g)
            patches = edits[str(s)]["banks"] if agreement else [edits[str(s)]["patch"]]
            shifts = torch.stack(
                [
                    p.project(unpacked(checked.veto.weight.shape, patch))
                    for patch in patches
                ]
            )
            signs = torch.relu(shifts.amin(0) - plan["threshold"])
            predicted[g["pos"]] = p.forecast(signs)
            require = (left == y) | (before == y)
            if not torch.equal(actual, predicted) or (require & (actual != y)).any():
                raise ValueError("Selective preflight failed to match replay")
            results[s] = {
                "n": len(y),
                "required": int(require.sum()),
                "protected": int((require & (actual == y)).sum()),
                "changed": int((before != actual).sum()),
                "recovered": int(((left == y) & (before != y) & (actual == y)).sum()),
                "wins_retained": int(
                    ((left != y) & (before == y) & (actual == y)).sum()
                ),
            }
        scores[name] = results
        print(
            name, sum(t["required"] for t in results.values()), "verified", flush=True
        )
    store(
        folder
        / ("forecast/joint-closure.json" if agreement else "forecast/closure.json"),
        {"lock": file_hash(record), "scores": scores},
    )


if __name__ == "__main__":
    folder = setup(__doc__)
    torch.set_num_threads(3)
    run(folder)
