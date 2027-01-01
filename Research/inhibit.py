"""Only inhibit overcorrection. Preserve all previously earned gains on the fitting panels."""

from counterpath import FRESH, fit, panel, tally
from repairs import windows
from study import SEEDS, file_hash, predict, read, restore, setup, store

RESERVE = ("bible-kjv", "chesterton-thursday")


def run(folder):
    models = read(folder / "selfrepair/seal.json")["models"]
    for seed in SEEDS:
        p = folder / f"selfrepair/{seed}/inhibition.json"
        if not p.exists():
            store(p, fit(folder, seed, ("inhibit",)))
        models[str(seed)]["inhibit"] = read(p)["inhibit"]["checkpoint"]
    lock = folder / "selfrepair/last-lock.json"
    store(
        lock, {"models": models, "test": RESERVE, "other": FRESH, "primary": "inhibit"}
    )
    scores = {}
    for pair in (*FRESH, RESERVE):
        x, y = windows(folder, pair, 32)
        summary = {}
        for s in SEEDS:
            node = read(folder / "evaluation/rectified-lock.json")["models"][str(s)]
            native, delta = panel(restore(folder, node["rectified"]), x)
            summary[s] = {
                k: tally(native, native + delta, predict(restore(folder, r), x), y)
                for k, r in models[str(s)].items()
            }
        scores["+".join(pair)] = summary
        print("Checked", pair, flush=True)
    store(folder / "selfrepair/last.json", {"lock": file_hash(lock), "scores": scores})


if __name__ == "__main__":
    run(setup(__doc__))
