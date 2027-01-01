"""Recover all intermediate weights from the prior single-growth confirmation study."""

from study import PAIR, ROOT, SEEDS, chain_module, corpus, freeze, read, setup, store

# isort: split
from bench import tests, train
from confirm import changes
from retention import attempt


def replay(folder, seed, d, ref):
    entries = []

    def capture(step, m):
        entries.append(
            {"step": step, **freeze(folder, m, f"history/{seed}/step{step:03d}")}
        )

    base = train(d, seed)
    if tests(base, d) != ref["base"]:
        raise ValueError(
            "Different base measurements. Compare the runtime to the recorded environment."
        )
    entries.append({"step": -1, **freeze(folder, base, f"history/{seed}/original")})
    outcome, selected = attempt(
        base, d, seed, "split", False, 3, return_candidate=True, observe=capture
    )
    expected = ref["split_all_anchor"]
    counts = {k: changes(base, selected, d[k + "_test"]) for k in ("old", "new")}
    if (
        outcome["test"] != expected["test"]
        or outcome["chosen_step"] != expected["chosen_step"]
        or counts != expected["changes"]
        or outcome["trace"] != expected["trace"]
    ):
        raise ValueError("Independent replication differed from the original records")
    return {
        "seed": seed,
        "changes": counts,
        "entries": entries,
        "chosen": outcome["chosen_step"],
    }


def run(folder):
    trace, sha = chain_module()
    print("Workshop Chain Trace", trace.__name__, sha[:12], flush=True)
    d = corpus(folder, pair=PAIR)
    refs = read(ROOT / "lab/evidence/confirm.json")["runs"]
    for seed in SEEDS:
        file = folder / f"history/{seed}/manifest.json"
        if file.exists():
            continue
        store(file, replay(folder, seed, d, refs[str(seed)]))
        print("replicated", seed, flush=True)


if __name__ == "__main__":
    run(setup(__doc__))
