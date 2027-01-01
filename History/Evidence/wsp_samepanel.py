"""Repeat the isolation panel using the untouched deployed Inkling executable, including normal prompt reuse."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from wsp_carryover import evaluate, panel
from wsp_deck import sha, write
from wsp_equivalence import regrade
from wsp_verdict import batch, deck_data, read, require


def run(a):
    import wsp_native

    plan, _, _ = deck_data(a.deck)
    model = next(k for k in plan["bases"] if k.startswith("Inkling"))
    require(
        sha(a.models / plan["families"]["i"] / model) == plan["bases"][model], "model changed"
    )
    rows = panel(a.deck)
    require(read(a.suite) == rows, "mismatched prompt schedule")
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    write(
        root / "manifest.json",
        dict(
            driver=sha(Path(wsp_native.__file__)), base=plan["bases"][model], suite=sha(a.suite)
        ),
    )
    for profile in ["0", "3"]:
        if before := getattr(a, "before_gpu", None):
            before()
        args = SimpleNamespace(
            ai=a.ai.resolve(),
            out=root,
            pool=a.pool.resolve(),
            models=a.models.resolve(),
            suite=a.suite.resolve(),
        )
        wsp_native.trial(args, "i" + profile + "stock")


def replay(deck, suite, root, grader=regrade):
    plan, ref, _ = deck_data(deck)
    rows = panel(deck)
    require(read(suite) == rows, "unexpected schedule")
    require(
        read(root / "manifest.json")
        == dict(
            driver=sha(Path(__file__).with_name("wsp_native.py")),
            base=next(v for k, v in plan["bases"].items() if k.startswith("Inkling")),
            suite=sha(suite),
        ),
        "control configuration",
    )
    runs = {
        n + "stock": batch(root / ("i" + n + "stock"), dict(ref["i" + n], suite=sha(suite)), rows)
        for n in ["0", "3"]
    }
    verified, accepted = grader(rows, runs)
    return dict(arms=evaluate(rows, verified), accepted=accepted)


if __name__ == "__main__":
    from wsp_capacity import parse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "report"))
    p.add_argument("--models", type=Path)
    p.add_argument("--pool", type=Path)
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--suite", type=Path, default=Path("state/cases.json"))
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--out", type=Path, default=Path("stock"))
    p.add_argument("--report", type=Path, default=Path("stock.json"))
    a = parse(p)
    if a.action == "run":
        run(a)
    else:
        write(a.report, replay(a.deck, a.suite, a.out))
