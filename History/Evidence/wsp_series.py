"""Execute the locked deck, each arm in its own native process with separate cache."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from wsp_deck import sha, write


def run(args):
    import wsp_crossrun

    deck = args.deck.resolve()
    plan = json.loads((deck / "plan.json").read_bytes())
    if sha(deck / "plan.json") != args.digest:
        raise ValueError("plan has changed")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for family in args.families:
        staging = args.models.resolve()
        if args.staged:
            import time

            started = time.monotonic()
            while not (staging.parent / (family + ".ready")).exists():
                if time.monotonic() - started > 900:
                    raise TimeoutError("staging")
                time.sleep(2)
        model = staging / plan["families"][family]
        bases = {
            name: sha(model / name)
            for name in plan["bases"]
            if name.startswith(plan["families"][family])
        }
        if not bases or any(plan["bases"][name] != val for name, val in bases.items()):
            raise ValueError("wrong base")
        write(
            out / (family + ".json"),
            dict(
                plan=args.digest,
                bases=bases,
                driver=sha(Path(wsp_crossrun.__file__)),
                order=plan["run_order"],
            ),
        )
        for t in plan["run_order"]:
            order = plan["schedule"][t[-1]]
            path = deck / (order + ".json")
            if sha(path) != plan["orders"][order]:
                raise ValueError("deck changed")
            a = SimpleNamespace(
                ai=args.ai.resolve(),
                out=out,
                models=staging,
                pool=args.pool.resolve(),
                suite=path,
            )
            if boundary := getattr(args, "before_gpu", None):
                boundary()
            wsp_crossrun.trial(a, family + t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("digest")
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--out", type=Path, default=Path("trials"))
    p.add_argument("--families", nargs="+", choices=["i", "q"], default=["i", "q"])
    p.add_argument("--staged", action="store_true")
    from wsp_capacity import parse

    run(parse(p))
