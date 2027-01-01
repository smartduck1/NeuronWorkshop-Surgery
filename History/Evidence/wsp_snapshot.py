"""Create a usable offline review even when only part of the ablation matrix has completed."""

import argparse
from pathlib import Path

from wsp_bounds import audit
from wsp_calibrate import calibration
from wsp_equivalence import sensitivity
from wsp_health import audit as health
from wsp_report import render
from wsp_verdict import replay


def snapshot(root, source):
    deck = root / "deck"
    trials = root / "trials"
    paths = sorted(p.parent for folder in (trials, source) for p in folder.glob("*/receipt.json"))
    info = health(paths)
    bounds = audit(deck, root / "panel.json", root / "cube_recipes", source)
    return dict(
        strict=replay(deck, trials),
        semantic=sensitivity(deck, trials),
        calibration=calibration(deck, trials),
        count=info["rows"],
        timings=info,
        partial=bounds,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = p.parse_args()
    s = render(a.root, snapshot(a.root, a.source))
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(s)
