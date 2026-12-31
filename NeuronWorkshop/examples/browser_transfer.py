"""Move the frozen digit study and its original evidence into the offline Studio.

Run halves.py prepare and score first. Keep the resulting ZIP private.
Every native report has its exact input panel, including the correct labels.
This example checks and packages existing work. It does not fit any weights.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from workshop_core import Project, workspace
from workshop_core.common import digest, load, pretty, require
from workshop_core.studio import Studio


def prepare(experiments, results, output, registration, seed=None):
    experiments = Path(experiments).resolve()
    results = Path(results).resolve()
    registration_data = load(experiments / "registration.json")
    reference = load(results / "results.json")
    require(
        reference["registration"] == digest(registration_data) == registration,
        "Supply the original registration ID",
    )
    arms = {v["seed"]: v for v in reference["arms"]}
    wanted = [s["seed"] for s in registration_data["arms"]]
    require(
        set(wanted) == set(arms) and len(wanted) == len(arms), "Unexpected set of seeds"
    )
    require(seed is None or seed in arms, "Unknown seed")
    with tempfile.TemporaryDirectory() as tmp:
        studio = Studio(Path(tmp) / "Digits")
        made = []
        for row in registration_data["arms"]:
            number = row["seed"]
            if seed is not None and number != seed:
                continue
            directory = experiments / str(number)
            host = Project(
                directory / "weave" / "combined.onnx",
                directory / "history",
                create=False,
            )
            require(row["base"] == host.base_id, "Different source model")
            reports = {}
            for side in ("left", "right"):
                native = load(results / f"{number}-{side}.json", limit=512 << 20)
                expected = arms[number]["outputs"][side]
                require(native["id"] == expected["report"], "Different native report")
                reports["Native " + side] = (
                    native,
                    dict(type="onnx", output="output." + side),
                )
            made.append(
                workspace.add_project(
                    studio,
                    host,
                    row["revision"],
                    name=f"Digits {number}",
                    reports=reports,
                )
            )
        return dict(**workspace.save(studio.root, output), experiments=made)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiments", type=Path, help="folder containing registration.json"
    )
    parser.add_argument(
        "results",
        type=Path,
        help="folder containing results.json and the scored evidence",
    )
    parser.add_argument("output", type=Path, help="new private workspace ZIP")
    parser.add_argument(
        "--registration", required=True, help="digest printed when you froze the models"
    )
    parser.add_argument("--seed", type=int, help="pack a single seed")
    print(pretty(prepare(**vars(parser.parse_args()))))
