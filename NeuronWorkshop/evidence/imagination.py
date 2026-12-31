"""Recount synthetic task answers and the four visual contrast scores recorded on the research machine."""

import json, sys
from pathlib import Path

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent))
from neuronkit.causal import summarize


def recount(data):
    for name, panel in data.items():
        report = summarize(panel["boards"])
        if report != panel["report"]:
            raise ValueError("recount failed for " + name)
        print(
            name, "/", report["questions"], "questions and", report["boards"], "boards"
        )
        for k, d in report["runs"].items():
            print(
                " ",
                k,
                "correct",
                d["correct"],
                "both",
                d["both"],
                "wins",
                d["won"],
                "losses",
                d["lost"],
                "opposite from correct",
                d["flipped_from_correct"],
            )
        print("  state matches", json.dumps(report["signals"]))
        print("  first error", json.dumps(report["failures"]))
        print("  grouped changes", json.dumps(report.get("clusters", {})))
        if report["paired"]:
            print("  paired", dict(report["paired"]))
    return len(data)


if __name__ == "__main__":
    recount(json.loads((folder / "imagination.json").read_text(encoding="utf-8")))
