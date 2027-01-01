"""Record local evidence ordering and hashes. This is a reproducibility receipt, not third-party attestation."""

import argparse
import json
from pathlib import Path

from cross_predict import digest, read


def receipt(folder):
    keys = [
        "config.json",
        "run-0.json",
        "run-1.json",
        "run-2.json",
        "forecast.json",
        "quality.json",
        "run-3.json",
    ]
    return {
        k: {
            "sha256": digest(folder / k),
            "modified_ns": (folder / k).stat().st_mtime_ns,
        }
        for k in keys
    }


def verify(folder):
    timing = read(folder / "receipt.json")
    expected = receipt(folder)
    if set(timing) != set(expected) or any(
        timing[k]["sha256"] != expected[k]["sha256"] for k in timing
    ):
        raise ValueError("Cross-model evidence changed")
    ts = {k: v["modified_ns"] for k, v in timing.items()}
    return all(
        max(ts[f"run-{j}.json"] for j in range(3)) <= ts[k] < ts["run-3.json"]
        for k in ("forecast.json", "quality.json")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    with (args.folder / "receipt.json").open("x") as f:
        json.dump(receipt(args.folder), f, indent=1)
    print("Recorded before final output file", verify(args.folder))
