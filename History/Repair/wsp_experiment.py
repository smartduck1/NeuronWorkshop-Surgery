"""Execute isolated model comparisons from locked input suites on an already provisioned machine."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

from wsp_deck import sha, write
from wsp_history import publish
from wsp_review import review
from wsp_splice import qwen
from wsp_verdict import batch, read, require

import wsp_driver as driver
from wsp_coda import build

root = Path.cwd()


def args(folder, suite):
    return SimpleNamespace(
        ai=root / "ai",
        pool=root / "pool",
        models=root / "models",
        out=root / folder,
        suite=root / "suites" / (suite + ".json"),
    )


def run(a, key):
    path = a.out / key
    if not (path / "receipt.json").exists():
        if path.exists():
            path.rename(root / ("discard-" + key + str(time.time_ns())))
        driver.trial(a, key)
    cfg = read(path / "config.json")
    rows = read(a.suite)
    require(cfg["suite"] == sha(a.suite), "suite changed")
    data = batch(path, cfg, rows)
    bits = "".join(
        str(
            int(
                review(
                    c,
                    data[c["id"]]["answer"],
                    "length" if data[c["id"]]["status"] == "incomplete" else "stop",
                )[0]
            )
        )
        for c in rows
    )
    print("PASSLOG", a.out.name, key, bits, bits.count("1"), flush=True)


def qrun(folder, suite, specs):
    c = qwen(root / "pool", root / "models", root / "deck")
    for spec in specs:
        data, rec = build(c, spec)
        recipes = root / "recipes"
        recipes.mkdir(exist_ok=True)
        rp = recipes / (spec + ".json")
        if not rp.exists():
            write(rp, rec)
        require(read(rp) == rec, "recipe mismatch")
        a = args(folder, suite)
        loop = root / "variants" / (spec + ".safetensors")
        if not loop.exists():
            publish(loop, data)
        a.loop = loop
        a.loop_digest = rec["sha256"]
        run(a, ("q0" if spec == "orig" else "q3") + spec)


def irun(folder, suite, settings):
    for entry in settings:
        profile, exe, clock, ms, delay = entry
        a = args(folder, suite)
        a.executable = root / exe
        a.jitter = bool(delay)
        a.clock = clock
        if ms:
            a.ms = ms
            a.bench = "fixed"
            a.binary = a.executable
        run(
            a,
            "i"
            + profile
            + ("delay" if delay else "plain")
            + Path(exe).stem
            + (clock or "default")
            + str(ms),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    a = p.parse_args()
    require((root / "bases.ready").read_text() == "verified", "missing model files")
    plan = read(a.plan)
    for study in plan:
        require(
            sha(root / "suites" / (study["suite"] + ".json")) == study["digest"], "plan mismatch"
        )
        if study["family"] == "q":
            qrun(study["folder"], study["suite"], study["profiles"])
        elif study["family"] == "i":
            irun(study["folder"], study["suite"], study["profiles"])
        else:
            raise ValueError("unknown family")
    print("FINISHED", a.plan, flush=True)
