"""Run the pinned native evidence on Linux from a staged workspace. Never send credentials."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import wsp_crossrun
import wsp_native
from wsp_deck import sha
from wsp_history import History
from wsp_splice import BASE, LABEL, qwen
from wsp_verdict import read, require

root = Path.cwd()
models = root / "models"
pool = root / "pool"
ai = root / "ai"


def prepare():
    ref = read(root / "deck/reference.json")
    for tag, cfg in ref.items():
        for name, digest in cfg["weights"].items():
            if name == BASE:
                continue
            f = root / "weights" / name
            require(sha(f) == digest, "adapter mismatch " + name)
            if tag == "q0":
                p = ai / "wsp_tools" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    p.write_bytes(f.read_bytes())
                require(sha(p) == digest, "baseline")
            else:
                h = History(pool / ("qpool" if tag.startswith("q") else "inkpool"))
                try:
                    h.save(f.stem, f.read_bytes(), "Pinned parent", suffix=f.suffix)
                except FileExistsError:
                    require(h.model(f.stem) == f.read_bytes(), "history mismatch")
    for file, expected in [
        ("wsp_native.py", read(root / "state/manifest.json")["driver"]),
        ("wsp_crossrun.py", read(root / "trials/q.json")["driver"]),
    ]:
        require(sha(root / file) == expected, "driver mismatch")


def run(folder, tag, suite, **kw):
    target = root / folder / tag
    if target.exists():
        if (target / "receipt.json").exists():
            return
        target.rename(root / ("unfinished-" + folder + "-" + tag + "-" + str(time.time_ns())))
    args = SimpleNamespace(
        ai=ai, models=models, pool=pool, out=root / folder, suite=root / suite, **kw
    )
    driver = wsp_crossrun if folder == "trials" else wsp_native
    if tag.startswith("i"):
        # Linux Inkling uses a detached, blocking getline reader. Flush QUIT
        # and signal EOF before waiting, after all generation has finished.
        import importlib

        original = Path(driver.__file__)
        variant = original.with_stem(original.stem + "_eof")
        needle = b"                    proc.wait(timeout=20)"
        source = original.read_bytes()
        require(source.count(needle) == 1, "unknown native shutdown")
        patched = source.replace(needle, b"                    proc.stdin.close()\n" + needle)
        if not variant.exists():
            with variant.open("xb") as stream:
                stream.write(patched)
        require(variant.read_bytes() == patched, "unexpected alternate driver")
        importlib.invalidate_caches()
        driver = importlib.import_module(variant.stem)
    driver.trial(args, tag)
    print("completed", folder, tag, flush=True)


def trialset(fam):
    for t in read(root / "trials" / (fam + ".json"))["order"]:
        run("trials", fam + t, "deck/b.json" if t.endswith("b") else "deck/a.json")


def probe_q():
    compiler = qwen(pool, models, root / "deck")
    variants = root / "variants"
    variants.mkdir(exist_ok=True)
    for folder, suite, prefix, manifest in [
        ("ablation", "panel.json", "q3m", "ablation/manifest.json"),
        ("transfer", "transfer/questions.json", "q3t", "transfer/plan.json"),
    ]:
        plan = read(root / manifest)
        for k in plan["order"]:
            path = root / "cube_recipes" / (k + ".json")
            require(sha(path) == plan["recipes"][k], "recipe changed")
            rec = read(path)
            p = (
                models / "Qwen4-35B-A3B" / BASE
                if k == "0"
                else variants
                / (LABEL + ".safetensors" if k == "full" else "mask" + k + ".safetensors")
            )
            if not p.exists():
                compiler.restore(rec, p)
            run(folder, prefix + k, suite, loop=p, loop_digest=rec["sha256"])


def probe_i():
    for tag in ("i0stock", "i3stock"):
        run("stock", tag, "state/cases.json")
    for folder, exe in [("split", "splitbin"), ("state", "benchbin")]:
        for t in read(root / "state/manifest.json")["order"]:
            run(folder, "i" + t, "state/cases.json", bench=t[1:], binary=root / exe)


if __name__ == "__main__":
    require((root / "bases.ready").read_text() == "verified", "base hashes not confirmed")
    prepare()
    for phase in sys.argv[1:]:
        if phase == "cube":
            probe_q()
        elif phase == "isolation":
            probe_i()
        elif phase in ("i", "q"):
            trialset(phase)
        else:
            raise ValueError(phase)
        print("FINISHED", phase, flush=True)
