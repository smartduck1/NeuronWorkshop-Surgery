"""Prepare or run independent Windows replications without editing launchers or existing weights."""

import argparse, re
from pathlib import Path
from types import SimpleNamespace
from wsp_eval import registry, contrast, raw
from wsp_deck import sha, write
from wsp_verdict import read, require, batch
from wsp_review import review
from wsp_dose import restore
from wsp_splice import qwen, BASE, LABEL
from wsp_witness import confirm
from wsp_history import History
from wsp_report import verify


def panel(path):
    rows = read(path)
    require(isinstance(rows, list) and 0 < len(rows) <= 1000, "expected 1–1000 questions")
    seen = set()
    for x in rows:
        require(
            isinstance(x, dict)
            and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", x["id"])
            and x["id"] not in seen,
            "invalid case id",
        )
        seen.add(x["id"])
        require(
            isinstance(x["prompt"], str)
            and x["prompt"].strip()
            and len(x["prompt"]) <= 1600
            and "<|" not in x["prompt"],
            "unusable input",
        )
        require(isinstance(x["group"], str) and x["group"], "need a task group")
        v = x["expected"]
        valid = {
            "int": type(v) is int,
            "word": type(v) is str,
            "array": type(v) is list and all(type(i) is int for i in v),
            "decimal": type(v) in (int, float, str),
        }
        require(valid.get(x["kind"], False), "invalid reference type")
    return rows


def prepare(root, ai, q, recipe):
    ref = read(root / "deck/reference.json")
    rt = registry(root)
    models = ai / "Strata-models"
    pool = ai / "wsp_tools/lab187_cross"
    family = "q3" if q else "i3"
    cfg = ref[family]
    exe = ai / (
        "strata-q4/engine/strata-q4-lite.exe"
        if q
        else "strata-tq/engine-gpuvis/strata-inkling.exe"
    )
    expected = (
        cfg["engine"] if q else "b72a56a1dad87106babbe2f2535ac3b1e8432cc9c1fcdc07c32f7915854ca1ef"
    )
    require(sha(exe) == expected, "engine mismatch")
    hist = History(pool / ("qpool" if q else "inkpool"))
    for w, digest in cfg["weights"].items():
        require(hist.node(Path(w).stem)["weight_sha"] == digest, "unexpected local checkpoint")
    if q:
        require(
            sha(models / cfg["family"] / BASE) == recipe["base"]
            and cfg["weights"][LABEL + ".safetensors"] == recipe["donor"],
            "unexpected loop parent",
        )
    return cfg, rt, pool, models, exe


def run(root, opt):
    verify(root)
    q = opt.family == "qwen"
    selected = read(root / "decision.json")["name"]
    recipe = read(root / "recipes" / (selected + ".json"))
    cfg, rt, pool, models, exe = prepare(root, opt.ai, q, recipe)
    path = (
        opt.suite.resolve()
        if opt.suite
        else root / ("suites/screen.json" if q else "suites/clock.json")
    )
    questions = panel(path)
    print("Profile", cfg["family"], "cases", len(questions), "suite", sha(path))
    if not opt.run:
        print(
            "Preflight passed. No inference. Base file hashes are checked when starting a new run."
        )
        return
    from tokenizers import Tokenizer
    import wsp_driver

    dst = opt.run.resolve()
    require(
        not dst.is_relative_to(root) and not dst.exists(),
        "choose a new folder outside this archive",
    )
    for k, v in rt["models"].items():
        if k.startswith(cfg["family"] + "/"):
            require(sha(models / k) == v, "local model drift " + k)
    tok = Tokenizer.from_file(
        str(models / cfg["family"] / ("tokenizer/tokenizer.json" if q else "tokenizer.json"))
    )
    dst.mkdir(parents=True, exist_ok=False)
    suite = dst / "cases.json"
    write(suite, questions)
    if q:
        ckpt = dst / (selected + ".safetensors")
        restore(qwen(pool, models, root / "deck"), recipe, ckpt)
    allruns = {}
    for name in ["reference", "repair"] if q else ["normal", "delayed"]:
        opts = SimpleNamespace(
            ai=opt.ai,
            pool=pool,
            models=models,
            out=dst,
            suite=suite,
            executable=exe,
            jitter=name == "delayed",
        )
        if name == "repair":
            opts.loop = ckpt
            opts.loop_digest = recipe["sha256"]
        tag = ("q3" if q else "i3") + name
        wsp_driver.trial(opts, tag)
        folder = dst / tag
        expected = dict(
            cfg,
            engine=sha(exe),
            suite=sha(suite),
            driver=sha(root / "wsp_driver.py"),
            clock=None,
            jitter=opts.jitter,
            ms=None,
            weights=cfg["weights"].copy(),
        )
        if name == "repair":
            expected["weights"].pop(LABEL + ".safetensors")
            expected["weights"][ckpt.name] = recipe["sha256"]
        batch(folder, expected, questions)
        data = {}
        for c, row in zip(questions, raw(folder), strict=True):
            confirm(tok, q, c, row)
            ok, why = review(c, row["answer"], row["done"].split()[5])
            data[row["id"]] = dict(
                c, answer=row["answer"], tokens=row["ids"], ok=int(ok), reason=why
            )
        allruns[name] = data
    delta = contrast(*allruns.values())
    write(dst / "comparison.json", dict(comparison=delta, results=allruns))
    print(delta)
    if delta["losses"] or (not q and delta["token_diff"]):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["inkling", "qwen"])
    parser.add_argument("--ai", type=Path, default=Path.home() / "AI")
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--run", type=Path, help="enable native inference to a NEW results folder")
    opt = parser.parse_args()
    opt.ai = opt.ai.resolve()
    run(Path(__file__).resolve().parent, opt)
