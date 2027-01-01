"""Recompute the evidence package from raw receipts and build the offline dashboard."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from wsp_calibrate import calibration
from wsp_carryover import replay as replay_state
from wsp_cube import replay as replay_cube
from wsp_deck import sha, write
from wsp_equivalence import sensitivity
from wsp_health import audit as timings
from wsp_repair import repair
from wsp_samepanel import replay as replay_stock
from wsp_sentinels import design
from wsp_transfer import replay as replay_transfer
from wsp_verdict import read, replay, require


def records(root):
    return sorted(
        folder
        for platform in (root, root / "windows")
        for scope in (
            "trials",
            "ablation",
            "state",
            "transfer",
            "stock",
            "split",
            "triplets",
            "clock",
        )
        for folder in (platform / scope).glob("*")
        if folder.is_dir() and (folder / "receipt.json").exists()
    )


def witness(root, models):
    from tokenizers import Tokenizer

    from wsp_verdict import batch

    require(
        len(records(root)) == 96,
        "finish all experiments before decoding the combined evidence",
    )
    toks = {}
    plan = read(root / "deck/plan.json")
    for fam in ("i", "q"):
        p = (
            models
            / plan["families"][fam]
            / ("tokenizer.json" if fam == "i" else "tokenizer/tokenizer.json")
        )
        toks[sha(p)] = Tokenizer.from_file(str(p))
    suites = {
        sha(root / p): read(root / p)
        for p in (
            "deck/a.json",
            "deck/b.json",
            "panel.json",
            "state/cases.json",
            "transfer/questions.json",
            "triplets/a.json",
            "triplets/b.json",
        )
    }
    receipts = {}
    for path in records(root):
        config = read(path / "config.json")
        batch(path, config, suites[config["suite"]])
        raw = [json.loads(s) for s in (path / "raw.jsonl").read_bytes().splitlines()]
        tok = toks[config["tokenizer"]]
        for r in raw:
            require(
                tok.decode(r["ids"], skip_special_tokens=True).strip() == r["answer"],
                "token mismatch " + r["id"],
            )
        receipts[path.relative_to(root).as_posix()] = dict(
            receipt=sha(path / "receipt.json"), rows=len(raw)
        )
    return dict(
        decoder="tokenizers",
        hashes=sorted(toks),
        runs=receipts,
        count=sum(r["rows"] for r in receipts.values()),
        control_token_matches=control_matches(root),
    )


def control_matches(root):
    def tokens(k):
        return [
            json.loads(line)["ids"]
            for line in (root / "ablation" / ("q3m" + k) / "raw.jsonl").read_bytes().splitlines()
        ]

    return {
        b: sum(x == y for x, y in zip(tokens(a), tokens(b), strict=True))
        for a, b in (("0", "null"), ("7", "full"))
    }


def validate_witness(root):
    w = read(root / "decoded.json")
    actual = {
        p.relative_to(root).as_posix(): dict(
            receipt=sha(p / "receipt.json"), rows=len((p / "raw.jsonl").read_bytes().splitlines())
        )
        for p in records(root)
    }
    require(
        w["runs"] == actual
        and len(actual) == 96
        and w["count"] == sum(r["rows"] for r in actual.values()),
        "receipts differ from decoded run set",
    )
    require(w["control_token_matches"] == control_matches(root), "control comparison drift")
    return w["count"]


def collect(root):
    import hashlib

    from wsp_bounds import audit as bounds_audit
    from wsp_clock import replay as replay_clock
    from wsp_portability import directions
    from wsp_portability import run as portability
    from wsp_review import corrections, main_scores, updated
    from wsp_triplets import replay as replay_triplets

    deck = root / "deck"
    win = root / "windows"
    shutdown = deck / "inkling-shutdown.json"
    require(
        sha(shutdown) == "4f1e4d20fd849c872b1a929e5986f503161998f790a755bdfdc327813592b91b",
        "Inkling runtime drift",
    )
    require(
        sha(root / "clock/manifest.json")
        == "0f2780d87a6417965530d5a95cdc34677558f700901fb5de9dc6a136a23965c3",
        "unknown clock runtime",
    )
    require(
        sha(win / "state/manifest.json")
        == "fec9ff0a3d8e8e2f022b30fd1ebe565877a34fadbbfc56e01eb5fb28a287d4ca",
        "unknown Windows controls",
    )
    for driver in ("wsp_native", "wsp_crossrun"):
        source = (root / (driver + ".py")).read_bytes()
        needle = b"                    proc.wait(timeout=20)"
        require(
            source.count(needle) == 1
            and hashlib.sha256(
                source.replace(needle, b"                    proc.stdin.close()\n" + needle)
            ).hexdigest()
            == read(shutdown)[driver],
            "driver variation",
        )
    for study in ("state", "split"):
        require(
            read(root / study / "manifest.json")["engine"]
            == read(deck / "runtime.json")["engines"][study],
            "changed control engine",
        )
    trials = root / "trials"
    cube = replay_cube(deck, root / "panel.json", root / "cube_recipes", root / "ablation")
    cube["control_token_matches"] = read(root / "decoded.json")["control_token_matches"]
    partial = read(root / "proof-before.json")
    require(
        partial
        == bounds_audit(
            win / "deck",
            root / "panel.json",
            root / "cube_recipes",
            win / "ablation",
            hide=(1, 6),
        ),
        "partial evidence drift",
    )
    sem = sensitivity(deck, trials)
    matched = portability(root, cube, sem)
    from wsp_identify import confirm
    from wsp_identify import design as identify

    model = identify(cube, matched["windows_bounds"])
    model["controls"] = confirm(root, model)
    matched["fingerprints"] = model
    matched["calibration"] = calibration(win / "deck", win / "trials")
    revised = main_scores(root)
    matched["reviewed"] = main_scores(win)
    matched["reviewed_agreement"] = {
        f: directions(matched["reviewed"][f]["cases"], revised[f]["cases"]) for f in "iq"
    }
    for component, (lo, hi) in partial["component_intervals"].items():
        left, right = matched["windows_bounds"]["component_intervals"][component]
        require(
            lo - 1e-8 <= left <= right <= hi + 1e-8,
            "updated Windows bounds are not contained in original bounds",
        )
    retry = win / "ablation/q3m6"
    prior = read(root / "interruption.json")
    observed = [json.loads(s) for s in (retry / "raw.jsonl").read_bytes().splitlines()]
    require(
        sha(retry / "receipt.json") == prior["retry"]
        and sha(retry / "config.json") == prior["config"]
        and len(prior["prefix"]) == 7,
        "retry record mismatch",
    )
    require(
        all(
            (x["id"], x["ids"]) == (y["id"], y["ids"]) for x, y in zip(prior["prefix"], observed)
        ),
        "retry differed",
    )
    cube["sentinels"] = design(cube) if cube["control_clean"] else None
    checked = read(root / "verified_models.json")
    for k, entry in checked["recipes"].items():
        require(k in {"null", "full", *map(str, range(8))}, "unknown recipe")
        recipe = read(root / "cube_recipes" / (k + ".json"))
        require(
            entry["adapter"] == recipe["sha256"]
            and entry["substitutions"] == len(recipe["changes"])
            and entry["tensors"] == read(root / "cube_recipes/audit.json")["total"],
            "invalid model verification",
        )
    require(len(checked["recipes"]) == 10, "incomplete model verification")
    state = replay_state(deck, root / "state", root / "bench/isolation.patch")
    state["split"] = replay_state(deck, root / "split", root / "splitbench/isolation.patch")[
        "arms"
    ]
    state["stock"] = replay_stock(deck, root / "state/cases.json", root / "stock")["arms"]
    state["reviewed"] = dict(
        arms=replay_state(deck, root / "state", root / "bench/isolation.patch", updated)["arms"],
        split=replay_state(deck, root / "split", root / "splitbench/isolation.patch", updated)[
            "arms"
        ],
        stock=replay_stock(deck, root / "state/cases.json", root / "stock", updated)["arms"],
    )
    sweep = replay_clock(root)
    sweep["reviewed"] = replay_clock(root, updated)
    require(
        sha(root / "state/cases.json") == sha(root / "split/cases.json"),
        "memory test prompts changed",
    )
    state["note"] = (
        "Identical 18-question panel with three positions per item. Compare memory modes within each prefill strategy. Stock uses the unmodified Linux build."
    )
    transfer = replay_transfer(
        SimpleNamespace(
            deck=deck,
            out=root / "transfer",
            panel=root / "panel.json",
            recipes=root / "cube_recipes",
            digest="124114b05ccc934572192e3f4707fee8947eddb8f1a0778e455dec18f86ef3fa",
        )
    )
    return dict(
        strict=replay(deck, trials),
        semantic=sem,
        portability=matched,
        triplets=replay_triplets(root),
        clock=sweep,
        reviewed=revised,
        corrections=corrections(root, records(root)),
        calibration=calibration(deck, trials),
        cube=cube,
        repair=repair(cube),
        state=state,
        timings=timings(records(root)),
        transfer=transfer,
        geometry=read(root / "geometry.json"),
        audit=read(root / "cube_recipes/audit.json"),
        count=validate_witness(root),
    )


def render(root, obj):
    template = (root / "viewer.html").read_text(encoding="utf8")
    require(template.count("__PAYLOAD__") == 1, "missing template placeholder")
    payload = (
        json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    return template.replace("__PAYLOAD__", payload)


def save(root, dest, obj):
    dest.mkdir(parents=True, exist_ok=False)
    for k in (
        "strict",
        "semantic",
        "cube",
        "repair",
        "calibration",
        "state",
        "portability",
        "reviewed",
        "corrections",
        "triplets",
        "clock",
        "transfer",
        "timings",
    ):
        write(dest / (k + ".json"), obj[k])
    with (dest / "index.html").open("x", encoding="utf8", newline="\n") as f:
        f.write(render(root, obj))


def verify(root, folder):
    from wsp_lineage import audit

    audit(root, root / "ledger")
    obj = collect(root)
    for k in (
        "strict",
        "semantic",
        "cube",
        "repair",
        "calibration",
        "state",
        "portability",
        "reviewed",
        "corrections",
        "triplets",
        "clock",
        "transfer",
        "timings",
    ):
        require(read(folder / (k + ".json")) == obj[k], "stale report " + k)
    require(
        (folder / "index.html").read_text(encoding="utf8") == render(root, obj),
        "changed dashboard",
    )
    print("Replayed", obj["count"], "answers across", len(records(root)), "runs")
    return obj


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["decode", "build", "verify"])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--models", type=Path)
    a = p.parse_args()
    if a.action == "decode":
        if not a.models:
            p.error("--models is required for token verification")
        data = witness(a.root, a.models)
        write(a.root / "decoded.json", data)
        print("Decoded", data["count"])
    elif a.action == "build":
        save(a.root, a.out, collect(a.root))
    else:
        verify(a.root, a.out)
