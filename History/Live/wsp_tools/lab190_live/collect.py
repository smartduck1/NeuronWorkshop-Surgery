"""Extract only final and matched parent runs, re-tokenize, re-grade and sign the portable receipt."""

from pathlib import Path
import os, sys
from live_results import MODES, packrow, need, digest, show, write_evidence
from repair import loadrun
from wsp_witness import message
from tokenizers import Tokenizer
from wsp_q4_trace import sha, read


def build_panel(model, deck, raw, tokenizer, context):
    ai = Path(os.environ["CHAIN_AI"]) / "Strata-models"
    f = ai / (
        "Qwen4-35B-A3B/tokenizer/tokenizer.json"
        if model == "qwen"
        else "Inkling-2-Mini/tokenizer.json"
    )
    need(sha(f) == tokenizer, "wrong tokenizer")
    tok = Tokenizer.from_file(str(f))
    groups = {}
    for name, passes in raw.items():
        result = []
        for records in passes:
            byid = {v["id"]: v for v in records}
            need(
                len(byid) == len(records) == len(deck) and byid.keys() == deck.keys(),
                "raw coverage " + name,
            )
            rows = []
            for k, item in deck.items():
                r = byid[k]
                inputs = tok.encode(
                    message(model == "qwen", item["prompt"]), add_special_tokens=False
                ).ids
                need(
                    inputs == r["prompt_ids"]
                    and r["done"].split()[5] == r["stop"]
                    and int(r["done"].split()[8]) == 0,
                    "wrong input or cache reuse",
                )
                rows.append(packrow(r, item, tok, tokenizer, context))
            result.append(rows)
        groups[name] = result
    return dict(cases=deck, groups=groups)


def from_study(model, study, first):
    study = Path(study)
    plan = read(study / "plan.json")
    dev, hold = [plan[k] for k in ("deck", "reserve")]
    config = read(study / "run/config.json")
    summary = read(study / "summary.json")
    need(summary["receipt"] == sha(study / "run/complete.json"), "wrong receipt")
    locked = read(study / "frozen.json")
    need(
        sha(study / "proposal.safetensors") == locked.get("sha", locked.get("weights")),
        "proposal drift",
    )
    trials = loadrun(study / "run")
    mask = "profile" if model == "qwen" else "mask"
    spec = {}

    def matching(rows, k):
        need(len(rows) > 0, "missing profile " + k)
        distinct = {r[mask] for r in rows}
        need(len(distinct) == 1, "multiple checkpoints for " + k)
        v = next(iter(distinct))
        need(spec.setdefault(k, v) == v, "checkpoint mismatch")
        return rows

    def bytag(section, k, idx):
        return matching([r for r in trials if r["tag"] == f"{section}.{k}.{idx}"], k)

    reserve = {k: [bytag("reserve", k, i) for i in (0, 1)] for k in MODES}
    need(len(set(spec.values())) == 3, "duplicate profiles")
    data = {"proposal": [bytag("dev", "proposal", i) for i in (0, 1)]}
    if model == "inkling":
        from ink_native import base, edit, InkWeights

        weights = InkWeights()
        first = Path(first)
        cfg = read(first / "run/config.json")
        need(
            cfg == config and plan["source"] == sha(first / "run/complete.json"),
            "Inkling reference mismatch",
        )
        allrows = loadrun(first / "run")
        for k, obj in zip(MODES, (base, edit, study / "proposal.safetensors")):
            need(weights.pack(obj)[0] == spec[k], "not stored profile")
            if k != "proposal":
                data[k] = [
                    matching(
                        [
                            r
                            for r in allrows
                            if r["tag"] == tag and tuple(r["spec"]) == obj
                        ],
                        k,
                    )
                    for tag in ("parent", "repeat")
                ]
        evidence = [sha(first / "run/complete.json"), summary["receipt"]]
        fit = dict(parameters=locked["selected"]["spec"], tested=len(locked["book"]))
        meta = dict(parents=cfg["parents"], engines=[cfg["engine"]])
    else:
        from wsp_follow import pairs
        from q_native import Weights, packed, donor_key, base_key

        origin = (
            Path(os.environ["CHAIN_POOL"]).parent / "lab189_chain/evidence/confirmation"
        )
        deck, p, q = pairs(origin)
        need(deck == dev and plan["prior"] == digest([p, q]), "old panel drift")
        cfg = read(origin / "replay/config.json")
        need(
            all(
                cfg[k] == config[k]
                for k in (
                    "clock",
                    "loop",
                    "bundle",
                    "tokenizer",
                    "passes",
                    "seed",
                    "reuse",
                    "base_files",
                )
            ),
            "reference settings",
        )
        need(
            cfg["original"] == donor_key and cfg["loop"] == base_key,
            "original adapter mismatch",
        )
        weights = Weights()
        need(
            [
                packed(weights.old)[0],
                packed(weights.new)[0],
                weights.load(study / "proposal.safetensors")[0],
            ]
            == list(spec.values()),
            "profile mismatch",
        )
        for k, ref in zip(MODES, (p, q)):
            live = bytag("dev", k, 1)
            need(
                all(
                    r["ids"] == ref[r["id"]]["ids"]
                    and r["stop"] == ref[r["id"]]["stop"]
                    for r in live
                ),
                "cross-build drift",
            )
            data[k] = [list(ref.values()), live]
        evidence = [sha(origin / "replay/complete.json"), summary["receipt"]]
        w = locked["search"][locked["selection"]]
        fit = dict(
            parameters=w["params"], tested=len(locked["search"]), stats=w["stats"]
        )
        meta = dict(
            parents=[base_key, donor_key], engines=[cfg["engine"], config["engine"]]
        )
    context = digest(
        [
            model,
            "greedy",
            48,
            config["clock"],
            config.get("passes"),
            config.get("seed"),
            "no reuse",
        ]
    )
    source = dict(
        masks=spec,
        reference=evidence,
        fit=fit,
        proposal=sha(study / "proposal.safetensors"),
        **meta,
    )
    panels = {
        "development": build_panel(model, dev, data, config["tokenizer"], context),
        "holdout": build_panel(model, hold, reserve, config["tokenizer"], context),
    }
    return dict(
        version=1,
        model=model,
        source=source,
        panels=panels,
        causes=read(study / "causes.json"),
    )


if __name__ == "__main__":
    model, study, first, target = sys.argv[1:]
    blob = from_study(model, study, first)
    show(write_evidence(target, blob))
