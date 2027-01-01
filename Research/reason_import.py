"""Convert native clean-state trials to a small replayable JSON ledger."""

import argparse
import json
from pathlib import Path

from reason_grade import main as score
from reason_suite import make, put
from research import digest, read, require


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def collect(folder, qwen=None):
    path = folder / "questions.json"
    questions, _ = make()
    require(questions == read(path), "Prompts changed")
    base = {"questions": digest(path)}
    if (folder / "dory-1.jsonl").is_file() and len(rows(folder / "dory-1.jsonl")) == 72:
        meta = read(folder / "dory-config.json")
        require(meta["input"] == base["questions"], "Dory prompt mismatch")
        a = []
        for i in (1, 2):
            data = rows(folder / f"dory-{i}.jsonl")
            require(
                len(data) == 72 and all(r["setting"] == str(i) for r in data),
                "Wrong Dory loop",
            )
            a += data
        put(folder / "dory-outputs.json", {**base, "meta": meta, "rows": a})
    if qwen:
        raw = rows(qwen / "trials.jsonl")
        require(len(raw) == 144, "Incomplete native trial")
        profiles = {}
        a = []
        prompts = {}
        for r in raw:
            setting, rep = r["tag"].split(".")
            require(
                profiles.setdefault(setting, r["profile"]) == r["profile"],
                "Weight change inside condition",
            )
            require(
                r["free"]
                and r["force"][0] == -1
                and r["tap"] == -1
                and len(r["scores"]) == len(r["ids"]),
                "Forced output or instrumentation",
            )
            require(
                prompts.setdefault(r["id"], r["prompt_ids"]) == r["prompt_ids"],
                "Prompt changed across variants",
            )
            require(
                all(
                    i == s["preferred"] == s["emitted"]
                    for i, s in zip(r["ids"], r["scores"], strict=True)
                ),
                "Non-greedy output",
            )
            a.append(
                {
                    "setting": setting,
                    "rep": int(rep),
                    "id": r["id"],
                    "answer": r["answer"],
                    "stop": r["stop"],
                    "tokens": len(r["ids"]),
                    "ids": r["ids"],
                    "margin": [s["logits"][0] - s["logits"][1] for s in r["scores"]],
                }
            )
        require(len(set(profiles.values())) == 2, "Identical Qwen profiles")
        meta = read(qwen / "config.json")
        meta.update(
            {
                "profiles": profiles,
                "raw": digest(qwen / "trials.jsonl"),
                "surgery": read(qwen / "surgery.json"),
            }
        )
        put(folder / "qwen-outputs.json", {**base, "meta": meta, "rows": a})
    if (folder / "modes.jsonl").exists():
        records = rows(folder / "modes.jsonl")
        if len(records) == 144:
            meta = read(folder / "modes-config.json")
            require(meta["input"] == base["questions"], "Dory mode prompt mismatch")
            put(folder / "modes-outputs.json", {**base, "meta": meta, "rows": records})
    score(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--qwen", type=Path)
    a = p.parse_args()
    collect(a.folder, a.qwen)
