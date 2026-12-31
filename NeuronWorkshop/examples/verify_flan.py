"""Real encoder-decoder regression and recovery demonstration for Workshop 208.

Use a fresh output directory, a local copy of the pinned model and the CPU
bundle or a matching Python environment. Run from NeuronWorkshop:

python examples/verify_flan.py /path/to/model /path/to/new-output

No credentials, Hub downloads, custom model code or accelerator are needed.
This test measures one transformation. It cannot establish model improvement.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

if (Path.cwd() / "workshop_core" / "history.py").is_file():
    sys.path.insert(0, str(Path.cwd()))

from workshop_core import Project, evaluate, rescue
from workshop_core.consensus import ReplaySuite
from workshop_core.history import verify_bake
from workshop_core.runners import Transformer

MODEL = "google/flan-t5-base"
VERSION = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
FILES = {
    "config.json": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "model.safetensors": "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer_config.json": "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
}
QUESTIONS = [
    (
        "fruit",
        "Choose the fruit from these options: chair, apple, rock.",
        ["apple", "apple."],
    ),
    ("animal", "Which animal meows? Answer with one word.", ["cat", "a cat", "cats"]),
    ("opposite", "What is the opposite of hot?", ["cold", "cold."]),
    ("math", "What is 3 + 5?", ["8", "8.", "eight"]),
    (
        "read",
        "The notebook is green and the cup is red. What color is the cup?",
        ["red", "red."],
    ),
    ("weekday", "What day comes after Monday?", ["Tuesday", "Tuesday."]),
    (
        "translate",
        "Translate English to German: Good morning.",
        ["Guten Morgen", "Guten Morgen!", "Guten Morgen."],
    ),
    (
        "sentiment",
        "Classify the sentiment as positive or negative: I absolutely love this film.",
        ["positive", "positive."],
    ),
    ("planet", "What planet is known as the red planet?", ["Mars", "Mars."]),
    ("spelling", "Spell the word 'boat' correctly.", ["boat", "boat.", "b-o-a-t"]),
    ("compare", "Which is greater, 7 or 2?", ["7", "7.", "seven"]),
    ("sequence", "What number comes next? 2, 4, 6, 8,", ["10", "10.", "ten"]),
]
# Binary powers give a representable inverse. Only Q and K are edited.
FIRST = "encoder.block.0.layer.0.SelfAttention."
Q, K = FIRST + "q.weight", FIRST + "k.weight"
Q_EDIT = dict(op="scale", target=Q, scale=16.0)
K_EDIT = dict(op="scale", target=K, scale=0.0625)
PANEL = dict(
    name="FLAN T5 representation check",
    # This criterion is fixed before execution. A gain is not expected or required.
    min_gains=0,
    split="test",
    repeats=2,
    batches=[1, 4],
    context="fresh",
    cases=[
        dict(id=k, input=prompt, grade="fold", accept=answers)
        for k, prompt, answers in QUESTIONS
    ],
)


def checked(condition, reason):
    if not condition:
        raise ValueError(reason)


def hash_file(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def inventory(root):
    return {
        p.relative_to(root).as_posix(): hash_file(p)
        for p in root.rglob("*")
        if p.is_file()
    }


def save(p, data):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def check_stored(src, dst):
    import numpy as np
    from safetensors import safe_open

    delta = {}
    before = inventory(src)
    after = inventory(dst)
    checked(set(after) == set(before), "Directory membership changed")
    for name in before:
        if name != "model.safetensors":
            checked(after[name] == before[name], "Support file changed")
    with (
        safe_open(str(src / "model.safetensors"), framework="np") as a,
        safe_open(str(dst / "model.safetensors"), framework="np") as b,
    ):
        checked(a.keys() == b.keys(), "Tensor set changed")
        for name in a.keys():
            av, bv = a.get_tensor(name), b.get_tensor(name)
            power = {Q: 4, K: -4}.get(name, 0)
            expected = np.ldexp(av, power) if power else av
            checked(
                av.shape == bv.shape and av.dtype == bv.dtype, "Tensor layout changed"
            )
            checked(bv.tobytes() == expected.tobytes(), "Unexpected storage " + name)
            if power:
                delta[name] = int(np.count_nonzero(av != bv))
                checked(
                    delta[name] and np.count_nonzero(av) == np.count_nonzero(bv),
                    "Bad scaling",
                )
        return dict(
            tensors=len(a.keys()), changed=delta, unchanged=len(a.keys()) - len(delta)
        )


def compare(runs, key):
    paired = [
        (p, q)
        for a, b in zip(runs["base"], runs[key], strict=True)
        for p, q in zip(a["rows"], b["rows"], strict=True)
    ]
    checked(all(p["id"] == q["id"] for p, q in paired), "Unpaired rows")
    return dict(
        observations=len(paired),
        changed_answers=sum(p["answer"] != q["answer"] for p, q in paired),
        changed_cases=len({p["id"] for p, q in paired if p["answer"] != q["answer"]}),
        changed_stops=sum(p["stop"] != q["stop"] for p, q in paired),
        changed_tokens=sum(p["tokens"] != q["tokens"] for p, q in paired),
        changed_scores=sum(p["scores"] != q["scores"] for p, q in paired),
    )


def summary(report):
    stats = report["summary"]
    return {
        k: stats[k]
        for k in ("baseline", "candidate", "gains", "losses", "review", "eligible")
    }


def run(src, out):
    checked(
        inventory(src) == FILES,
        "Use only the six pinned files, copied out of the cache",
    )
    checked(not out.is_relative_to(src), "Keep output outside the source")
    out.mkdir(parents=True)
    plan = dict(
        model=MODEL, version=VERSION, files=FILES, edits=[Q_EDIT, K_EDIT], panel=PANEL
    )
    save(out / "plan.json", plan)
    print("Plan SHA256", hash_file(out / "plan.json"), flush=True)
    base = Project(src, out / "history")
    # Record the intermediate revision as well as the paired repair.
    bad = base.stage(
        dict(label="Q only control", edits=[Q_EDIT], limits=dict(erased=0))
    )
    fixed = base.stage(
        dict(label="Reciprocal K repair", edits=[K_EDIT], limits=dict(erased=0)),
        parent=bad,
    )
    del base
    project = Project(src, out / "history", create=False)
    runner = Transformer(max_tokens=10, device="cpu")
    print("Reopened history", bad, fixed, flush=True)
    test = evaluate(project, fixed, PANEL, runner, temp_dir=out)
    save(out / "lineage.json", test)
    runs = test["payload"]["runs"]
    trial = compare(runs, bad)
    repair = compare(runs, fixed)
    print("Control", trial, flush=True)
    print("Repair", repair, summary(test), flush=True)
    checked(
        repair["changed_answers"]
        == repair["changed_tokens"]
        == repair["changed_stops"]
        == 0,
        "Output invariance failed",
    )
    # Every prior success, including any unexpected intermediate gain, matters.
    approved = test["summary"]["eligible"]
    dest = out / "Bake"
    if approved:
        replay = ReplaySuite(project, fixed, test, runner)
        receipt = project.bake(fixed, dest, evidence=test, replay=replay, recovery=True)
    else:
        # Keep the result as a compatibility specimen. Do not certify a lost answer.
        receipt = project.bake(fixed, dest, weights_only=True, recovery=True)
    verify_bake(dest)
    stored = check_stored(src, dest / "model")
    pin = rescue.info(dest)["sha256"]
    result = rescue.restore(dest, out / "Restored", sha256=pin)
    checked(
        result["exact_files"]
        and inventory(src) == FILES
        and inventory(out / "Restored") == FILES,
        "Recovery failed",
    )
    print("Storage", stored, "recovery", True, flush=True)
    record = dict(
        plan_sha256=hash_file(out / "plan.json"),
        model=MODEL,
        version=VERSION,
        questions=len(QUESTIONS),
        repeats=PANEL["repeats"],
        batches=PANEL["batches"],
        min_gains=PANEL["min_gains"],
        max_new_tokens=10,
        intermediate=trial,
        repaired=repair,
        summary=summary(test),
        storage=stored,
        recovery_exact=True,
        files=len(FILES),
        status=receipt["status"],
        runtime_replay=receipt["runtime_replay"],
        lineage_id=test["id"],
    )
    save(out / "result.json", record)
    print("Result", record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    run(args.model.resolve(), args.output.resolve())
