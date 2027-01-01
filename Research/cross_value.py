"""Before observing the combined edit, compare isolated answers by behavior, agreement and token margin. No targets."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import time
from pathlib import Path

from cross_predict import digest, index, projected, read
from reason_grade import compute, plain


def behavior(item, code):
    s = plain(item["answer"]).strip().replace("−", "-")
    if item["stop"] not in ("eos", "word", "stop"):
        return None
    if not code:
        s = re.sub(
            r"^(?:answer|result|output|the answer is)\s*[:=]?\s*",
            "",
            s,
            flags=re.IGNORECASE,
        )
        if len(s) < 64 and re.fullmatch(r"[+-]?\d+(?:\.0+)?\.?", s):
            return str(int(s.split(".")[0]))
        return None
    if len(s) > 512:
        return None
    try:
        node = ast.parse(s, mode="eval").body
        if isinstance(node, ast.Lambda) and ast.unparse(node.args) == "x, y":
            node = node.body
        if len(list(ast.walk(node))) > 90:
            return None
        values = [
            compute(node, x, y)
            for x in (-79, -8, -1, 0, 3, 7, 42)
            for y in (-19, -4, -1, 0, 2, 9, 53)
        ]
        return hashlib.sha256(
            json.dumps([float(t) + 0.0 for t in values]).encode()
        ).hexdigest()
    except (
        ArithmeticError,
        ValueError,
        KeyError,
        TypeError,
        SyntaxError,
        RecursionError,
    ):
        return None


def estimate(runs, code):
    original, left, right = runs
    ans = [behavior(r, code) for r in runs]
    motion = projected(*(r["scores"] for r in runs))

    def record(decision, reason, margin=None):
        return {"decision": decision, "reason": reason, "margin": margin}

    if ans[0] == ans[1] == ans[2]:
        if ans[0] is None:
            return record("abstain", "No supported comparison")
        if motion["risk"]:
            return record("abstain", "Potential interaction despite matching behavior")
        return record("stable", "All three agree on probe behavior")
    alternative = []
    for j, r in enumerate((left, right), start=1):
        if ans[j] == ans[0]:
            continue
        for i, (u, v) in enumerate(zip(original["scores"], r["scores"])):
            if u[0] == v[0]:
                continue
            diff = (v[3] - v[4]) - (u[3] - u[4])
            match = motion["step"] == i and motion["rival"] == v[0]
            alternative.append((match, -i, diff, j))
            break
    if not alternative:
        return record("abstain", "No shared prefix with a measurable split")
    match, _, delta, j = max(alternative)
    if len(alternative) > 1 and ans[1] != ans[2] and not match:
        return record("abstain", "Two different alternatives")
    if (ans[0] is None) != (ans[j] is None):
        return record(
            "loss" if ans[j] is None else "gain", "One unsupported response", delta
        )
    if ans[1] == ans[2] and delta >= -0.25:
        return record("gain", "The single edits agree on a new response", delta)
    if abs(delta) < 0.25:
        return record("abstain", "Similar margins at the fork", delta)
    return record(
        "gain" if delta > 0 else "loss", "Change of confidence at the first fork", delta
    )


def forecast_value(folder):
    paths = [folder / f"run-{j}.json" for j in (0, 1, 2)]
    views = [index(read(p)) for p in paths]
    tasks = {
        t["id"]: t["prompt"].startswith("Return one Python expression")
        for t in read(folder.parent / "queries.json")
    }
    return {
        "sources": [digest(p) for p in paths],
        "pred": {
            k: estimate([v[k] for v in views], tasks[k.split("/")[0]]) for k in views[0]
        },
    }


def freeze(folder):
    p = folder / "quality.json"
    data = forecast_value(folder)
    if p.exists():
        if read(p) != data:
            raise ValueError("Earlier call differs")
    else:
        with p.open("x") as f:
            json.dump(data, f, allow_nan=False)
    print(folder.name, len(data["pred"]), digest(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    if args.wait:
        until = time.monotonic() + 7200
        while not (args.folder / "run-2.json").exists():
            if time.monotonic() > until:
                raise TimeoutError(args.folder)
            time.sleep(2)
        time.sleep(0.5)
    freeze(args.folder)
