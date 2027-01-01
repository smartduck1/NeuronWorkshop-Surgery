"""Trace your own controlled Qwen prompts against any reversible coda recipe.
The input is an explicit list of final-answer tests in the local WSP lab format."""

import argparse, re
from pathlib import Path
from wsp_q4_trace import Bench, read, save, bits, recipe, ORIGIN, check, sha
from wsp_intervene import describe
from wsp_validate_weights import record, complete
from wsp_chaintrace import trace
from wsp_view import build
from wsp_math_review import proof


class ReviewedBench(Bench):
    def run(self, item, *args, **kwargs):
        row, state = super().run(item, *args, **kwargs)
        row = dict(row)
        extra = proof(item, row["answer"], row["stop"])
        if extra and not row["ok"]:
            row["reason"] = extra
            row["ok"] = True
        return row, state


def parse_cases(path):
    items = read(path)
    check(isinstance(items, list) and 0 < len(items) <= 2048, "expected 1..2048 cases")
    for item in items:
        check(
            isinstance(item, dict)
            and set(item) == {"prompt", "expected", "kind", "id", "group"},
            "case fields",
        )
        check(
            isinstance(item["id"], str)
            and re.fullmatch(r"[A-Za-z0-9_]{1,72}", item["id"]),
            "case id",
        )
        check(
            isinstance(item["prompt"], str)
            and item["prompt"].strip()
            and "<|" not in item["prompt"],
            "invalid plain prompt",
        )
        check(isinstance(item["group"], str) and item["group"], "case family")
        expected = item["expected"]
        check(
            (item["kind"] == "int" and type(expected) is int)
            or (item["kind"] == "word" and isinstance(expected, str) and expected)
            or (
                item["kind"] == "array"
                and type(expected) is list
                and all(type(x) is int for x in expected)
            ),
            "expected integer, word or array of integers",
        )
    check(len({v["id"].casefold() for v in items}) == len(items), "duplicate case ID")
    return items


def run(source, spelling, folder):
    items = parse_cases(source)
    mask = bits(spelling)
    check(mask != ORIGIN, "supply at least one replacement group")
    folder.mkdir(exist_ok=False)
    save(
        folder / "plan.json",
        dict(items=items, recipe=recipe(mask), mask=mask, sha=sha(source)),
    )
    nodes = [
        dict(name="C7", parent=None, rows=[]),
        dict(name=recipe(mask), parent="C7", rows=[]),
    ]
    with ReviewedBench(folder / "session") as bench:
        tokenizer = read(bench.path / "config.json")["tokenizer"]
        for item in items:
            pair = []
            for node, m in zip(nodes, (ORIGIN, mask)):
                row = bench.run(item, m, "direct")[0]
                pair.append(row)
                tagged = record(row, item, bench.tok, tokenizer)
                tagged["rubric"] += "-" + sha(
                    Path(__file__).with_name("wsp_math_review.py")
                )
                node["rows"].append(tagged)
            result = describe(bench, {item["id"]: item}, item["id"], pair, trial=mask)
            if result is None:
                print(item["id"], "no graded split to intervene on")
    complete(folder / "session")
    save(folder / "checkpoints.json", nodes)
    save(folder / "trace.json", trace(nodes))
    save(folder / "view.json", build(nodes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("recipe")
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    run(args.cases, args.recipe, args.folder)
