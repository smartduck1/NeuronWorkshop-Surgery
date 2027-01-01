"""Grade observed answers without running model-supplied Python. Compare exact test behavior across repeated trials."""

from __future__ import annotations

import argparse
import ast
import json
import operator
import re
from hashlib import sha256
from pathlib import Path

from reason_suite import make, put

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Mod: operator.mod,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}
FUNCS = {"min": min, "max": max, "int": int, "abs": abs}
REF = [
    lambda x, y: 2 * x - 3 * y,
    lambda x, y: abs(x - y),
    lambda x, y: (x * x + y * y) % 7,
    lambda x, y: max(x - y, 0),
    lambda x, y: (x - y) % 2,
    lambda x, y: -((-(x + y)) // 5),
]


def plain(s):
    s = s.strip()
    if s.startswith("**") and s.endswith("**"):
        s = s[2:-2].strip()
    if s.startswith("```") and s.endswith("```"):
        s = re.sub(r"^\x60{3}(?:python|py)?\s*", "", s[:-3]).strip()
    if s.startswith("`") and s.endswith("`"):
        s = s[1:-1].strip()
    if s.startswith("return "):
        s = s[7:].strip()
    if s.startswith("\\boxed{") and s.endswith("}"):
        s = s[7:-1]
    return s.strip()


def compute(t, x, y):
    def calc(node):
        v = walk(node)
        if not isinstance(v, (float, int)) or not abs(v) < 1e18:
            raise ValueError("Out-of-range number")
        return v

    def walk(node):
        if isinstance(node, ast.Name) and node.id in ("x", "y"):
            return x if node.id == "x" else y
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd, ast.Not)
        ):
            z = calc(node.operand)
            return (
                -z
                if isinstance(node.op, ast.USub)
                else (not z if isinstance(node.op, ast.Not) else z)
            )
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = calc(node.left), calc(node.right)
            if isinstance(node.op, ast.Pow) and (
                not isinstance(right, int) or not 0 <= right <= 6
            ):
                raise ValueError("Invalid exponent")
            return OPS[type(node.op)](left, right)
        if isinstance(node, ast.Compare):
            a = calc(node.left)
            for op, z in zip(node.ops, node.comparators, strict=True):
                b = calc(z)
                if not OPS[type(op)](a, b):
                    return False
                a = b
            return True
        if isinstance(node, ast.IfExp):
            return calc(node.body if calc(node.test) else node.orelse)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            if node.func.id == "int" and len(node.args) != 1:
                raise ValueError("Expected one int input")
            return FUNCS[node.func.id](*(calc(k) for k in node.args))
        raise ValueError("Unsupported syntax")

    return calc(t)


def check_expr(s, task):
    if len(s) > 600:
        return False, "too long"
    try:
        node = ast.parse(s, mode="eval").body
        if sum(1 for _ in ast.walk(node)) > 80:
            return False, "too complex"
        if (
            isinstance(node, ast.Lambda)
            and [v.arg for v in node.args.args] == ["x", "y"]
            and not (
                node.args.defaults
                or node.args.kwonlyargs
                or node.args.vararg
                or node.args.kwarg
                or node.args.posonlyargs
            )
        ):
            node = node.body
        values = [*range(-10, 11), -311, 502]
        for x in values:
            for y in values:
                v = compute(node, x, y)
                t = REF[task](x, y)
                if v != t:
                    return (
                        False,
                        f"Counterexample x={x}, y={y}, expected {t}, observed {v}",
                    )
    except (
        KeyError,
        ArithmeticError,
        TypeError,
        ValueError,
        RecursionError,
        SyntaxError,
    ) as e:
        return False, "Unverified " + type(e).__name__
    return True, "529 pairs"


def grade(rec, target):
    if rec["stop"] != "stop":
        return False, "incomplete"
    s = plain(rec["answer"])
    if isinstance(target, dict):
        return check_expr(s, target["expression"])
    if type(target) is int:
        if re.fullmatch(r"[+-]?\d+(?:\.0+)?[.]?", s) and len(s) < 64:
            return int(s.split(".")[0]) == target, "integer"
        # Credit formatting changes only after independently checking every equality.
        if "=" in s and len(s) < 256 and re.fullmatch(r"[-+*()0-9 /=%.]+", s):
            try:
                values = [
                    compute(ast.parse(part.strip(), mode="eval").body, 0, 0)
                    for part in s.split("=")
                ]
                if all(t == target for t in values):
                    return True, "verified equality"
            except (
                ArithmeticError,
                TypeError,
                ValueError,
                RecursionError,
                SyntaxError,
            ):
                pass
        return False, "noncanonical"
    return s.rstrip(".").casefold() == target.casefold(), "label"


def summarize(rows, settings):
    prompts, labels = make()
    out = {}
    for v in rows:
        k = (v["setting"], v["rep"], v["id"])
        if k in out:
            raise ValueError("Duplicate response")
        out[k] = grade(v, labels[v["id"]])
    if len(out) != len(settings) * len(prompts) * 2:
        raise ValueError("Wrong run size")
    stats = {}
    for family in ["code", "math", "logic", "all"]:
        ids = [
            p["id"] for p in prompts if family == "all" or p["id"].startswith(family)
        ]
        pair = [
            [tuple(out[name, i, h][0] for i in (0, 1)) for name in settings]
            for h in ids
        ]
        scores = {
            key: [sum(r[j][i] for r in pair) for i in (0, 1)]
            for j, key in enumerate(settings)
        }
        stable = [(a, b) for a, b in pair if a[0] == a[1] and b[0] == b[1]]
        stats[family] = {
            "n": len(ids),
            "scores": scores,
            "wins": sum(not a[0] and b[0] for a, b in stable),
            "losses": sum(a[0] and not b[0] for a, b in stable),
            "unstable": len(pair) - len(stable),
        }
    indexed = {(r["setting"], r["rep"], r["id"]): r["answer"] for r in rows}
    delta = []
    for p in prompts:
        h = p["id"]
        for rep in range(2):
            a, b = ((name, rep, h) for name in settings)
            u, v = indexed[a], indexed[b]
            if u != v:
                i = next(
                    (i for i, (x, y) in enumerate(zip(u, v)) if x != y),
                    min(len(u), len(v)),
                )
                delta.append(
                    {
                        "id": h,
                        "rep": rep,
                        "first_different_character": i,
                        "old": list(out[a]),
                        "new": list(out[b]),
                    }
                )
    return {"settings": list(settings), "stats": stats, "changed": delta}


def main(folder):
    q, _ = make()
    if json.loads((folder / "questions.json").read_text()) != q:
        raise ValueError("Changed suite")
    for tag, names in [
        ("dory", ["1", "2"]),
        ("qwen", ["C7", "five"]),
        ("modes", ["direct", "deliberate"]),
    ]:
        path = folder / f"{tag}-outputs.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        result = summarize(data["rows"], names)
        result["lock"] = sha256(path.read_bytes()).hexdigest()
        put(folder / f"{tag}-result.json", result)
        print(tag, result["stats"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder)
