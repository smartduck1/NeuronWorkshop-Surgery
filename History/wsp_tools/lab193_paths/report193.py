"""Package the recorded runs and local viewer. No re-scoring or cherry-picked picture selection."""

from base193 import *
import numpy as np
from PIL import Image
from io import BytesIO
from base64 import b64encode

OUT = ROOT.parent.parent / "outputs/Paths-193"


def inline(p):
    return "data:image/png;base64," + b64encode(p.read_bytes()).decode()


def report():
    OUT.mkdir(exist_ok=True)
    data = read(ROOT / "deep/replication.json")
    cases = data["results"]
    panel = ROOT / "replica/replica.npz"
    need(data["panel"] == sha(panel), "wrong photos")
    imgs = (
        np.load(panel)["image"]
        .reshape(20, 30, 32, 32, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(640, 960, 3)
    )
    f = BytesIO()
    Image.fromarray(imgs).save(f, format="PNG")
    imgdata = "data:image/png;base64," + b64encode(f.getvalue()).decode()
    frozen = read(ROOT / "deep/freeze.json")
    test = read(ROOT / "study/benchmark.json")
    tape = read(ROOT / "checks/branches.json")
    src = []

    def add(label, row, n=0):
        src.append(
            dict(
                label=label,
                program=row.get("program", ""),
                trace=row["cascade"],
                count=row["executed"],
                n=n,
                correct=row.get("correct"),
                prediction=row.get("forecast", {}).get("correct"),
            )
        )

    add("Both edits from the parent", frozen["final"], 64)
    follow = read(ROOT / "child/receipt.json")
    child = follow["trials"][0]
    add(
        "Third link from the two-link parent",
        dict(child, correct=child["metrics"]["correct"]),
        20,
    )
    trial = read(ROOT / "prospect/result.json")
    holdout = ROOT / "prospect/replica.npz"
    lock = read(ROOT / "prospect/locked.json")
    need(
        sha(holdout) == lock["input_hash"] and lock["plan"] == child["program"],
        "third test mismatch",
    )
    grid = (
        np.load(holdout)["image"]
        .reshape(50, 40, 32, 32, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(1600, 1280, 3)
    )
    g = BytesIO()
    Image.fromarray(grid).save(g, format="PNG")
    tiles = "data:image/png;base64," + b64encode(g.getvalue()).decode()
    for title, stage in [("First link", "first"), ("Second link", "second")]:
        for row in frozen[stage]["trials"]:
            add(title + "  /  " + row["program"], row, 64)
    for i, row in enumerate(tape["rows"]):
        add(f"Loop test {i + 1}  /  " + row["program"], row)
    for row in tape["edits"][:3]:
        add(
            "Matrix change  /  block "
            + str(row["layer"])
            + "   ["
            + str(row["row"])
            + ", "
            + str(row["column"])
            + "]",
            row,
        )
    actual = read(ROOT / "verified/verified.json")
    need(
        data["results"]["deep"]["pred"] == actual["labels"]
        and actual["grid"] == sha(ROOT / "verified/live.png"),
        "wrong checkpoint",
    )
    insert = dict(
        extra=dict(truth=trial["truth"], cases=trial["measured"], photos=tiles),
        labels=LABELS,
        truth=data["truth"],
        cases={k: v["pred"] for k, v in cases.items()},
        paths=src,
        forecast=[
            dict(
                code=z["program"],
                forecast=z["forecast"]["correct"],
                observed=z["correct"],
                hit=(z["forecast"]["utility"] > test["parent"]["utility"])
                == (z["utility"] > test["parent"]["utility"]),
                count=z["executed"],
            )
            for z in test["rows"]
        ],
        photos=imgdata,
        art=inline(ROOT / "verified/live.png"),
        control=inline(ROOT / "paint/additive.png"),
    )
    html = (
        (ROOT / "viewer.html")
        .read_text("utf8")
        .replace(
            "/*EVIDENCE*/",
            json.dumps(insert, separators=(",", ":")).replace("<", "\\u003c"),
        )
    )
    (OUT / "Lab.html").write_text(html, "utf8")
    log("report", len(src), len(html))


if __name__ == "__main__":
    report()
