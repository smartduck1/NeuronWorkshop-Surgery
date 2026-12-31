"""Check the full prediction comparisons and recount retention from per-case correctness."""

from pathlib import Path
import json


def load(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text("utf-8"))


def bits(x, n):
    if len(x) != n or set(x) - {".", "+"}:
        raise ValueError("invalid panel")
    return {j for j, k in enumerate(x) if k == "+"}


def main():
    earlier = load("stability")
    trial = load("precision")
    old = earlier["edited"]
    rows = trial["shapes"]
    if old.keys() != rows.keys():
        raise ValueError("missing schedules")

    def shared(table):
        return set.intersection(*(bits(x, 5928) for x in table))

    baseline = shared(old.values())
    for k in ("wide", "tile", "step", "timing"):
        ok = shared([x[k] for x in rows.values()])
        moves = sum(len(bits(x["changed_" + k], 5928)) for x in rows.values())
        print(
            k,
            "common",
            len(ok),
            "previous lost",
            sorted(baseline - ok),
            "new",
            len(ok - baseline),
            "prediction changes",
            moves,
        )
        if k == "tile" and (moves or ok != baseline):
            raise ValueError("shape drift")
    for name, r in trial["photos"].items():
        q = {k: bits(v, 2400) for k, v in r.items()}
        print(
            name,
            "retimed changes",
            len(q["changed_timing"]),
            "won",
            len(q["timing"] - q["before"]),
            "lost",
            len(q["before"] - q["timing"]),
        )
        if q["changed_step"] or q["step"] != q["before"]:
            raise ValueError("second pathway photo drift")
        if (
            q["changed_silent"]
            or q["changed_tile"]
            or q["wide"] != q["zeros"]
            or q["tile"] != q["before"]
        ):
            raise ValueError("photo control failed")
        print(
            name,
            "prediction changes",
            len(q["changed_wide"]),
            "lost",
            len(q["before"] - q["wide"]),
            "gained",
            len(q["wide"] - q["before"]),
            "tiled changes",
            len(q["changed_tile"]),
        )
    print(
        "Math 205, wide, tiled, second path, retimed",
        *[len(bits(x, 288)) for x in trial["arithmetic"]],
    )
    print("Singleton stress runs", trial["singletons"])


if __name__ == "__main__":
    main()
