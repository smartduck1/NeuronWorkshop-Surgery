"""Recount every decision. This uses only the standard library, no model or sensor data."""

from pathlib import Path
import json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuronkit.thought import paired_effect


def check(bits, n):
    if len(bits) != n or set(bits) - {"+", "."}:
        raise ValueError("bad decision record")
    return [v == "+" for v in bits]


def recount(baseline, rows):
    ok = check(baseline, len(baseline))
    sets = [check(bits, len(ok)) for bits in rows.values()]
    joint = [all(a) for a in zip(*sets)]
    lost = [i for i, t in enumerate(ok) if t and not joint[i]]
    inconsistent = sum(max(a) != min(a) for a in zip(*sets))
    return dict(
        original=sum(ok),
        consistent=sum(joint),
        variable=inconsistent,
        lost=lost,
        gains=sum(y and not x for x, y in zip(ok, joint)),
    )


def observe(a, b, groups):
    n = len(a)
    v = paired_effect(check(a, n), check(b, n), [True] * n, groups)
    return [v["before"], v["after"], len(v["gained"]), len(v["lost"]), v["interval"]]


def main():
    data = json.loads(Path(__file__).with_name("stability.json").read_text("utf-8"))
    for name in data["summary"]:
        score = recount(data["reference"], data[name])
        print(name, score)
        if score != data["summary"][name]:
            raise ValueError("summary disagreement")
    print(
        "Before, after, gains, losses, paired bootstrap interval in percentage points"
    )
    a = data["arithmetic"]
    for key, row in a.items():
        print(key, observe(*row, range(len(row[0]))))
    s = data["perception"]
    for i, name in enumerate(["spoken cue and photos", "same", "opposite", "find"]):
        sl = slice(i * 600, (i + 1) * 600)
        print(
            name,
            observe(s["previous"][sl], s["full"][sl], [j // 2 for j in range(600)]),
        )
    print(
        "New photos across tasks",
        observe(s["previous"], s["full"], [j % 600 // 2 for j in range(2400)]),
    )
    for k in ["blind", "deaf", "mute"]:
        print(
            "Restoring "
            + {
                "blind": "visual features",
                "deaf": "acoustic features",
                "mute": "both feature groups",
            }[k],
            observe(s[k], s["full"], [j % 600 // 2 for j in range(2400)]),
        )
    for tag in ["full", "adjusted"]:
        print(
            "Second photo panel",
            tag,
            observe(
                data["repeat"]["previous"],
                data["repeat"][tag],
                [j % 600 // 2 for j in range(2400)],
            ),
        )
    print(
        "First panel after inspecting losses",
        observe(s["previous"], data["revisited"], [j % 600 // 2 for j in range(2400)]),
    )
    for task, record in data["text"].items():
        for name, rows in record.items():
            for tag, bits in rows.items():
                if tag != "full":
                    print(
                        task,
                        name,
                        tag,
                        "to full",
                        observe(bits, rows["full"], [j // 2 for j in range(len(bits))]),
                    )


if __name__ == "__main__":
    main()
