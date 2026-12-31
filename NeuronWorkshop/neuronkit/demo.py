"""Pure Python reconstruction of a local gate score from released projected values."""

import json, math
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "evidence" / "dory.json"


def evidence():
    return json.loads(SOURCE.read_bytes())


def score(dataset, block, hold, turn, risk=2.0):
    if not all(math.isfinite(x) and 0 <= x <= 10 for x in (hold, turn, risk)):
        raise ValueError("expected controls between 0 and 10")
    d = dataset["layers"][str(block)]
    hit = 0
    margin = 0.0
    answer = []
    for j, y in enumerate(dataset["target"]):
        drive = [hold * d["base"][j] + turn * t for t in d["turn"][j]]
        z = [
            g * u / (1.0 + math.exp(-max(-60.0, min(60.0, g))))
            for g, u in zip(drive, d["up"][j])
        ]
        label = max(range(len(z)), key=z.__getitem__)
        answer.append(label if drive[label] > 0 else -1)
        hit += int(label == y and drive[y] > 0)
        gap = (z[y] - max(z[:y] + z[y + 1 :])) / (abs(z[y]) + max(map(abs, z)) + 1.0e-9)
        margin += max(-1.0, min(1.0, gap))
    count = len(answer)
    gates = [hold * a + turn * b for a, b in d["control"]]
    opened = sum(s > 0 for s in gates)
    near = sum(s > -10 for s in gates)
    rank = (hit + 0.05 * margin) / count - risk * (opened + 0.05 * near) / len(gates)
    return dict(
        block=block,
        hold=hold,
        turn=turn,
        hits=hit,
        n=count,
        open=opened,
        near=near,
        protected=len(gates),
        score=rank,
    )


def run():
    data = evidence()
    print("Dory 201 | Offline gate search | Cached projections, no model required")
    for block, d in data["layers"].items():
        best = max(
            (score(data, block, *pair) for pair in d["options"]),
            key=lambda x: x["score"],
        )
        print(
            "Block {block} | local {hits}/{n} | open on {open}/{protected} controls | base x{hold:g} + contrast x{turn:g}".format(
                **best
            )
        )
    s = data["results"]["ranked"]
    print(
        "Recorded full-model trial | {hits}/600 | +{wins} gains, -{losses} losses | {novel_visual_intrusions} new visual intrusions".format(
            **s
        )
    )
    print(
        "Recommendation: keep the parent. A local score alone cannot authorize an edit."
    )
