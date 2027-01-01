"""Post-hoc test of color to color interventions on the real cached scene states."""

from base199 import *
from safetensors.torch import load_file
import numpy as np, torch
from collections import Counter

names = ["red", "blue", "yellow", "purple", "green", "pink"]


def conflicts(memo):
    data = load_file(memo)
    ro = load_file(FLOW / "resolved/weights.safetensors")["readout"]
    rows = []
    for key in (
        "known",
        "fresh",
        "blind",
        "extra",
        "separate",
        "pose",
        "replication",
        "novel",
    ):
        for r in read(STUDY / f"checked/replay/{key}.json"):
            if r["task"] > 1:
                continue
            panel = r.get("panel", key)
            x = data[
                "new_poses"
                if panel == "replay_poses"
                else panel
                if panel in data
                else "independent"
            ]
            y = x[:, :18].view(len(x), 2, 9) @ ro.T / 4
            val, ind = y.topk(2)
            heard = x[:, 18:].softmax(-1).max(1)
            slot = int(np.argmax(r["role"]))
            if slot > 1:
                continue
            for j, (a, g) in enumerate(zip(r["candidate"], r["truth"], strict=True)):
                if a not in names:
                    continue
                b = names[ind[j, slot, 0]]
                if a == b:
                    continue
                old = names[ind[j, 1 - slot, 0]]
                gap = float(val[j, slot, 0] - val[j, slot, 1])
                other = float(val[j, 1 - slot, 0] - val[j, 1 - slot, 1])
                conf = float(heard.values[j]) if heard.indices[j] < 4 else 0.0
                rows.append(
                    dict(
                        panel=key,
                        prompt=r["prompt"],
                        j=j,
                        role=r["role"][slot],
                        time=slot,
                        correct_intent=slot == r["task"],
                        before=a,
                        label=g,
                        after=b,
                        other=old,
                        gap=gap,
                        alt=other,
                        confidence=conf,
                        win=b == g,
                        loss=a == g,
                    )
                )
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = conflicts(Path(sys.argv[1]))
    write(Path(sys.argv[2]), rows)
    for k in (
        "known",
        "fresh",
        "blind",
        "extra",
        "separate",
        "pose",
        "replication",
        "novel",
    ):
        cases = [r for r in rows if r["panel"] == k]
        print(
            k, len(cases), "wrong intent", sum(not r["correct_intent"] for r in cases)
        )
        for gap in [0, 6, 12, 20]:
            s = [
                r
                for r in cases
                if r["role"] > 0.65
                and r["gap"] > gap
                and (not r["time"] or r["confidence"] > 0.97)
            ]
            print(
                gap,
                sum(r["win"] for r in s),
                sum(r["loss"] for r in s),
                [
                    (int(r["gap"]), round(r["confidence"], 3), r["time"])
                    for r in s
                    if r["loss"]
                ][:5],
            )
