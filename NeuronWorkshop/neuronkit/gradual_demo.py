"""A transparent CPU example. The last two connections compete for the same protected margin."""

import torch
from torch import nn
from .gradual import gradual
from .graft import Surgery


def demo(folder):
    net = nn.Sequential(
        nn.Linear(5, 4, bias=False), nn.ReLU(), nn.Linear(4, 1, bias=False)
    ).eval()
    with torch.no_grad():
        net[0].weight.zero_()
        net[0].weight[:, 4] = 0.25
        net[2].weight.fill_(1.0)
    desired = net[0].weight.detach().clone()
    desired[:, :4] = torch.eye(4)
    edit = Surgery(net).stage("0.weight", 0, [0, 1, 2, 3], desired)
    # Four positives. Both members of the final pair alone stay below the negative threshold.
    x = torch.cat(
        [
            torch.eye(5)[:4],
            torch.tensor([[0.0, 0.0, 0.70, 0.70, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]]),
        ]
    )
    labels = torch.tensor([1, 1, 1, 1, 0, 1], dtype=torch.bool)

    def score(m):
        y = m(x).flatten() >= 0.95
        return dict(
            zip(
                ["north", "east", "west", "south", "shared negative", "anchor"],
                y.eq(labels).tolist(),
            )
        )

    candidate, r = gradual(edit, score, folder=folder, group_size=4)
    print(
        "Baseline",
        sum(r["baseline"].values()),
        "of",
        len(labels),
        "| staged",
        sum(r["final"].values()),
        "| dropped",
        len(r["lost"]),
        "| replay and rollback passed",
    )
    for step in r["attempts"]:
        if step["lost"] and step["kind"] != "diagnostic":
            print(
                "Step",
                step["id"],
                "blocked at",
                step["level"],
                "for",
                step["group"],
                "on",
                step["lost"],
            )
    print("Final fractions", r["levels"])
    print("Inspect report.json, trials.jsonl and the reversible steps in", folder)
    return r
