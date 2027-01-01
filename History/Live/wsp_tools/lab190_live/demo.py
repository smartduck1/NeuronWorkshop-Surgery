"""Small deterministic example, independent of both native model installations."""

import torch
from torch import nn
from wsp_weight_lab import WeightVersionTree, CandidateDirection, ModuleDelta
from wsp_live_surgery import LiveChain


def observe(layer):
    rows = []
    for i in (0, 1):
        prompt = torch.eye(2)[i]
        token = int(layer(prompt).argmax())
        rows.append(
            dict(
                id=("old", "new")[i],
                context="fresh",
                tokenizer="two labels",
                rubric="class index",
                prompt_ids=[i],
                ids=[token],
                answer=str(token),
                stop="stop",
                ok=token == i,
                free=True,
            )
        )
    return rows


def change(name, b, a):
    return CandidateDirection(
        name,
        [
            ModuleDelta(
                "0", torch.tensor(b)[:, None].float(), torch.tensor(a)[None, :].float()
            )
        ],
    )


def demo():
    model = nn.Sequential(nn.Linear(2, 2, bias=False)).eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, 1.0], [0.0, 0.0]]))
    gate = LiveChain(observe)
    tree = WeightVersionTree(model, chain=gate)
    edits = [
        change("left", [0, 0.6], [0, 1]),
        change("right", [0, 0.65], [0, 1]),
        change("interference", [0, 2], [1, 0]),
    ]
    report, patch = tree.isolate_edits(edits)
    print("Full edit losses", report["trials"][0]["missing"])
    print("Joint solution", report["winner"]["parts"] if patch else None)
    if patch:
        tree.commit_deltas("pair", patch)
        print(
            "Correct answers at each checkpoint",
            [(r["name"], r["correct"]) for r in tree.audit_chain()["trace"]],
        )
        tree.rollback()
        print("Restored", tree.head_id)


if __name__ == "__main__":
    demo()
