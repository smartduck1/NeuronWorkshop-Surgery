"""Save and restore an actual model branch. Works in a new directory only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from wsp_tools.wsp_weight_lab import WeightVersionTree, ModuleDelta


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(15)
    model = nn.Sequential(nn.Linear(4, 4, bias=False))
    initial = model[0].weight.detach().clone()
    tree = WeightVersionTree(model)
    e = ModuleDelta("0", torch.randn(4, 1) * 0.03, torch.randn(1, 4))
    node = tree.commit_deltas("test one direction", [e])
    changed = model[0].weight.detach().clone()
    tree.save_ledger(out)
    tree.rollback()
    assert torch.equal(initial, model[0].weight)
    tree.checkout(node.commit_id)
    assert torch.equal(changed, model[0].weight)
    tree.rollback()
    print("Saved revision, checked out and restored the original.")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
