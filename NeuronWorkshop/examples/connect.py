"""Run on a local plain PyTorch MLP. Replace the two network definitions with your own to customize."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from neuronkit.graft import transplant, record_inputs, expand_pair

torch.manual_seed(14)
source = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8)).eval()
original = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 8)).eval()
model = expand_pair(original, ("0", "2"), 2)
plan = transplant(
    model,
    source,
    host_pair=("0", "2"),
    donor_pair=("0", "2"),
    host_ids=[32, 33],
    donor_ids=[4, 6],
    blend=1.0,
)
with torch.no_grad():
    x = torch.randn(64, 8)
    before = model(x)
    with plan.trial(), record_inputs(model, "2") as rows:
        after = model(x)
        print("Measured matrix shape", rows[0].shape)
        print("Mean absolute output movement", float((before - after).abs().mean()))
    print("Exact recovery", torch.equal(model(x), before))
