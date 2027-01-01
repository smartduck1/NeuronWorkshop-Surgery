"""Run all joint interventions through the full exported network."""

import torch
from closed_loop import run
from study import setup

if __name__ == "__main__":
    folder = setup(__doc__)
    torch.set_num_threads(3)
    run(folder, agreement=True)
