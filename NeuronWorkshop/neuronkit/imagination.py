"""CPU teaching example. The host model study is separate, in evidence/imagination.json."""

import json
from pathlib import Path

import torch
from torch.nn.functional import silu

from .forecast import visual_basis, forecast_rows
from .interchange import donors, fit_interchange
from .rotation import make_cases


@torch.no_grad()
def demo(seed=206):
    """Learn to predict a tiny future view from a noisy encoding, then train a separate reader."""
    rng = torch.Generator().manual_seed(seed)

    def noise(*dims):
        return torch.randn(*dims, generator=rng)

    # Four translated texture banks plus held-out perturbations. No language model here.
    frames = noise(4, 1, 12) + 0.04 * noise(4, 16, 12)
    code, _, _ = visual_basis(frames, 3)
    embed = noise(4, 15)

    def data(split):
        rows = make_cases(split)
        start = torch.tensor([z["x"] + 2 * z["y"] for z in rows])
        move = torch.tensor([[2.0 * z["cw"] - 1.0] for z in rows])
        final = torch.tensor([z["final_x"] + 2 * z["final_y"] for z in rows])
        states = torch.cat([code[start], move], 1) @ embed
        states += 0.13 * noise(len(rows) // 2, 15).repeat_interleave(2, 0)
        states = torch.cat([states, torch.ones(len(rows), 1)], 1)
        return rows, states, code[start], move, final

    _, x, b, m, a = data("train")
    timing = torch.zeros(16, 1)
    timing[-1] = 12.0
    gate, up, down, _ = forecast_rows(x, b, m, code[a], timing, contrast=12.0)
    # Vary the future independently of the receiver's nuisance context.
    bridge = noise(3, 24)
    nuisance = noise(5, 24)
    worlds = (code @ bridge)[:, None, :] + (noise(48, 5) @ nuisance)[None, :, :]
    reader = fit_interchange(worlds, code, centering=2.0)
    rows, h, _, _, target = data("novel")
    latent = (silu(h @ gate) * (h @ up)) @ down
    ctx = noise(len(rows), 5) @ nuisance
    axis = torch.tensor([v["axis"] for v in rows])

    def bit(z):
        return (z >> axis) & 1

    def decode(signal):
        observed = (ctx + signal @ bridge) @ reader
        return bit((observed @ code.T).argmax(1))

    y = bit(target)
    correct = decode(latent) == y
    record = dict(
        kind="synthetic CPU illustration",
        seed=seed,
        questions=len(rows),
        units=up.size(1),
        correct=int(correct.sum()),
        both=int(correct.reshape(-1, 2).all(1).sum()),
        removed=int((decode(torch.zeros_like(latent)) == y).sum()),
    )
    for k in ("same", "relevant", "irrelevant"):
        ids = donors(rows, k)
        moved = decode(latent[ids])
        record[k] = dict(
            correct_for_original=int((moved == y).sum()),
            correct_for_donor_state=int((moved == bit(target[ids])).sum()),
            changed=int((moved != decode(latent)).sum()),
        )
    return record


def run(folder):
    result = demo()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder / "demo.json").write_text(report + "\n", encoding="utf-8")
    print(report)
