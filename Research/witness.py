"""Independent recurrent evidence for screening risky interventions on unfamiliar prefixes."""

import zipfile
from pathlib import Path

import torch
from crossbook import KNOWN, Reader
from observations import observe
from study import PAIR, corpus, freeze, read, restore, setup, store
from torch.nn import functional as F


def sources(folder):
    corpus(folder, pair=PAIR)
    exclude = {k for pair in KNOWN for k in pair}
    samples = {}
    with zipfile.ZipFile(folder / "gutenberg.zip") as z:
        for path in sorted(z.namelist()):
            if path.endswith(".txt") and Path(path).stem not in exclude:
                raw = z.read(path).replace(b"\r\n", b"\n")
                samples[Path(path).stem] = (
                    torch.frombuffer(bytearray(raw), dtype=torch.uint8)
                    .long()
                    .clamp_max_(127)
                )
    if len(samples) != 10:
        raise ValueError("Unexpected training roster")
    return samples


def train(folder, samples):
    torch.manual_seed(77291)
    model = Reader()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    logs = []
    for step in range(2200):
        if step in (1500, 2020):
            opt.param_groups[0]["lr"] *= 0.4
        draw = torch.cat(
            [
                v[:-16384].unfold(0, 33, 1)[torch.randint(len(v) - 16384 - 32, (6,))]
                for v in samples.values()
            ]
        )
        score = model.stream(draw[:, :32])
        loss = F.cross_entropy(score[:, 8:].reshape(-1, 128), draw[:, 9:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 440 == 0:
            logs.append([step + 1, float(loss.detach())])
            print("Control reader", logs[-1], flush=True)
    record = freeze(folder, model, "forecast/witness")
    record.update(kind="reader", context=32)
    return {
        "checkpoint": record,
        "training": list(samples),
        "log": logs,
        "excluded_tail": 16384,
    }


def run(folder):
    p = folder / "forecast/witness.json"
    samples = sources(folder)
    if not p.exists():
        store(p, train(folder, samples))
    restore(folder, read(p)["checkpoint"])
    # No example includes any character from the training partition or the old test tail.
    raw = torch.cat([x[-16384:-8192].unfold(0, 33, 1) for x in samples.values()])
    observe(
        folder,
        "development",
        raw[:, :-1],
        raw[:, -1],
        [(name, 8160) for name in samples],
    )


if __name__ == "__main__":
    run(setup(__doc__))
