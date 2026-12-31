"""Collect frozen parent outputs, check the previous study, and trace the effect of the reader."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import torch
from counterpath import tally
from crossbook import KNOWN, advice
from delayed import diagnose
from repairs import windows
from safetensors.torch import load_file, save_file
from speechtest import blocks, getfile
from study import SEEDS, file_hash, predict, read, restore, setup, store


def panels(folder):
    src = getfile(folder, False)
    for later in [True, False]:
        pieces = list(blocks(folder, src, later=later))
        records = torch.cat([t for _, t in pieces])
        yield (
            ("late" if later else "early"),
            records[:, :-1],
            records[:, -1],
            [(k, len(t)) for k, t in pieces],
        )
    for i, pair in enumerate(KNOWN):
        x, y = windows(folder, pair, 32)
        yield f"books{i}", x, y, [(k, len(y) // 2) for k in pair]


def parent_refs(folder, s):
    return (
        read(folder / "selfrepair/last-lock.json")["models"][str(s)]["inhibit"],
        read(folder / "feedback/lock.json")["models"][str(s)],
    )


def cache(folder, name, data, origin):
    out = folder / "signals" / (name + ".safetensors")
    out.parent.mkdir(exist_ok=True, parents=True)
    record = out.with_suffix(".json")
    if record.exists():
        if read(record)["source"] != origin or read(record)["digest"] != file_hash(out):
            raise ValueError("Stale signal cache")
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        f = Path(tmp) / "w"
        save_file({k: v.contiguous().clone() for k, v in data.items()}, str(f))
        os.replace(f, out)
    store(record, {"source": origin, "digest": file_hash(out)})


def load(folder, name, s):
    path = folder / "signals" / f"{name}-{s}.safetensors"
    meta = read(path.with_suffix(".json"))
    if meta["digest"] != file_hash(path) or meta["source"]["models"] != list(
        parent_refs(folder, s)
    ):
        raise ValueError("Activation cache integrity check failed")
    return load_file(str(path))


def place(index, pieces):
    for name, n in pieces:
        if index < n:
            return [name, index]
        index -= n
    raise ValueError("Unexpected offset")


def summarize_input(x, y):
    return hashlib.sha256(
        torch.cat([x, y[:, None]], 1).byte().numpy().tobytes()
    ).hexdigest()


@torch.no_grad()
def observe(folder, name, x, y, pieces, verify=True):
    manifest = folder / "forecast" / f"observed-{name}.json"
    if manifest.exists():
        for s in SEEDS:
            load(folder, name, s)
        return
    first = restore(folder, parent_refs(folder, SEEDS[0])[1])
    z = predict(first.reader, x, 256)
    d = advice(z)
    input_digest = summarize_input(x, y)
    if ((d > 0).sum(1) > 1).any():
        raise ValueError("Expected at most one active reader channel")
    outcomes = {}
    for s in SEEDS:
        refs = parent_refs(folder, s)
        base, m = [restore(folder, r) for r in refs]
        for key, v in m.reader.state_dict().items():
            if not torch.equal(v, first.reader.state_dict()[key]):
                raise ValueError("Reader mismatch")
        b = predict(base, x)
        parts = []
        cells = []
        choice = z.argmax(1)
        ids = torch.arange(len(y))
        left = b.argmax(1)
        candidate = (
            (left != choice)
            & (d[ids, choice] > 0)
            & (b[ids, choice] + d[ids, choice] >= b[ids, left] - 1e-4)
        )
        for off in range(0, len(y), 256):
            sl = slice(off, off + 256)
            a, g, h = m.signals(x[sl])
            v = a + torch.relu(g - torch.relu(m.confirm(h)))
            parts.append(v + torch.relu(d[sl] - torch.relu(m.veto(h))))
            cells.append(h[candidate[sl]])
        out = torch.cat(parts)
        if (
            verify
            and name == "late"
            and not torch.equal(predict(m, x, 256).argmax(1), out.argmax(1))
        ):
            raise ValueError("Disagreement with full forward pass")
        row = tally(b, b, out, y)
        if name == "late":
            past = read(folder / "feedback/fresh.json")["scores"][str(s)]["revised"]
            for key in ("n", "native", "now", "wins", "losses"):
                if row[key] != past[key]:
                    raise ValueError("Recorded counts changed")
        pairs = ids[candidate]
        if ((left != out.argmax(1)) & ~candidate).any():
            raise ValueError("Unsafe pruning")
        masks = torch.cat(cells)
        signals = {
            "x": x[candidate],
            "pos": pairs,
            "y": y[candidate],
            "b": b[candidate],
            "z": z[candidate],
            "h": masks,
            "after": out[candidate].argmax(1),
        }
        cache(
            folder,
            f"{name}-{s}",
            signals,
            {"models": list(refs), "windows": input_digest, "count": len(x)},
        )
        causes = diagnose(s, x, y, b, out) if name == "late" else []
        lookup = {int(pos): i for i, pos in enumerate(pairs)}
        for c in causes:
            i = c["position"]
            k = int(choice[i])
            hidden = masks[lookup[i]]
            contribution = m.veto.weight[k] * hidden
            # A negative veto input permits the rival to win. Test the largest one independently.
            q = int(contribution.argmin())
            pre = float(m.veto.bias[k] + contribution.sum())
            edited = b[i].clone()
            edited[k] += torch.relu(
                d[i, k] - torch.relu(torch.tensor(pre) - contribution[q])
            )
            c.update(
                document=place(i, pieces),
                rival=k,
                neuron=q + 320,
                edge=float(contribution[q]),
                veto=pre,
                restore_one=int(edited.argmax()) == int(y[i]),
                cross=c["margin"] / c["boost"],
                raw=float(d[i, k]),
                extra=float(d[i, k] - c["margin"] - pre),
            )
        outcomes[s] = {"baseline": row, "traces": causes, "candidates": len(pairs)}
        print(name, s, len(pairs), row["wins"], row["losses"], flush=True)
    store(manifest, {"inputs": input_digest, "pieces": pieces, "scores": outcomes})


def run(folder):
    for name, x, y, pieces in panels(folder):
        observe(folder, name, x, y, pieces)


if __name__ == "__main__":
    run(setup(__doc__))
