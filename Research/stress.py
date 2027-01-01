"""Evaluate internal recovery without giving the model the original values or locations."""

from __future__ import annotations

from time import perf_counter

import torch
from counterpath import FRESH
from cycles import draw, shock, split
from healing import HOLD, HealingRule, Resilient, contact, group, install, ungroup
from study import PAIR, corpus, file_hash, read, restore, setup, store

FAULTS = (
    "intact",
    "growth",
    "one",
    "three",
    "four",
    "erasure",
    "scattered",
    "overload",
    "dense",
)


def faults(clean, legacy, seed):
    g = torch.Generator().manual_seed(seed + 69646)
    x = contact(clean)
    tiles = group(x)
    ids = torch.rand(len(tiles), 32, generator=g).argsort(1)
    noise = torch.randn(tiles.shape, generator=g) * 0.018
    yield "intact", x
    yield "growth", contact(legacy)
    for count, label in [(1, "one"), (3, "three"), (4, "four"), (7, "overload")]:
        yield label, ungroup(tiles + noise * (ids < count).unsqueeze(-1))
    yield "erasure", ungroup(tiles * (ids >= 2).unsqueeze(-1))
    mask = torch.zeros(len(x))
    mask[torch.randperm(len(x), generator=g)[:32]] = 1
    yield "scattered", x + mask[:, None] * ungroup(noise)
    yield "dense", x + ungroup(noise) * 0.15


def compare(correct, bad, after, y):
    gold = correct.argmax(1)
    initial = bad.argmax(1)
    out = after.argmax(1)
    damaged = initial != gold
    return {
        "n": len(y),
        "changed_before": int(damaged.sum()),
        "changed_after": int((out != gold).sum()),
        "new_misses": int(((out != gold) & ~damaged).sum()),
        "right_before": int((gold == y).sum()),
        "right_damaged": int((initial == y).sum()),
        "right_restored": int((out == y).sum()),
        "max_logit_error": float((after - correct).abs().max()),
    }


def controls(trained):
    with torch.random.fork_rng():
        torch.manual_seed(4815)
        untouched = HealingRule().eval()
        learned_code = HealingRule().eval()
        learned_code.load_state_dict(untouched.state_dict())
        with torch.no_grad():
            learned_code.encoder.copy_(trained.encoder)
    return {"random": untouched, "learned_code": learned_code, "trained": trained}


@torch.no_grad()
def run(folder):
    rec = read(folder / "healing/trained.json")
    trained = restore(folder, rec["checkpoint"]).rule
    rules = controls(trained)
    lock = folder / "healing/plan.json"
    store(
        lock,
        {
            "learned": rec,
            "seeds": HOLD,
            "faults": FAULTS,
            "books": FRESH[0],
            "methods": list(rules),
        },
    )
    d = corpus(folder, pair=PAIR)
    test = corpus(folder, pair=FRESH[0])
    examples = torch.cat([test[k + "_test"][::8][:1024] for k in ("old", "new")])
    x, y = examples[:, 1:-1], examples[:, -1]
    runs = []
    for seed in HOLD:
        checkpoints = read(folder / f"cycles/{seed}/results.json")["cycles"]
        first = read(folder / f"history/{seed}/manifest.json")["entries"][0]
        for i in range(5):
            parent = restore(
                folder, first if i == 0 else checkpoints[i - 1]["clean"]["checkpoint"]
            )
            s = seed * 1000 + i + 1
            clean, ids = split(parent, s)
            disturbed, _, _ = shock(clean, ids, s, draw(d, s + 141, 256)[:, 1:-1])
            clean_logits = clean(x)
            states = contact(clean)
            for kind, w in faults(clean, disturbed, s):
                row = {"seed": seed, "cycle": i + 1, "fault": kind, "channels": len(w)}
                for name, rule in rules.items():
                    trial = Resilient.from_net(clean, rule)
                    install(trial, w)
                    # Evaluate the damaged forward directly. It cannot trigger repair.
                    damaged = trial.b(trial.hidden(x))
                    start = perf_counter()
                    repaired = trial(x)
                    ms = 1000 * (perf_counter() - start)
                    residual = contact(trial) - states
                    e = float(residual.norm())
                    before = float((w - states).norm())
                    result = compare(clean_logits, damaged, repaired, y)
                    next_scores = trial.b(trial.hidden(x))
                    if not torch.equal(repaired, next_scores):
                        raise ValueError(
                            "The healing rule did not persist a physical weight change"
                        )
                    row[name] = {
                        **result,
                        **trial.last,
                        "before": before,
                        "after": e,
                        "ms": ms,
                        "model_coefficients": sum(
                            p.numel() for p in clean.parameters()
                        ),
                        "extra": trial.memory.numel() + rec["coefficients"],
                    }
                runs.append(row)
        print("Stress complete", seed, flush=True)
    store(folder / "healing/stress.json", {"lock": file_hash(lock), "runs": runs})


if __name__ == "__main__":
    run(setup(__doc__))
