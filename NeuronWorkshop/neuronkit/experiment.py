"""Two trained tiny classifiers, a real paired neuron edit, observed outcomes and exact rollback."""

from pathlib import Path
import json
import torch
from torch import nn
import numpy as np
from .graft import transplant, Surgery, record_inputs, expand_pair
from .paths import find_routes
from .screen import choose, changes


def panels(seed, n, separated):
    rng = torch.Generator().manual_seed(seed)

    def data(index):
        x = torch.randn(n, 8, generator=rng)
        x[:, index : index + 3] *= 3
        z = x[:, index : index + 3]
        y = (z + 0.3 * z.roll(1, dims=1)).argmax(1)
        if separated:
            # A positive control. Independent three-dimensional subspaces in a common rotated basis.
            rotation = torch.linalg.qr(
                torch.randn(8, 8, generator=torch.Generator().manual_seed(659))
            ).Q
            x = z @ rotation[index : index + 3]
        return x, y

    return {"task": data(0), "protected": data(3)}


def train(pair):
    x, y = pair
    m = nn.Sequential(
        nn.Linear(8, 32, bias=False), nn.ReLU(), nn.Linear(32, 3, bias=False)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.045)
    for _ in range(90):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    return m.eval()


@torch.no_grad()
def assess(m, panel):
    return {k: m(x).argmax(1).eq(y).tolist() for k, (x, y) in panel.items()}


def activations(m, x):
    with torch.no_grad(), record_inputs(m, "2") as rows:
        m(x)
    return rows[0].numpy()


def trial(out, separated):
    from safetensors.torch import save_file

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(887)
    train_cases, cal, dev, test = [
        panels(904 + i, count, separated)
        for i, count in enumerate((1250, 450, 240, 300))
    ]
    host = train(train_cases["protected"])
    donor = train(train_cases["task"])
    x, y = cal["task"]
    a = activations(donor, x)
    p = activations(donor, cal["protected"][0])
    cos = nn.functional.normalize(donor[2].weight.detach().T, dim=1).numpy()
    np.savez(
        out / "activations.npz", task=a, labels=y.numpy(), protected=p, alignment=cos
    )
    rank = find_routes(a, y.numpy(), p, cos, top=6)
    order = list(
        dict.fromkeys(
            item["index"]
            for round_ in zip(*rank)
            for item in round_
            if item["direction"] == 1
        )
    )
    if not order:
        raise ValueError("no positively aligned routes")
    old = activations(host, cal["protected"][0])
    cost = (old**2).mean(0) ** 0.5 * host[2].weight.detach().norm(dim=0).numpy()
    sites = np.argsort(cost)[: len(order)].tolist()
    mapping = None
    if separated:
        orig = host
        host = expand_pair(orig, ("0", "2"), len(order))
        sites = list(range(32, 32 + len(order)))
        if assess(host, dev) != assess(orig, dev):
            raise AssertionError("widening drift")
        _, s, v = torch.linalg.svd(cal["protected"][0], full_matrices=False)
        protected = v[s > s.max() * 1e-5]
        mapping = torch.eye(8) - protected.T @ protected
    save_file(host.state_dict(), out / "base.safetensors")
    baseline = {k: v.detach().clone() for k, v in host.named_parameters()}
    original = assess(host, dev)
    results = {}
    plans = {}
    for n in sorted({1, min(3, len(order)), min(6, len(order)), len(order)}):
        for blend in (0.25, 0.5, 1.0):
            key = f"{n:02d} cells at {blend:g}"
            surgery = transplant(
                host,
                donor,
                host_pair=("0", "2"),
                donor_pair=("0", "2"),
                host_ids=sites[:n],
                donor_ids=order[:n],
                blend=blend,
                input_map=mapping,
            )
            with surgery.trial():
                results[key] = assess(host, dev)
            plans[key] = surgery
    verdict = choose(original, results)
    chosen = verdict["selected"]
    # Retain a diagnostic trial even if the promotion rule abstains.
    name = chosen or max(
        results, key=lambda k: sum(results[k]["task"]) + sum(results[k]["protected"])
    )
    plan = plans[name]
    patch = out / "trial.safetensors"
    digest = plan.save(patch)
    before = assess(host, test)
    with Surgery.load(host, patch).trial():
        after = assess(host, test)
    report = {k: changes(before[k], after[k]) for k in test}
    for k, w in host.named_parameters():
        if not torch.equal(baseline[k].view(torch.uint8), w.detach().view(torch.uint8)):
            raise AssertionError("rollback mismatch")
    ok = bool(
        chosen
        and report["task"]["wins"]
        and not any(row["losses"] for row in report.values())
    )
    summary = dict(
        seed=887,
        diagnostic=name,
        pass_on_holdout=ok,
        holdout=report,
        development=verdict,
        rank=rank,
        host_order=sites,
        donor_order=order,
        rollback=True,
        patch_sha256=digest,
    )
    with (out / "report.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print("Development selection", chosen or "abstained")
    print("Tested trial", name)
    for k, r in report.items():
        print(
            k,
            r["baseline"],
            "->",
            r["candidate"],
            "/",
            r["n"],
            "gains",
            len(r["wins"]),
            "losses",
            len(r["losses"]),
        )
    print("Holdout guard", "passed" if ok else "rejected")
    print("Original bytes restored. Evidence saved to", out)
    return summary


def run(out):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for case in ("separated", "overlap"):
        print("Experiment /", case)
        trial(out / case, case == "separated")
