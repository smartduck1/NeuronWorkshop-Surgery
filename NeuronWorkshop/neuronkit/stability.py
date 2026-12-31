"""Count exact retentions after matching identities across runs. Accept numeric NPZ input only."""

import json
from pathlib import Path
import numpy as np
import torch
from .envelope import gate_envelope, panel_report
from .tangent import margin_step
from .thought import paired_effect


def align(keys, order, answers):
    """Match every run back to keys. Reject duplicates, absent cases, extra keys or coercion."""

    def vector(a):
        return (
            isinstance(a, torch.Tensor)
            and a.dtype in (torch.int32, torch.int64)
            and a.device == keys.device
        )

    if (
        not isinstance(keys, torch.Tensor)
        or not vector(keys)
        or keys.ndim != 1
        or not len(keys)
        or len(keys.unique()) != len(keys)
    ):
        raise ValueError("one distinct integer key per reference case required")
    if (
        not vector(order)
        or not vector(answers)
        or order.ndim != 2
        or order.shape != answers.shape
        or order.size(1) != len(keys)
        or len(order) == 0
    ):
        raise ValueError("order and answers must be aligned integer matrices")
    expected, ix = keys.sort()
    observed, j = order.sort(1)
    if not torch.equal(observed, expected.expand_as(observed)):
        raise ValueError("every run must contain every reference key exactly once")
    return answers.gather(1, j)[:, ix.argsort()]


def review(keys, truth, previous, order, answers):
    choices = align(keys, order, answers)
    report = panel_report(previous, truth, choices)

    def identify(index):
        return keys[index].tolist()

    for name in ["protected_lost", "unstable", "new_consistent"]:
        report[name + "_ids"] = identify(report[name])
    report["preserved_everywhere"] = not report["protected_lost"]
    return report


def demo():
    # Four traces with deliberately different orders. A single regression cancels a new win.
    x = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    H = torch.cat([x, x + 0.01])
    old = torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 1.0]])
    targets = torch.tensor([0, 1, -2] * 2)
    fit, stats = gate_envelope(H, old, targets, positive=3.0, closed=-2.0)
    grad = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
    move, forecast = margin_step(
        grad, torch.tensor([-0.25, 0.9, 0.55]), target=0.4, budget=0.5
    )
    case = torch.tensor([81, 42, 10, 97, 23, 56])
    truth = torch.tensor([1, 0, 0, 1, 0, 1])
    prev = torch.tensor([1, 0, 0, 0, 1, 1])
    predictions = torch.tensor(
        [[1, 0, 0, 1, 1, 1], [1, 1, 0, 1, 1, 1], [1, 0, 0, 1, 0, 1], [1, 0, 0, 1, 1, 1]]
    )
    order = torch.stack([torch.arange(6).roll(i) for i in (0, 3, 1, 4)])
    r = review(case, truth, prev, case[order], predictions.gather(1, order))
    r.update(
        example=True,
        before=(H @ old.T).tolist(),
        after=(H @ fit.T).tolist(),
        gate_fit=stats,
        change=move.tolist(),
        prediction=forecast,
        paired_first_run=paired_effect(
            prev.tolist(), predictions[0].tolist(), truth.tolist(), [0, 0, 1, 1, 2, 2]
        ),
    )
    return r


def run(folder, source=None):
    folder = Path(folder)
    if source is None:
        data = demo()
    else:
        with np.load(source, allow_pickle=False) as z:
            names = ("keys", "truth", "previous", "order", "answers")
            if not all(k in z for k in names):
                raise ValueError("required tables are " + ", ".join(names))
            arrays = [z[k] for k in names]
            if any(
                a.dtype not in (np.dtype("int32"), np.dtype("int64")) for a in arrays
            ):
                raise ValueError("use signed int32 or int64 for every table")
            data = review(*(torch.from_numpy(a) for a in arrays))
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "comparison.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print("Consistent successes", data["always_correct"], "of", data["n"])
    print("Earlier wins lost on any run", len(data["protected_lost"]))
    print("New wins on all runs", len(data["new_consistent"]))
    print("Review", folder / "comparison.json")
