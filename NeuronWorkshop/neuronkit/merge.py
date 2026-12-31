"""Combine alternative output edits on calibration data, then attempt one replay."""

from pathlib import Path
import torch
from .lesson import Panel, _model, _save, arrays
from .mixtures import choose
from .strength import study
from .object_store import canonical, require
from .systems import finite
from .readout import fingerprint
from .ranking import _accept
from .campaign import file_id


def demo():
    """Two synthetic proposals. Each fixes one class and can displace another."""
    gen = torch.Generator().manual_seed(680284)
    basis = torch.linalg.qr(torch.randn(16, 16, dtype=torch.double, generator=gen))[0].float()
    a, b, c, d, e = basis[:5]
    w = torch.stack(
        [0.38 * a, 0.95 * b + 0.67 * a + 0.67 * c, 0.33 * c, 0.95 * d, 0.88 * d + 0.13 * e]
    )
    candidates = w.repeat(2, 1, 1)
    candidates[0, 0] += 1.36 * a + 1.10 * b
    candidates[1, 2] += 1.36 * c + 1.10 * b
    labels = torch.tensor([0, 2, 1, 3]).repeat(60)
    x = basis[labels] + 0.045 * torch.randn(240, 16, generator=gen)
    ok = labels[:, None] == torch.arange(5)
    ok[:, 4] = labels == 3
    i = torch.arange(len(x))
    return Panel(w, x, ok, i // 80, i // 2).validate(), candidates


@torch.no_grad()
def propose(layer, states, candidates, accepted, *, group=None, max_bytes=512 * 1024**2, **options):
    """Return a Mixture. Search on supplied calibration inputs only.

    scores are measured at each whole endpoint. Nonnegativity and a total
    mass of at most one give a convex blend with the original. To allow
    reversal, pass signed=True. Every previously correct decision is a
    guard even within partially correct groups. A new group only counts if
    it is complete. Replay with LiveChain before using any proposal.
    """
    require(
        type(layer) is torch.nn.Linear
        and not layer.training
        and layer.bias is None
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and "forward" not in vars(layer),
        "expected plain bias-free eval Linear",
    )
    w = layer.weight
    require(
        w.device.type == "cpu"
        and w.dtype in (torch.float32, torch.float64)
        and finite(w)
        and isinstance(states, torch.Tensor)
        and states.device == w.device
        and states.dtype == w.dtype
        and states.ndim == 2
        and states.size(1) == w.size(1)
        and finite(states)
        and isinstance(candidates, torch.Tensor)
        and candidates.ndim == 3
        and candidates.shape[1:] == w.shape
        and candidates.device == w.device
        and candidates.dtype == w.dtype
        and len(candidates) >= 2
        and finite(candidates),
        "need matching CPU states and at least two candidate matrices",
    )
    n, c = len(states), len(w)
    require(
        group is None
        or isinstance(group, torch.Tensor)
        and group.shape == (n,)
        and group.device == w.device
        and group.dtype == torch.long,
        "bad group labels",
    )
    require(
        set(options) <= {"budget", "margin", "nodes", "time_limit", "signed"},
        "unknown blend setting",
    )
    reserve = 8 * n * c * (10 + 6 * len(candidates))
    require(type(max_bytes) is int and reserve < max_bytes, "endpoint scores exceed workspace")
    base = layer(states).double()
    ok = _accept(accepted, base)
    differences = torch.stack(
        [torch.nn.functional.linear(states, u).double() - base for u in candidates]
    )
    ids, ix = (torch.arange(n) if group is None else group).unique(sorted=True, return_inverse=True)
    old = ok.gather(1, base.argmax(1, keepdim=True)).flatten()
    full = torch.ones(len(ids), dtype=torch.bool).scatter_reduce_(0, ix, old, "amin")
    guarded = full[ix]
    # A correct decision in an incomplete group is also a mandatory
    # singleton. A zero priority excludes it from the recovery objective.
    extra = torch.where(old & ~guarded)[0]
    take = torch.cat((torch.arange(n), extra))
    labels = torch.cat((ix, torch.arange(len(ids), len(ids) + len(extra))))
    need = torch.cat((guarded, torch.ones_like(extra, dtype=torch.bool)))
    rewards = torch.cat((torch.ones(n, dtype=torch.long), torch.zeros_like(extra)))
    r = choose(
        base[take],
        differences[:, take],
        ok[take],
        groups=labels,
        require=need,
        priority=rewards,
        max_bytes=max_bytes - reserve,
        **options,
    )
    r.report.update(original_groups=ids.tolist(), extra_protected_rows=extra.tolist())
    return r


def load(source):
    values = arrays(
        source,
        {"weight", "states", "accepted", "split", "group", "candidates"},
        tensor_keys=("candidates",),
    )
    candidates = values.pop("candidates")
    return Panel(**values).validate(), candidates


@torch.no_grad()
def evaluate(panel, candidates, folder, *, margin=0.12, budget=1.0, signed=False, synthetic=False):
    panel.validate()
    layer = _model(panel)
    take = panel.split != 2
    selected = propose(
        layer,
        panel.states[take],
        candidates,
        panel.accepted[take],
        group=panel.group[take],
        margin=margin,
        budget=budget,
        signed=signed,
    )
    directory = Path(folder)
    directory.mkdir(parents=True)
    plan = dict(
        protocol=1,
        source=file_id(Path(__file__)),
        data=panel.identity(),
        edits=fingerprint(candidates),
        margin=margin,
        budget=budget,
        signed=signed,
        synthetic=synthetic,
        analysis=selected.report,
        coefficients=None if selected.coefficients is None else selected.coefficients.tolist(),
    )
    _save(directory / "blend.json", canonical(plan))
    result = dict(
        selected=plan["coefficients"],
        restored=True,
        exported=False,
        status=selected.report["status"],
    )
    if selected.coefficients is not None:
        endpoint = selected.combine(panel.weight, candidates)
        # The second screen may reduce the total magnitude. The composition
        # stays fixed. It selects before opening the test and logs its own replay.
        check = study(
            panel,
            endpoint,
            directory / "replay",
            margin=min(margin, 0.01),
            synthetic_data=synthetic,
        )
        result.update(
            status=check["status"],
            restored=check["restored"],
            exported=check["exported"],
            verification=file_id(directory / "replay" / "report.json"),
        )
        if check["selected"]["status"] == "selected":
            amount = check["selected"]["strength"]
            result.update(
                share=amount, approximate_coefficients=[v * amount for v in plan["coefficients"]]
            )
    require(
        fingerprint(candidates) == plan["edits"]
        and panel.identity() == plan["data"]
        and torch.equal(layer.weight, panel.weight),
        "parent or candidate changed",
    )
    _save(directory / "result.json", canonical(result))
    return result


def run(folder, source=None, **settings):
    panel, candidates = demo() if source is None else load(source)
    result = evaluate(panel, candidates, folder, synthetic=source is None, **settings)
    print("Calibration coefficients", result["selected"])
    print("Final status", result["status"])
    print("Inspect", Path(folder) / "result.json")
    if "verification" in result:
        print("Replay report", Path(folder) / "replay" / "open.html")
    return result
