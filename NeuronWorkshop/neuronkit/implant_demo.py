"""Repeat a physical hidden-neuron experiment on a small CPU model."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import torch
from torch import nn
from safetensors.torch import save
from .object_store import require, canonical
from .lesson import Panel, arrays, _save
from .campaign import file_id
from .readout import fingerprint
from .tiles import tiled
from .relay import normalized
from .implant import fit, forecast
from .breakpoints import trace


@dataclass(frozen=True)
class ModelPanel:
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    rate: torch.Tensor
    read: torch.Tensor
    states: torch.Tensor
    accepted: torch.Tensor
    active: torch.Tensor
    split: torch.Tensor
    group: torch.Tensor

    def check(self):
        Panel(self.read.T, self.states, self.accepted, self.split, self.group).validate()
        n, d = self.states.shape
        bank = (self.gate, self.up, self.down, self.rate)
        require(
            self.states.dtype == torch.float32
            and self.gate.ndim == 2
            and self.gate.shape == self.up.shape == self.down.T.shape
            and self.gate.size(1) == d
            and self.rate.shape == (d,)
            and self.active.dtype == torch.bool
            and self.active.shape == (n,)
            and self.active.device.type == "cpu"
            and all(
                v.device.type == "cpu"
                and v.layout == torch.strided
                and v.dtype == torch.float32
                and not v.requires_grad
                and v.numel()
                and torch.isfinite(v).all()
                for v in bank
            ),
            "need an unscaled CPU float32 unit MLP",
        )
        require(
            all((self.active[self.split == s] == t).any() for t in (True, False) for s in range(3)),
            "each split needs both targets and quiet samples",
        )
        require(
            4 * n * (14 * d + 9 * len(self.gate) + 6 * self.read.size(1)) < 512 * 1024**2,
            "panel too large for the CPU demonstration",
        )
        return self


def demo():
    """Two overlapping clusters. One loses an association. All data are synthetic."""
    gen = torch.Generator().manual_seed(391443)

    def rand(*s):
        return torch.randn(*s, generator=gen)

    width, neurons = 40, 61
    t = torch.arange(240)
    y = t % 4
    active = t % 8 < 4
    v = torch.linalg.qr(rand(width, width).double())[0].float()
    p = torch.where(active, 1, -1)
    x = v[1 + y + 4 * active.long()] + p[:, None] * v[0] * 0.8 + 0.035 * rand(len(t), width)
    x = torch.nn.functional.normalize(x)
    axes = v[1:5] + 0.9 * v[[6, 5, 7, 8]]
    return ModelPanel(
        rand(neurons, width) * 0.15,
        rand(neurons, width) * 0.12,
        rand(width, neurons) * 0.18,
        torch.full((width,), 0.31),
        axes.T.contiguous() * 5,
        x,
        torch.nn.functional.one_hot(y, 4).bool(),
        active,
        t // 80,
        t // 8,
    ).check()


def load(source):
    return ModelPanel(**arrays(source, ModelPanel.__dataclass_fields__)).check()


class UnitMLP(nn.Module):
    def __init__(self, panel):
        super().__init__()

        def linear(t):
            m = nn.Linear(t.size(1), t.size(0), bias=False, device="meta")
            m.weight = nn.Parameter(t.clone(), requires_grad=False)
            return m

        self.gate_proj = linear(panel.gate)
        self.up_proj = linear(panel.up)
        self.down_proj = linear(panel.down)
        self.act_fn = nn.SiLU()
        self.suv_scale = 1.0
        self.suv_gate = nn.Parameter(torch.ones(len(panel.gate)), requires_grad=False)
        self.suv_up = nn.Parameter(torch.ones_like(self.suv_gate), requires_grad=False)
        self.ffn_sub_norm = nn.Identity()
        self.ffn_sub_norm.eps = 1.0e-6
        self.eval()

    def hidden(self, x):
        return self.act_fn(self.gate_proj(x) * self.suv_gate) * (self.up_proj(x) * self.suv_up)

    def forward(self, x):
        a = self.hidden(x)
        b = torch.rsqrt(a.square().sum(-1, keepdim=True) + self.ffn_sub_norm.eps)
        return self.down_proj(a * b)


class Block(nn.Module):
    def __init__(self, panel):
        super().__init__()
        self.mlp = UnitMLP(panel)
        self.register_buffer("rate", panel.rate.clone())
        self.register_buffer("read", panel.read.clone())
        self.eval()

    def forward(self, x):
        return normalized(x, self.mlp(x), self.rate) @ self.read


def _hit(score, y):
    return y.gather(1, score.argmax(dim=1, keepdim=True)).flatten()


def _checks(p, index, model, parts):
    active = p.active[index]
    x = p.states[index]
    accepted = p.accepted[index]
    n = len(index)
    z = model.mlp(x)
    power = model.mlp.hidden(x).square().sum(1)
    original = model(x)
    forecast_delta, energy = forecast(x, z, power, p.rate, p.read, parts)
    estimate = original.double() + forecast_delta
    before = tuple(id(v) for v in model.parameters())
    mute = list(parts)
    mute[1] = torch.zeros_like(parts[1])
    with tiled([model], {0: mute}):
        require(torch.equal(original, model(x)), "silent bank changed the original scores")
    trials = {}
    history = {}
    for name, width, order in (
        ("full", n, torch.arange(n)),
        ("reverse", 7, torch.arange(n - 1, -1, -1)),
        ("repeat", n, torch.arange(n)),
    ):
        reference = torch.cat([model(x[j]) for j in order.split(width)])[order.argsort()]
        tape = []

        def watch(_, args, result):
            tape.append(result.detach().clone())

        with tiled([model], {0: parts}) as new, new[0].activity.register_forward_hook(watch):
            scores = torch.cat([model(x[j]) for j in order.split(width)])[order.argsort()]
        require(
            before == tuple(id(v) for v in model.parameters()) and torch.equal(original, model(x)),
            "failed rollback",
        )
        activity = torch.cat(tape)[order.argsort()]
        require(
            torch.isfinite(activity).all()
            and torch.isfinite(scores).all()
            and torch.isfinite(reference).all(),
            "nonfinite replay",
        )
        prior = _hit(reference, accepted)
        now = _hit(scores, accepted)
        history[name] = (prior, now, scores.argmax(1))
        trials[name] = dict(
            count=n,
            targets=int(active.sum()),
            before=int(prior.sum()),
            after=int(now.sum()),
            new=index[now & ~prior].tolist(),
            lost=index[prior & ~now].tolist(),
            changed=int((scores.argmax(1) != reference.argmax(1)).sum()),
            forecast_misses=index[estimate.argmax(1) != scores.argmax(1)].tolist(),
            forecast_max_error=float((estimate - scores.double()).abs().max()),
            active=int(activity.any(1).sum()),
            leakage=int(activity[~active].any(1).sum()),
            control_drift=int((scores[~active] != reference[~active]).any(1).sum()),
        )
    old = torch.stack([v[0] for v in history.values()]).any(0)
    new = torch.stack([v[1] for v in history.values()]).all(0)
    same = torch.equal(history["full"][2], history["repeat"][2])
    passes = bool(
        (~old & new & active).any()
        and not (old & ~new).any()
        and same
        and not any(s["leakage"] or s["control_drift"] for s in trials.values())
    )
    path = trace(
        [str(i) for i in index.tolist()],
        {
            "forecast": _hit(estimate, accepted).tolist(),
            "actual": history["full"][1].tolist(),
            "stable": new.tolist(),
        },
        previous=old.tolist(),
    )
    return dict(
        schedules=trials,
        restored=True,
        energy=energy,
        decision=passes,
        before_any=int(old.sum()),
        after_all=int(new.sum()),
        lost=index[old & ~new].tolist(),
        gained=index[~old & new].tolist(),
        identical_repeat=same,
        paths=path,
    )


@torch.no_grad()
def _sweep(p, model, parts, folder, model_id, steps):
    """Select within 0..1.25 on calibration only. A blocked review exports nothing."""
    from .implant import _hidden, _activation
    from .vocabulary import trajectory
    from .arc import prepare, reopen
    from .rollout_store import identity
    from .curve_store import edit_id

    idx = torch.where(p.split == 0)[0]
    x = p.states[idx]
    n = len(x)
    y = p.accepted[idx]
    raw = torch.arange(y.size(1)).expand_as(y)
    ids = raw.masked_fill(~y, -1).sort(dim=1, descending=True).values[:, : int(y.sum(1).max())]
    maximum = 1.25
    weight = (parts[1].double() * maximum).to(parts[1])
    proposal = edit_id(
        parts, model=model_id, path="unit MLP up bank, inner post final 1e-6", endpoint=maximum
    )
    lines = {}
    observed = {}
    bindings = {}
    for name, width, order in (
        ("full", n, torch.arange(n)),
        ("reverse", 7, torch.arange(n - 1, -1, -1)),
    ):

        def panel(fn):
            return torch.cat([fn(x[j]) for j in order.split(width)])[order.argsort()]

        def activation(v):
            g, s = _hidden(v, parts, 1.0)
            return _activation(v, weight, g, s)

        end = panel(activation)
        z = panel(model.mlp)
        power = panel(model.mlp.hidden).square().sum(1)
        lines[name] = trajectory(x, z, power, torch.zeros_like(end), end, p.rate, parts[2])
        observed[name] = panel(model)
        bindings[name] = identity(
            dict(
                x=x,
                order=order,
                accepted=y,
                group=p.group[idx],
                observed=observed[name],
                z=z,
                power=power,
                end=end,
            ),
            model=model_id,
            tokenizer="numeric",
            settings=dict(width=width),
        )
    v = prepare(
        p.read.T,
        lines,
        ids,
        decision=idx,
        case=p.group[idx],
        bindings=bindings,
        edit=proposal,
        observed=observed,
    )
    key = v.save(folder / "paths")
    archived = reopen(folder / "paths", receipt=key, bindings=bindings, edit=proposal)
    result = archived.search(steps=steps, radius=max(1, steps // 1000), protect_rows=True)
    result.update(receipt=key, maximum=maximum)
    q = result["selection"]
    if q is not None:
        factor = q["strength"] * maximum
        installed = list(parts)
        installed[1] = (parts[1].double() * factor).to(parts[1])
        result.update(multiplier=factor)
        result["prediction"] = {k: t.tolist() for k, t in archived.predict(q["strength"]).items()}
        parts = tuple(installed)
    else:
        parts = None
    _save(folder / "paths.json", canonical(result))
    return parts, result


@torch.no_grad()
def experiment(panel, folder, *, margin=0.25, origin="custom", sweep=0):
    """One fit. No test access for candidate selection. Replay before export."""
    p = panel.check()
    folder = Path(folder)
    require(
        type(sweep) is int and (sweep == 0 or 10 <= sweep <= 10**9),
        "sweep must be zero or 10 to one billion",
    )
    require(
        not folder.exists()
        and type(margin) in (float, int)
        and math.isfinite(margin)
        and margin > 0
        and type(origin) is str
        and origin,
        "use a new output folder and a positive margin",
    )
    folder.mkdir(parents=True)
    model = Block(p)
    initial = fingerprint(*model.state_dict().values())
    spec = dict(
        source=origin,
        model=initial,
        version=207,
        margin=margin,
        sweep=sweep,
        inputs={k: fingerprint(v) for k, v in vars(p).items()},
        policy="any earlier success must survive every layout, quiet rows unchanged, at least one new stable target per split",
    )
    _save(folder / "plan.json", canonical(spec))
    x = p.states[(p.split == 0) & p.active]
    power = model.mlp.hidden(x).square().sum(1)
    q = fit(
        x,
        model.mlp(x),
        power,
        p.rate,
        p.read,
        model(x),
        p.accepted[(p.split == 0) & p.active],
        p.states[(p.split == 0) & ~p.active],
        margin=margin,
        clearance=0.05,
        send_gain=20.0,
        gate_options=dict(low=20.0, high=110.0, off=145.0, ridge=0.04),
        iterations=6,
    )
    report = dict(
        status=q.report["status"],
        fit=q.report,
        plan=file_id(folder / "plan.json"),
        replay={},
        export=None,
    )
    parts = q.parts
    if parts is not None and sweep:
        parts, trace_search = _sweep(p, model, parts, folder, initial, sweep)
        report["search"] = trace_search
        if parts is None:
            report["status"] = "withheld at sweep"
    if parts is not None:
        frozen = fingerprint(*parts)
        _save(folder / "selection.json", canonical(dict(bank=frozen, fit=q.report)))
        for i, k in enumerate(("calibration", "development", "test")):
            ids = torch.where(p.split == i)[0]
            require(fingerprint(*parts) == frozen, "candidate drift")
            record = _checks(p, ids, model, parts)
            report["replay"][k] = record
            _save(folder / (k + ".json"), canonical(record))
            if not record["decision"]:
                report["status"] = "withheld at " + k
                break
        else:
            require(
                fingerprint(*model.state_dict().values()) == initial
                and fingerprint(*parts) == frozen,
                "source or bank changed",
            )
            _save(
                folder / "bank.safetensors",
                save(dict(zip(("gate", "up", "down", "suv_gate", "suv_up"), parts))),
            )
            report.update(status="passed", export=file_id(folder / "bank.safetensors"))
    require(fingerprint(*model.state_dict().values()) == initial, "source model changed")
    report["restored"] = True
    _save(folder / "report.json", canonical(report))
    return report


def run(folder, source=None, *, margin=0.25, sweep=0):
    panel = load(source) if source else demo()
    r = experiment(
        panel,
        folder,
        margin=margin,
        sweep=sweep,
        origin="provided panel" if source else "synthetic demo",
    )
    if "search" in r:
        print("Calibration sweep", r["search"]["status"], "receipt", r["search"]["receipt"])
    for name, v in r["replay"].items():
        print(
            name, v["before_any"], "->", v["after_all"], "stable successes,", len(v["lost"]), "lost"
        )
    print("Status", r["status"], "in", folder)
    return r
