"""Compare direct inhibition and a learned cross-depth link on CPU.

One independent panel of states, one original nn.Linear gate bank. Label
only which rows are wanted. Retain the actual live positive responses.
The link has no access to the grade or example index during the forward
pass. No final task accuracy can be inferred from gate success alone.
"""

from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass
from contextlib import nullcontext
import torch
from torch import nn
from safetensors.torch import save, load
from .inhibit import suppress
from .synapse import calibrate, cover, connect, Target, Gain
from .lesson import arrays, _save
from .object_store import canonical, require
from .readout import fingerprint
from .campaign import file_id
from .systems import finite
from .effects import repeated
from .collisions import Aliases
from .pressure import monitor


@dataclass(frozen=True)
class Signals:
    source: torch.Tensor
    states: torch.Tensor
    gate: torch.Tensor
    wanted: torch.Tensor
    group: torch.Tensor
    split: torch.Tensor

    def check(self):
        s, x, g = self.source, self.states, self.gate
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.dtype == torch.float32
                and t.ndim == 2
                and finite(t)
                for t in (s, x, g)
            )
            and s.size(0) == x.size(0)
            and g.size(1) == x.size(1),
            "source, states and gate must be aligned finite float32 matrices on CPU",
        )
        for v, kind in [
            (self.wanted, torch.bool),
            (self.group, torch.long),
            (self.split, torch.long),
        ]:
            require(
                isinstance(v, torch.Tensor)
                and v.device.type == "cpu"
                and v.dtype == kind
                and v.shape == (len(x),),
                "invalid assignment vectors",
            )
        require(
            0 <= self.split.min() and self.split.max() <= 2,
            "expected fit, validation and test splits",
        )
        used = set()
        for i in range(3):
            q = self.split == i
            group = set(self.group[q].tolist())
            require(
                (q & self.wanted).any()
                and (q & ~self.wanted).any()
                and len(group) >= 2
                and group.isdisjoint(used),
                "use independent groups, wanted and quiet states in every split",
            )
            used.update(group)
        return self


def toy(seed=43391):
    """Synthetic collision. The two routes share some identical late states."""
    rng = torch.Generator().manual_seed(seed)
    n = 288
    axis = torch.arange(n) // 2 % 12
    wanted = torch.arange(n) % 2 == 0
    direction = torch.linalg.qr(torch.randn(12, 12, generator=rng)).Q
    # Independent paired contexts, with the same late representation in
    # both halves. No linear edit of that representation can separate them.
    proto = torch.randn(n // 2, 16, generator=rng)
    q = torch.randn(5, 16, generator=rng) * 0.22
    x = proto.repeat_interleave(2, 0)
    x[:, 0] = 1.0
    q[0, 0] = 1.0
    q[0, 1:] *= 0.12
    signal = direction[axis] * (0.68 + 0.4 * torch.rand(n, 1, generator=rng))
    signal[~wanted] = 0.0
    signal += 0.03 * torch.randn(n, 12, generator=rng)
    return Signals(signal, x, q, wanted, torch.arange(n) // 2, torch.arange(n) // 96).check()


class Circuit(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.early = nn.Identity()
        self.late = nn.Linear(w.size(1), w.size(0), bias=False, device="meta")
        self.late.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.eval()

    def forward(self, source, states):
        self.early(source)
        return self.late(states)


def load_panel(source):
    return Signals(**arrays(source, set(Signals.__dataclass_fields__))).check()


def _compare(orig, now, want, tolerance):
    v = orig.relu()
    w = now.relu()
    same = ((v > 0) == (w > 0)).all(1)
    keep = (v - w).abs().amax(1) <= tolerance
    quiet = (w == 0).all(1)
    return torch.where(want, same & keep, quiet)


@torch.no_grad()
def _try(p, ids, kind, weights, movement):
    m = Circuit(p.gate)
    original = m(p.source[ids], p.states[ids])
    require(finite(original), "gate overflow")
    require(
        (original[p.wanted[ids]] > 0).any(1).all(), "wanted rows need positive reference activity"
    )
    before = []
    after = []
    statistics = {}
    ctx = nullcontext()
    if kind == "direct":
        m.late.weight.copy_(weights["gate"])
    if kind in ("cover", "variance"):
        g = Gain.restore(weights)
        ctx = connect(
            m, m.early, torch.arange(p.source.size(1)), [Target(m.late, 0, len(p.gate))], g
        )
    with ctx:
        for b in (11, 32):
            order = torch.arange(len(ids)) if b == 11 else torch.arange(len(ids) - 1, -1, -1)
            chunks = ids[order].split(b)
            with monitor({"gate": (m.late, lambda mod, args, z: z.relu())}) as measurements:
                out = torch.cat([m(p.source[t], p.states[t]) for t in chunks])[order.argsort()]
            require(finite(out), "nonfinite intervention")
            statistics[str(b)] = measurements["gate"]
            # The original comparison uses the identical schedule.
            clean = Circuit(p.gate)
            old = torch.cat([clean(p.source[t], p.states[t]) for t in chunks])[order.argsort()]
            want = p.wanted[ids]
            require((old[want] > 0).any(1).all(), "unstable reference activity")
            before.append(_compare(old, old, want, movement))
            after.append(_compare(old, out, want, movement))
    if kind == "direct":
        m.late.weight.copy_(p.gate)
    require(torch.equal(m(p.source[ids], p.states[ids]), original), "model was not restored")
    result = repeated(
        torch.stack(before).numpy(),
        torch.stack(after).numpy(),
        p.group[ids].numpy(),
        ids=ids.numpy(),
    )
    score = result["effect"]
    return dict(
        stable=score["after"],
        before=score["before"],
        total=len(ids),
        restored=True,
        activity=statistics,
        retention=result,
    )


@torch.no_grad()
def run(folder, source=None, *, rank=4, movement=0.01):
    path = Path(folder)
    p = toy() if source is None else load_panel(source)
    require(
        type(rank) is int
        and 0 < rank <= p.source.size(1)
        and type(movement) in (int, float)
        and 0 < movement <= 1.0,
        "bad rank or movement",
    )
    path.mkdir(parents=True)

    def emit(key, data):
        _save(path / (key + ".json"), canonical(data))

    I = [torch.where(p.split == i)[0] for i in range(3)]
    train = I[0]
    pos = train[p.wanted[train]]
    neg = train[~p.wanted[train]]
    body = {k: fingerprint(v) for k, v in vars(p).items()}
    emit(
        "plan",
        dict(
            hashes=body,
            generated=source is None,
            rank=rank,
            movement=movement,
            counts=list(map(len, I)),
            order=["direct", "variance", "cover"],
            selection="No observed losses on fit or validation. Maximize validation gains and then fit gains. Prefer direct for ties.",
        ),
    )
    require(
        (p.states[pos] @ p.gate.T > 0).any(1).all(),
        "a wanted training row has no positive drive to retain",
    )
    allowed = torch.stack([~p.wanted[train], p.wanted[train]], 1)
    diag = Aliases(p.states[train], allowed, protect=p.wanted[train])
    ceiling = diag.choose({"source": p.source[train]})
    emit("collisions", ceiling)
    print("Unavoidable training errors using only late states", ceiling["before"]["impossible"])
    records = {}
    best = None
    for name in ("direct", "variance", "cover"):
        if name == "direct":
            r = suppress(p.gate, p.states[pos], p.states[neg], movement=movement, limit=512)
            if r.weight is None:
                records[name] = dict(skipped=r.report["status"])
                continue
            data = {"gate": r.weight}
            design = r.report
        else:
            fit = calibrate if name == "variance" else cover
            try:
                g, design = fit(p.source[pos], p.source[neg], rank)
            except ValueError as exc:
                records[name] = dict(skipped=str(exc))
                continue
            data = g.payload()
        f = path / (name + ".safetensors")
        _save(f, save(data))
        saved = load(f.read_bytes())
        fit, dev = (_try(p, j, name, saved, movement) for j in I[:2])
        records[name] = dict(fit=fit, validation=dev, design=design, hash=file_id(f))
        eligible = all(t["retention"]["passes"] for t in (fit, dev))
        perf = (dev["stable"] - dev["before"], fit["stable"] - fit["before"])
        if eligible and perf[0] > 0 and (best is None or perf > best[0]):
            best = perf, name
    selected = best[1] if best else None
    emit("locked", dict(selected=selected, candidates=records, plan=file_id(path / "plan.json")))
    final = None
    if selected:
        f = path / (selected + ".safetensors")
        payload = f.read_bytes()
        from hashlib import sha256

        require(
            sha256(payload).hexdigest() == records[selected]["hash"]
            and body == {k: fingerprint(v) for k, v in vars(p).items()},
            "changed weights or panel",
        )
        final = _try(p, I[2], selected, load(payload), movement)
        final["screen_passed"] = bool(
            final["retention"]["passes"] and final["stable"] > final["before"]
        )
    outcome = dict(
        selected=selected,
        test=final,
        lock=file_id(path / "locked.json"),
        status="screen only",
        task="activation retention and suppression, not application accuracy",
    )
    emit("report", outcome)
    if final:
        print(
            f"{selected} | held-out rows {final['before']} -> {final['stable']} of {final['total']} | lost {len(final['retention']['lost_ever'])}"
        )
    else:
        print("No qualifying repair. Test split left unused.")
    print("This is an activation screen. Replay the complete model before using an edit.")
    print(path / "report.json")
    return outcome
