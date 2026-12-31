"""Test a real inference intervention on a tiny fitted CPU network.

A bank of synthetic inputs is independently encoded in each half of a hidden
state. A second linear read is attached to the first half. It also flows
through the normal path. Compare changing the two signal paths together
against changing either one alone. No row labels reach the forward pass.
"""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
from . import relay_audit, relay_swap
from .campaign import restored
from .lesson import arrays, _save
from .object_store import require, canonical
from .readout import fingerprint


def sample(seed=42671):
    """Synthetic feature recognition with independent fitting and query rows."""
    require(type(seed) is int and 0 <= seed < 2**63, "supply a nonnegative seed")
    g = torch.Generator().manual_seed(seed)
    proto = torch.randn(5, 32, generator=g, dtype=torch.float64)
    proto = nn.functional.normalize(proto)

    def make(n):
        y = torch.arange(n) % 5
        return proto[y] + torch.randn(n, 32, generator=g, dtype=torch.float64) * 0.32, y

    t, y = make(1000)
    x, y2 = make(400)

    def fit(v):
        return torch.linalg.solve(
            v.T @ v + 0.1 * torch.eye(v.size(1)), v.T @ nn.functional.one_hot(y, 5).double()
        ).T.contiguous()

    return dict(
        states=x,
        weight=fit(t),
        direct=fit(t[:, :16]),
        columns=torch.arange(16),
        target=y2,
        stratum=torch.arange(len(x)) % 2,
    )


class Observer(nn.Module):
    def __init__(self, weight, direct, columns):
        super().__init__()
        self.register_buffer("columns", columns.clone())
        self.site = nn.Identity()
        self.a = nn.Parameter(weight.clone(), requires_grad=False)
        self.b = nn.Parameter(direct.clone(), requires_grad=False)
        self._pending = None

    @contextmanager
    def reader(self):
        def read(m, args):
            require(self._pending is None, "reader was already called")
            self._pending = args[0][:, self.columns] @ self.b.T

        with self.site.register_forward_pre_hook(read):
            try:
                yield
            finally:
                self._pending = None

    def forward(self, x):
        y = self.site(x)
        side = self._pending
        self._pending = None
        require(side is not None, "reader missing")
        return y @ self.a.T + side, side


def unique(scores):
    require(
        bool(torch.isfinite(scores).all()) and bool((scores.topk(2).values.diff(dim=1) < 0).all()),
        "invalid readout or tied winners",
    )
    return scores.argmax(-1)


@torch.no_grad()
def exercise(states, weight, direct, columns, target, stratum, *, seed=6693):
    """Measure additive class scores W x + D x[columns]. CPU matrices only."""
    x = states
    values = (states, weight, direct, columns, target, stratum)
    require(
        all(
            isinstance(z, torch.Tensor)
            and z.layout == torch.strided
            and z.device.type == "cpu"
            and z.numel() > 0
            and not z.requires_grad
            for z in values
        ),
        "supply detached CPU tensors",
    )
    require(
        x.ndim == weight.ndim == direct.ndim == 2
        and x.size(1) == weight.size(1)
        and x.dtype == weight.dtype == direct.dtype
        and x.dtype in (torch.float64, torch.float32)
        and 1 < len(weight)
        and direct.shape == (len(weight), len(columns))
        and columns.ndim == 1
        and columns.dtype == torch.long
        and 0 <= int(columns.min())
        and int(columns.max()) < x.size(1)
        and columns.unique().numel() == len(columns)
        and all(
            t.dtype == torch.long and t.shape == (len(x),) and int(t.min()) >= 0
            for t in (target, stratum)
        )
        and target.max() < len(weight),
        "incompatible scores, columns or labels",
    )
    require(
        8 * (x.numel() + weight.numel() + direct.numel() + len(x) * len(weight)) <= 48 * 1024**2,
        "demonstration too large",
    )
    m = Observer(weight, direct, columns).eval()
    pos = torch.zeros(len(x), dtype=torch.long)
    with restored(m), m.reader():
        with relay_swap.split_input(m.site, columns, pos) as first:
            base, s = m(x)
        signal = unique(s)
        native = unique(x @ weight.T)
        original = unique(base)
        pop = relay_audit.design(signal, stratum, seed=seed)
        raw = first["signal"]

        def evaluate(reader, norm):
            with relay_swap.split_input(
                m.site, columns, pos, expected=raw, readers=reader, native=norm
            ) as event:
                t, u = m(x)
            require(event["verified"], "incomplete observation")
            if reader is None:
                require(torch.equal(s, u), "reader isolation failed")
            return t

        copy = evaluate(raw, raw)
        require(torch.equal(base, copy), "self-copy changed scores")
        outcomes = {}
        for mode in ("joint", "native", "reader"):

            def exchange(idx):
                alt = raw[idx]
                return unique(
                    evaluate(None if mode == "native" else alt, None if mode == "reader" else alt)
                )

            outcomes[mode] = relay_audit.transfer(
                signal,
                stratum,
                pop,
                original,
                unique(copy),
                exchange(pop.sham),
                exchange(pop.cross),
            )
        replay, _ = m(x)
        require(torch.equal(base, replay), "did not restore answers")
    return dict(
        seed=seed,
        source=fingerprint(*values),
        rows=len(x),
        answers=int((original == target).sum()),
        native_alone=int((native == target).sum()),
        direct_alone=int((signal == target).sum()),
        routes=outcomes,
        self_copy=True,
        restored=True,
    )


def run(folder, source=None, *, seed=6693):
    """Save aggregate measurements in a fresh folder. Never exports weights."""
    data = (
        sample()
        if source is None
        else arrays(
            source,
            ("states", "weight", "direct", "columns", "target", "stratum"),
            limit=48 * 1024**2,
        )
    )
    record = exercise(**data, seed=seed)
    record["origin"] = "synthetic" if source is None else "provided linear readouts"
    p = Path(folder)
    p.mkdir()
    _save(p / "report.json", canonical(record))
    print(
        record["origin"],
        "| original",
        record["answers"],
        "of",
        record["rows"],
        "| self-copy and restoration verified",
    )
    for k, trial in record["routes"].items():
        c = trial["cross"]
        print(
            k,
            "| followed donor signal",
            c["followed_signal"],
            "of",
            c["eligible_signal"],
            "| within-category changes",
            trial["sham"]["changed"],
        )
    return record
