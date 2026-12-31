"""Reuse the exact event rectangles when trial costs or protected sets change.

Inputs use the same convention as phase_surface.select. Compile once per
set of measured scores and transition bands. Freeze a CPU snapshot. A
search scores compact corners, then verifies every raw event on the winner.
The snapshot belongs to that model, batch, storage format and data alone.
Rebuild it after any change to the evidence. Never share trial IDs as
inference inputs.
"""

from __future__ import annotations
import numpy as np
import torch
from . import gain_surface as grid
from .object_store import require
from .phase_intervals import _cpu, _dense
from .phase_surface import Choice, _edges, _rectangles


class Index:
    """Reprice complete event timelines, with exact integer priorities."""

    def __init__(self, clock, phase, labels, group, clocks, leads, *, max_bytes=512 * 1024**2):
        require(
            _cpu(clock)
            and clock.ndim == 1
            and len(clock) > 0
            and _cpu(phase)
            and phase.ndim == 2
            and len(phase) == len(clock)
            and phase.size(1) >= 2
            and _cpu(labels, dtype=torch.long)
            and labels.shape == clock.shape
            and all(_cpu(t) and t.ndim == 2 and t.size(1) == 2 for t in (clocks, leads)),
            "invalid event tables",
        )
        need = 32 * phase.numel() + 1824 * len(clock) + 96 * (len(clocks) + len(leads)) + 8192
        require(
            type(max_bytes) is int
            and need <= max_bytes
            and len(clock) * (len(leads) + 1) < 1 << 60,
            "event index exceeds memory budget",
        )
        n = _dense(group, len(clock))
        self.trials = n
        self.events = len(clock)
        require(
            int(labels.min()) >= -1
            and int(labels.max()) < phase.size(1)
            and bool(torch.isfinite(clock).all() and torch.isfinite(phase).all()),
            "invalid time evidence",
        )
        x = _edges(clocks, False)
        y = _edges(leads, True)
        s = clock.detach().double().numpy()
        pair, category = phase.detach().double().topk(2, dim=1)
        ok = (labels == category[:, 0]).numpy()
        live = (labels >= 0).numpy()
        margin = (pair[:, 0] - pair[:, 1]).numpy()
        require(np.isfinite(margin).all(), "nonfinite lead")
        g = group.numpy()
        origin = np.arange(n, dtype=np.int64) + 1
        a, b, code = _rectangles(s, margin, ok, live, g, n, x, y, origin)
        useful = (a > 0) & (b > 0)
        w, h, q = a[useful], b[useful], code[useful]

        # Distinct positive ends are enough. With no positive corner
        # every case fails. Keep (0,0) as the deterministic tie choice.
        def compact(v, size):
            ends, idx = np.unique(v, return_inverse=True)
            axis = np.r_[np.int64(0), ends[ends < size]]
            return axis, idx.astype(np.int64, copy=False) + 1

        ax, wx = compact(w, len(x))
        ay, hy = compact(h, len(y))
        self._state = tuple(
            np.array(v, copy=True, order="C")
            for v in (
                x,
                y,
                ax,
                ay,
                wx,
                hy,
                np.abs(q) - 1,
                np.sign(q),
                np.argsort(wx, kind="stable"),
                s,
                margin,
                live,
                ok,
                g,
            )
        )
        self.size = sum(a.nbytes for a in self._state)
        for array in self._state:
            array.flags.writeable = False
        self.shape = len(ax), len(ay)

    def search(
        self,
        *,
        priority=None,
        protected=None,
        compiled=False,
        method="auto",
        max_bytes=512 * 1024**2,
    ):
        """Re-evaluate priorities without rebuilding scores or the union boundary."""
        n = self.trials
        (x, y, ax, ay, w, h, owner, sign, order, c, s, live, ok, g) = self._state
        require(
            type(compiled) is bool
            and method in ("auto", "tree", "table")
            and type(max_bytes) is int
            and max_bytes >= 256 * (n + len(w) + len(ay)) + 64 * len(g) + 8192,
            "invalid repricing budget or engine",
        )
        weights = torch.ones(n, dtype=torch.long) if priority is None else priority
        hard = torch.zeros(n, dtype=torch.bool) if protected is None else protected
        require(
            _cpu(weights, dtype=torch.long)
            and _cpu(hard, dtype=torch.bool)
            and weights.shape == hard.shape == (n,)
            and int(weights.min()) >= 0
            and int(weights.max()) * n < 1 << 56,
            "invalid event priorities",
        )
        step = int(weights.sum()) + 1
        require((step + int(weights.max())) * (n + 2 * len(g)) < 1 << 58, "excessive score range")
        score = weights + step * hard.long()
        value = score.numpy()[owner] * sign
        free = max_bytes - 256 * (n + len(w) + len(ay)) - 64 * len(g) - 8192
        if len(w):
            use = method
            if use == "auto":
                required = (len(ax) + 1) * (len(ay) + 1)
                use = (
                    "table"
                    if required
                    <= min(free // (8 if compiled else 24), max(1024, 32 * len(w)), 2**21)
                    else "tree"
                )
            if use == "tree":
                fn = grid._kernels()[1] if compiled else grid._sweep
                raw = fn(w, h, value, order, len(ax), len(ay))
            else:
                _, raw = grid._route(w, h, value, len(ax), len(ay), "table", compiled, None, free)
            i, j, best, positions = map(int, raw)
        else:
            i = j = best = positions = 0
            use = "empty"
        a, b = int(ax[i]), int(ay[j])
        act = (c >= x[a, 1]) & (s >= y[b, 1]) & ok
        silent = (c <= x[a, 0]) | (s <= y[b, 0])
        fail = np.where(live, ~act, ~silent)
        hit = torch.from_numpy(np.bincount(g[fail], minlength=n) == 0)
        require(int(score[hit].sum()) == best, "winner disagrees with raw event data")
        report = dict(
            events=len(g),
            trials=n,
            passed=int(hit.sum()),
            protected=int(hard.sum()),
            breaches=int((hard & ~hit).sum()),
            credit=int(weights[hit].sum()),
            score=best,
            choices=len(x) * len(y),
            method=use,
            rectangles=len(w),
            positions=positions + 1,
            missed=int((live & fail).sum()),
            extra=int((~live & fail).sum()),
            shape=self.shape,
            bytes=self.size,
        )
        return Choice(
            (a, b), torch.tensor(np.stack([x[a], y[b]])), hit, torch.from_numpy(fail), report
        )
