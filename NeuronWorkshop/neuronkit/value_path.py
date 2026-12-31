"""Add a value contribution to an existing experimental attention bank."""

from __future__ import annotations
import math
import torch
from .graft import _require
from .gqa import HeadBank, _real


@torch.no_grad()
def connect(bank, read, write, slot, *, amplitude=1.0, shares=None):
    """Use a genuinely free value coordinate in one shared KV head.

    read and write are hidden-width vectors. Every associated query keeps
    its current keys, queries and gates. shares gives a signed coefficient
    per query, defaulting to equal shares summing to one. This changes total
    energy before shared normalization, even at zero outgoing coefficient.
    Measure that separately when running an ablation. Inputs stay unmodified.
    """
    _require(
        isinstance(bank, HeadBank)
        and _real(bank.v_proj)
        and bank.v_proj.ndim == 2
        and _real(bank.o_proj)
        and bank.o_proj.ndim == 2,
        "expected a physical attention bank",
    )
    d, w = bank.v_proj.shape
    q = bank.o_proj.size(1) // d
    _require(
        q >= 1
        and bank.o_proj.shape == (w, q * d)
        and bank.q_proj.shape == (q * d, w)
        and bank.k_proj.shape == (d, w)
        and bank.sqk.shape == bank.s_gate.shape == (q * d,)
        and bank.gate_proj.shape == (q * d, w)
        and type(slot) is int
        and 0 <= slot < d
        and all(
            _real(t) and t.shape == (w,) and t.device == bank.v_proj.device for t in (read, write)
        )
        and type(amplitude) in (int, float)
        and math.isfinite(amplitude)
        and amplitude > 0,
        "expected one KV group, two aligned projections and a valid slot",
    )
    a = bank.payload()
    _require(all(_real(x) and x.device == bank.v_proj.device for x in a.values()), "malformed bank")
    v = a["v_proj"]
    o = a["o_proj"].view(w, q, d)
    _require(not v[slot].any() and not o[:, :, slot].any(), "occupied value or output projection")
    if shares is None:
        shares = torch.full((q,), 1.0 / q, device=v.device, dtype=torch.double)
    _require(
        _real(shares) and shares.shape == (q,) and shares.device == v.device and shares.any(),
        "invalid head shares",
    )
    v[slot] = (read.double() * amplitude).to(v)
    o[:, :, slot] = (write.double()[:, None] * shares.double() / amplitude).to(o)
    _require(finite_path(v[slot], o[:, :, slot]), "path overflow or underflow")
    return HeadBank(**a)


def finite_path(x, y):
    return _real(x) and _real(y) and x.any() and y.any()
