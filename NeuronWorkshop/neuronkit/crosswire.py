"""Compile intersecting sources into native grouped attention channels.

Each path multiplies one retrieved value by the sigmoid of a second
direction and sends it into an existing residual stream. A single source
can drive several paths. No case IDs, prompt parsing or system state are
part of a compiled weight bank.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .graft import _require
from .gqa import HeadBank, append
from .systems import finite


def _float(w):
    return isinstance(w, torch.Tensor) and w.is_floating_point() and finite(w)


def _validate(value, gate, send, source, bias):
    _require(
        all(_float(t) and t.ndim == 2 and t.device == value.device for t in (value, gate, send)),
        "need finite matrices on one device",
    )
    n, d = gate.shape
    _require(
        value.size(1) == d
        and send.shape == (d, n)
        and isinstance(source, torch.Tensor)
        and source.dtype == torch.long
        and source.shape == (n,)
        and source.device == value.device
        and 0 <= source.min()
        and source.max() < len(value)
        and _float(bias)
        and bias.shape == (n,)
        and bias.device == value.device,
        "invalid routing or geometry",
    )
    return n, d


@dataclass(frozen=True)
class Wiring:
    head: HeadBank
    bias: torch.Tensor
    slots: torch.Tensor
    groups: int
    copies: int

    def trial(self, attention, **options):
        """Reversible, in-place installation on an isolated compatible model."""
        return append(attention, self.head, gate_bias=self.bias, **options)

    def payload(self):
        """Tensor-only payload. Re-open with from_payload and an explicit layout."""
        return dict(
            self.head.payload(), bias=self.bias.detach().clone(), slots=self.slots.detach().clone()
        )

    @classmethod
    def from_payload(cls, payload, *, head_dim, queries):
        """Load after verifying provenance separately. Validate physical geometry on install."""
        _require(
            isinstance(payload, dict)
            and all(type(i) is int and i > 0 for i in (head_dim, queries))
            and set(payload)
            == {
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "sqk",
                "s_gate",
                "bias",
                "slots",
            },
            "missing or unknown weights",
        )
        _require(all(_float(t) for k, t in payload.items() if k != "slots"), "invalid weights")
        slots = payload["slots"]
        bias = payload["bias"]
        _require(
            isinstance(slots, torch.Tensor)
            and slots.dtype == torch.long
            and slots.ndim == 1
            and len(slots)
            and len(slots.unique()) == len(slots)
            and slots.min() >= 0
            and bias.ndim == 1
            and slots.max() < len(bias)
            and len(bias) % (head_dim * queries) == 0
            and payload["v_proj"].ndim == 2,
            "wrong slot geometry",
        )
        count = len(bias) // (head_dim * queries)
        head = HeadBank(**{k: t for k, t in payload.items() if k not in ("bias", "slots")})
        from .gqa import _shapes

        spec = _shapes(head.v_proj.size(1), head_dim, queries, count)
        _require(
            all(getattr(head, k).shape == shape for k, shape in spec.items()),
            "inconsistent head geometry",
        )
        copies = ((slots // (head_dim * queries)) * head_dim + slots % head_dim).unique().numel()
        return cls(head, bias, slots, count, copies)


@torch.no_grad()
def evaluate(x, value, gate, send, source, bias):
    """Return raw pre-normalization write and per-path activity for isolated tokens.

    Evaluate held-out features. This deliberately omits the original head's
    shared normalization, the residual update, and all downstream computation.
    It is a diagnostic, never a full-model forecast.
    """
    n, d = _validate(value, gate, send, source, bias)
    _require(
        _float(x) and x.ndim == 2 and x.size(1) == d and x.device == value.device, "invalid states"
    )
    z = x.double()
    a = (z @ value.double().T)[:, source]
    b = z @ gate.double().T + bias.double()
    r = a * torch.sigmoid(b)
    result = r @ send.double().T
    _require(finite(a) and finite(b) and finite(result), "overflow in routes")
    return result, r


@torch.no_grad()
def compile_paths(
    value,
    gate,
    send,
    source,
    bias,
    *,
    head_dim,
    queries,
    s_gate_scale,
    amplitude=0.1,
    max_bytes=256 * 1024**2,
    closed=-96.0,
):
    """Compile paths at the minimum KV group count for this channel assignment.

    Each of the n gate rows selects a value row via source[n] and writes
    through send[:,i]. Up to queries paths share one stored copy of a value.
    For the extra heads Q and K are zero. With a causal mask this gives
    the mean across available positions. Exact single-observation algebra
    assumes one position (e.g., a fused visual and acoustic embedding).
    Do not assume selectivity at longer sequence lengths. Use compile_group
    to learn positional reads. Also check competition in the shared norm.

    Unit scale convention matches gqa.append. A closed gate offset suppresses
    unassigned copies. It is not an exact mathematical zero in all dtypes.
    max_bytes applies to the assembled float32 bank, bias and channel index.
    """
    n, d = _validate(value, gate, send, source, bias)
    _require(
        all(type(i) is int and i > 0 for i in (head_dim, queries, max_bytes))
        and all(
            type(v) in (int, float) and math.isfinite(v) and v > 0
            for v in (s_gate_scale, amplitude)
        )
        and type(closed) in (int, float)
        and math.isfinite(closed)
        and closed <= -20.0,
        "invalid group policy",
    )
    ids = source.tolist()
    queues = {}
    slot_ids = []
    distinct = []
    for i in ids:
        old = queues.get(i)
        if old is None or old[1] == queries:
            old = (len(distinct), 0)
            distinct.append(i)
        row, q = old
        queues[i] = (row, q + 1)
        slot_ids.append((row // head_dim * queries + q) * head_dim + row % head_dim)
    count = (len(distinct) + head_dim - 1) // head_dim
    k = count * head_dim
    r = k * queries
    _require(4 * ((3 * r + 2 * k) * d + 3 * r) + 8 * n <= max_bytes, "head exceeds budget")

    def zero(*shape):
        return torch.zeros(shape, dtype=torch.float32, device=value.device)

    slots = torch.tensor(slot_ids, device=value.device, dtype=torch.long)
    offsets = zero(r).fill_(float(closed))
    offsets[slots] = bias.float()
    v = zero(k, d)
    v[: len(distinct)] = value[distinct].float() * amplitude
    g = zero(r, d)
    g[slots] = gate.float()
    w = zero(d, r)
    w[:, slots] = send.float() / amplitude
    head = HeadBank(zero(r, d), zero(k, d), v, g, w, zero(r), zero(r).fill_(1.0 / s_gate_scale))
    _require(all(finite(t) for t in (offsets, v, g, w, head.s_gate)), "nonfinite compiled weights")
    return Wiring(head, offsets, slots, count, len(distinct))
