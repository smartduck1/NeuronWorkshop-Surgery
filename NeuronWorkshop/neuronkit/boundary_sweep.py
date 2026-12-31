"""Transfer the same hidden prefix in both directions between model versions.

Trace before and after with visits.trace. Run sweep once in each model,
using the corresponding recipient first, then pair the receipts. This
keeps only one model resident. Every event is an independent experiment,
including its self transfer. Decisions can flip more than once. Do not
binary search the depth or attribute a distributed effect to one neuron.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require
from .systems import finite
from .visits import Record, swap, differences


@dataclass(frozen=True)
class Receipt:
    home: Record
    away: Record
    reference: torch.Tensor
    names: tuple[str, ...]
    positions: tuple[int, ...] | None
    transferred: torch.Tensor
    stamps: tuple

    def check(self):
        self.home.verify()
        self.away.verify()
        require(self.stamps == _stamp(self.reference, self.transferred), "changed sweep result")


def _stamp(*fields):
    return tuple(
        (id(x), x._version, x.data_ptr(), x.shape, x.dtype, x.device, x.stride()) for x in fields
    )


def _row(x, b, row):
    require(
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and len(x) == b
        and x.shape[1] >= 2
        and x.is_floating_point()
        and finite(x),
        "runner must return finite [batch, choices] scores",
    )
    with torch.inference_mode(False):
        return x[row].detach().to("cpu", copy=True)


def _same(x, y):
    return (
        x.dtype == y.dtype
        and x.shape == y.shape
        and torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
    )


@torch.no_grad()
def sweep(
    sites,
    run,
    ids,
    row,
    home,
    away,
    *,
    events=None,
    offset=0,
    positions=None,
    max_bytes=256 * 1024**2,
):
    """Collect one direction. Return 2+2*k runner calls for k events.

    home and away are unmodified records for the same semantic prefix.
    run(ids) returns [batch,choices] scores in a fixed order from a
    fresh forward. No reused state. Verify every control on the selected
    row, including an unmodified replay at the end. max_bytes limits
    returned score storage. Masks and any extra inputs remain your
    responsibility. Never call this during deployment.
    """
    require(
        callable(run)
        and home is not away
        and type(max_bytes) is int
        and max_bytes > 0
        and isinstance(ids, torch.Tensor)
        and ids.ndim in (2, 3)
        and type(row) is int
        and 0 <= row < len(ids),
        "need two records, a runner and a valid row",
    )
    diff = differences(home, away)
    names = tuple(diff["events"] if events is None else events)
    require(
        names and all(type(e) is str and e in diff["events"] for e in names), "unknown sweep events"
    )
    wanted = set(names)
    require(
        len(wanted) == len(names) and names == tuple(n for n in diff["events"] if n in wanted),
        "use distinct visit names in execution order",
    )
    pos = None if positions is None else tuple(positions)
    baseline = _row(run(ids.clone()), len(ids), row)
    require(
        baseline.numel() * baseline.element_size() * (len(names) + 1) <= max_bytes,
        "score budget exhausted",
    )
    values = []
    for name in names:
        for src in (home, away):
            z = swap(sites, run, ids, row, src, name, offset=offset, positions=pos)
            y = _row(z, len(ids), row)
            require(
                y.shape == baseline.shape and y.dtype == baseline.dtype,
                "decision shape or type changed",
            )
            if src is home:
                require(_same(y, baseline), "self transfer changed scores")
            else:
                values.append(y)
    require(_same(_row(run(ids.clone()), len(ids), row), baseline), "runner drift")
    home.verify()
    away.verify()
    with torch.inference_mode(False):
        table = torch.stack(values)
    return Receipt(home, away, baseline, names, pos, table, _stamp(baseline, table))


def pair(before, after):
    """Pair reciprocal sweeps. Report both choices and the full logit gaps.

    before is observed with the earlier model as recipient. after is
    observed with the later one. A complete exchange reproduces both
    donor choices. A third choice remains visible. Nothing here certifies
    that any choice is correct. A zero winning margin means a tie.
    """
    require(
        isinstance(before, Receipt)
        and isinstance(after, Receipt)
        and before.home is after.away
        and before.away is after.home
        and before.names == after.names
        and before.positions == after.positions,
        "need reciprocal sweeps from the same records, events and positions",
    )
    before.check()
    after.check()
    left, right = before.reference, after.reference
    require(left.shape == right.shape and left.dtype == right.dtype, "incompatible readouts")
    a, b = int(left.argmax()), int(right.argmax())
    require(a != b, "need a changed decision")

    def grade(x):
        x = x.double()
        z = x.topk(2).values
        row = dict(choice=int(x.argmax()), gap=float(z[0] - z[1]), preference=float(x[b] - x[a]))
        require(
            finite(x.new_tensor([row["gap"], row["preference"]])), "unrepresentable decision margin"
        )
        return row

    rows = []
    for i, name in enumerate(before.names):
        u, v = grade(before.transferred[i]), grade(after.transferred[i])
        rows.append(
            dict(
                event=name,
                before=u,
                after=v,
                forward=u["choice"] == b,
                reverse=v["choice"] == a,
                reciprocal=u["choice"] == b and v["choice"] == a,
                third=any(j not in (a, b) for j in (u["choice"], v["choice"])),
            )
        )
    return dict(
        before=grade(left),
        after=grade(right),
        trials=rows,
        complete=sum(int(t["reciprocal"]) for t in rows),
        other=sum(int(t["third"]) for t in rows),
        positions=before.positions,
    )
