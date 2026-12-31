"""Protect a neural link against rotations outside its measured subspace.

For an existing energy gate P, add only rows needed to raise the weak
singular values to a floor. Keeps all existing rows. The augmented energy
cannot decrease in exact arithmetic. This is appropriate only when ANY
large source activation should pass. Quiet controls must still be quiet.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from .synapse import Gain
from .object_store import require
from .systems import finite
from .stateflow import _tensor


@dataclass(frozen=True)
class Bound:
    gain: Gain
    report: dict


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0.0


@torch.no_grad()
def reinforce(gain, live, quiet, *, contraction=2.0, reserve=0.05, max_bytes=256 * 1024**2):
    """Return a new Gain and measurements without altering the old module.

    At the stored weight values, the ideal real-arithmetic energy of
    states of norm at least min_live / contraction should clear the top
    edge in every direction. Verify the measured singular value in float64.
    reserve sets a positive safety factor for the target singular value.
    This is a numerical check, not a proof for a device or later quantizer.
    Budget excludes backend factorization workspace and caller-owned data.
    """
    require(
        isinstance(gain, Gain)
        and not gain.training
        and gain.projection.dtype == torch.float32
        and gain.interval.dtype == torch.float32
        and _tensor(gain.projection, 2)
        and _tensor(gain.interval, 1)
        and gain.interval.shape == (2,)
        and 0 <= float(gain.interval[0]) < float(gain.interval[1]),
        "invalid energy gate",
    )
    p = gain.projection.detach()
    require(
        all(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and _tensor(t, 2)
            and t.size(1) == p.size(1)
            and t.device == p.device
            for t in (live, quiet)
        ),
        "bad protection panel",
    )
    require(
        _number(contraction)
        and contraction >= 1
        and _number(reserve)
        and reserve < 1
        and type(max_bytes) is int
        and max_bytes > 0,
        "bad contraction, margin or memory bound",
    )
    rows, d = p.shape
    budget = 8 * (7 * d * d + 6 * rows * d + (len(live) + len(quiet)) * (3 * d + 2 * rows))
    require(budget <= max_bytes, "energy guard exceeds max_bytes")
    lo, hi = map(float, gain.interval.tolist())
    smallest = float(live.double().norm(dim=1).amin())
    radius = smallest / contraction
    require(_number(radius), "there is no positive live norm")
    needed = math.sqrt(hi) / radius
    target = needed * (1.0 + reserve)
    require(_number(target) and target < torch.finfo(torch.float32).max, "unrepresentable floor")
    # Wide matrices need the full right basis. Avoid a huge left basis
    # in the tall case. Pad only singular values of the mathematical null space.
    _, s, v = torch.linalg.svd(p.double(), full_matrices=rows < d)
    values = s.new_zeros(d)
    values[: len(s)] = s
    low = values < target
    extra = ((target - values[low]) * (target + values[low])).sqrt()[:, None] * v[low]
    joined = torch.cat([p, extra.float()], 0)
    require(finite(joined) and len(joined) >= d, "failed to construct complete basis")
    measured = torch.linalg.svdvals(joined.double())
    floor = float(measured.amin())
    require(_number(floor) and floor > needed, "singular value floor lost on storage")
    fitted = Gain(joined, lo, hi)
    quiet_max = float(fitted.energy(quiet).amax())
    live_min = float(fitted.energy(live).amin())
    require(
        _number(live_min)
        and live_min >= hi
        and math.isfinite(quiet_max)
        and 0 <= quiet_max <= lo
        and (fitted(live) == 1.0).all()
        and (fitted(quiet) == 0.0).all(),
        "unwanted movement on controls",
    )
    return Bound(
        fitted,
        dict(
            previous_rows=rows,
            added_rows=len(extra),
            width=d,
            live=len(live),
            quiet=len(quiet),
            old_minimum=float(values.amin()),
            minimum=floor,
            required=needed,
            measured_radius=math.sqrt(hi) / floor,
            requested_radius=radius,
            smallest_live=smallest,
            quiet_peak=quiet_max,
            live_floor=live_min,
            estimated_bytes=budget,
        ),
    )
