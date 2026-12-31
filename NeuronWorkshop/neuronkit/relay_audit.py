"""Locate a wrong answer between two readouts and challenge a causal explanation.

Use a fixed, independently specified map for the early and later readouts.
A matching early mistake is an association. Test actual full-model behavior
under a self-copy, a within-category exchange and a between-category exchange.
Partners are selected only from the recorded signal and nuisance strata.
Balanced permutations preserve the entire marginal activation distribution
within each stratum. They cannot guarantee realistic joint hidden states.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
import random
import torch
from .object_store import require


def _vector(x, size=None):
    return (
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.layout == torch.strided
        and x.ndim == 1
        and x.dtype == torch.int64
        and x.numel() > 0
        and (size is None or x.numel() == size)
    )


def _validate(arrays, max_bytes, per):
    require(
        _vector(arrays[0]) and type(max_bytes) is int and max_bytes >= 16384 + len(arrays[0]) * per,
        "expected a nonempty CPU vector and sufficient workspace",
    )
    n = len(arrays[0])
    require(
        all(_vector(x, n) and int(x.min()) >= 0 for x in arrays),
        "expected matching nonnegative int64 vectors",
    )
    return n


def _choose(n, select):
    if select is None:
        return torch.ones(n, dtype=torch.bool)
    require(
        isinstance(select, torch.Tensor)
        and select.layout == torch.strided
        and select.device.type == "cpu"
        and select.shape == (n,)
        and select.dtype == torch.bool,
        "require an aligned Boolean subset",
    )
    return select


def _tally(keep, **groups):
    return {k: int((keep & v).sum()) for k, v in groups.items()}


def trail(target, early, late, answer, *, select=None, max_bytes=128 * 1024**2):
    """Count eight correctness histories and distinguish repeated wrong identities.

    Group keys are three bits in early, late, output order. Supply common
    class IDs and unique out-of-set IDs. Do not use argmax as a label for
    an all-zero or tied measurement. Score those as a separate condition.
    """
    n = _validate([target, early, late, answer], max_bytes, 96)
    keep = _choose(n, select)
    e = early == target
    m = late == target
    a = answer == target
    bits = e.long() * 4 + m.long() * 2 + a.long()
    hist = torch.bincount(bits[keep], minlength=8)
    return dict(
        n=int(keep.sum()),
        trajectory={format(i, "03b"): int(c) for i, c in enumerate(hist)},
        **_tally(
            keep,
            early=e,
            late=m,
            final=a,
            early_right_final_wrong=e & ~a,
            late_right_final_wrong=m & ~a,
            early_rescued=~e & a,
            late_rescued=~m & a,
            repeated_early=~a & (answer == early),
            repeated_late=~a & (answer == late),
            same_mistake_throughout=~a & (answer == early) & (answer == late),
            other_than_early=~a & ~e & (answer != early),
            other_than_late=~a & ~m & (answer != late),
        ),
    )


@dataclass(frozen=True)
class Partners:
    sham: torch.Tensor
    cross: torch.Tensor
    seed: int


def design(signal, stratum, *, seed=0, max_bytes=256 * 1024**2):
    """Construct matched permutations without targets or model answers.

    Use one observation per independent scene within each nuisance stratum.
    Each signal category must occur at least twice within that stratum for
    the sham and at most half the time for the cross. Reject impossible
    experiments instead of falling back to self-copies or repeated donors.
    """
    n = _validate([signal, stratum], max_bytes, 1536)
    require(type(seed) is int and 0 <= seed < 2**63, "invalid shuffle seed")
    rng = random.Random(seed)
    bank = defaultdict(lambda: defaultdict(list))
    for i, (k, j) in enumerate(zip(stratum.tolist(), signal.tolist())):
        bank[k][j].append(i)
    sham = [-1] * n
    cross = [-1] * n
    for group in bank.values():
        cells = list(group.values())
        width = max(map(len, cells))
        count = sum(map(len, cells))
        require(
            min(map(len, cells)) >= 2 and 2 * width <= count,
            "infeasible stratum, need replicated categories with none over half",
        )
        rng.shuffle(cells)
        order = []
        for rows in cells:
            rng.shuffle(rows)
            order.extend(rows)
            for i, j in enumerate(rows):
                sham[j] = rows[i - 1]
        shift = rng.randint(width, count - width)
        for i, j in enumerate(order):
            cross[j] = order[(i + shift) % count]
    p = Partners(torch.tensor(sham), torch.tensor(cross), seed)
    _check(signal, stratum, p, n)
    return p


def _check(signal, stratum, p, n):
    require(isinstance(p, Partners), "need matched partners")
    ids = torch.arange(n)
    for k, x in enumerate((p.sham, p.cross)):
        require(
            _vector(x, n)
            and torch.equal(x.sort().values, ids)
            and not (x == ids).any()
            and torch.equal(stratum, stratum[x]),
            "invalid donor order, reuse, self-copy or stratum mismatch",
        )
        require(bool(((signal != signal[x]) == bool(k)).all()), "inconsistent donor category")


def transfer(
    signal,
    stratum,
    partners,
    original,
    self_copy,
    sham,
    cross,
    *,
    select=None,
    max_bytes=128 * 1024**2,
):
    """Score complete readouts after live interventions. Fail on self-copy drift.

    Report donor-signal and donor-output tracking separately, conditioning
    on a distinct alternative. Changed responses with neither identity are
    counted among changes but do not count as transfers. A stratum can be
    speech side, prompt form, visit number or a predeclared combination.
    """
    n = _validate([signal, stratum, original, self_copy, sham, cross], max_bytes, 160)
    require(torch.equal(original, self_copy), "self-copy changed an answer")
    _check(signal, stratum, partners, n)
    keep = _choose(n, select)

    def score(part, out):
        a = original != signal[part]
        b = original != original[part]
        return _tally(
            keep,
            changed=out != original,
            eligible_signal=a,
            followed_signal=a & (out == signal[part]),
            eligible_output=b,
            followed_output=b & (out == original[part]),
            neither=(out != original) & (out != signal[part]) & (out != original[part]),
        )

    return dict(
        n=int(keep.sum()), sham=score(partners.sham, sham), cross=score(partners.cross, cross)
    )
