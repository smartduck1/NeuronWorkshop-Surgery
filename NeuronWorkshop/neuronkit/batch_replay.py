"""Verify a frozen suffix against native runs, keeping complete batch boundaries.

A context ID should cover all upstream weights, the inputs and their order,
runtime, precision, mask and cache settings. Include the batch width separately.
Only preselection may rely on partial checks. Confirm finalists with verify_all.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
import hashlib
import torch
from .graft import _require
from .systems import finite


def _check(x, n=None):
    _require(isinstance(x, Mapping) and len(x) > 0, "need named tensors")
    for k, t in x.items():
        _require(
            type(k) is str
            and k
            and isinstance(t, torch.Tensor)
            and not t.is_complex()
            and not t.is_quantized
            and t.ndim > 0
            and t.numel() > 0
            and t.layout == torch.strided
            and not t.is_meta
            and (not t.is_floating_point() or finite(t)),
            "invalid batch observation",
        )
        n = len(t) if n is None else n
        _require(len(t) == n, "unaligned batch")
    return n


def _inspect(reference, test):
    n = _check(reference)
    _check(test, n)
    _require(list(reference) == list(test), "observation sequence changed")
    found = {}
    for k, x in reference.items():
        y = test[k]
        _require(
            y.shape == x.shape and y.dtype == x.dtype and y.device == x.device,
            "observation signature changed",
        )

        # Copy only for non-dense layouts. Force the final element stride to
        # one even for a singleton last dimension with an arbitrary stride.
        def raw(t):
            v = t.detach().resolve_neg().reshape(-1)
            if v.stride(-1) != 1:
                v = v.clone(memory_format=torch.contiguous_format)
            return v.view(torch.uint8).reshape(n, -1)

        delta = (raw(x) != raw(y)).any(1)
        if delta.any():
            ids = delta.nonzero().flatten()
            row = {"rows": ids.cpu().tolist()}
            if x.is_floating_point():
                mag = (x.index_select(0, ids).double() - y.index_select(0, ids).double()).abs()
                row["maximum"] = float(mag.max())
            found[k] = row
    return found


def fingerprint(metadata: bytes, inputs: Mapping):
    """Stable, length-delimited bytes for a small CPU context or its hashes."""
    _require(
        type(metadata) is bytes and metadata and isinstance(inputs, Mapping) and inputs,
        "supply metadata and tensors",
    )
    h = hashlib.sha256()

    def add(v):
        h.update(len(v).to_bytes(8, "little"))
        h.update(v)

    add(b"batch-context-1")
    add(metadata)
    for name, t in inputs.items():
        _check({name: t})
        add(name.encode())
        add(
            str((t.dtype, tuple(t.shape), tuple(t.stride()), t.storage_offset(), t.device)).encode()
        )
        v = t.detach().cpu().resolve_neg().reshape(-1)
        if v.stride(-1) != 1:
            v = v.clone(memory_format=torch.contiguous_format)
        add(memoryview(v.view(torch.uint8).numpy()))
    return h.hexdigest()


@dataclass(frozen=True)
class BatchPlan:
    context: str
    n: int
    width: int
    unsafe: tuple[int, ...]
    signatures: tuple

    def slices(self):
        for start in range(0, self.n, self.width):
            yield slice(start, min(self.n, start + self.width))

    @torch.no_grad()
    def run(self, context, fast, direct, *, verify_all=True, audit=()):
        """Callbacks receive native contiguous row slices, never individual failures.

        Always return direct results on a failed check. With verify_all=False
        a mismatch on any spot check restarts all unsampled batches directly.
        A repeat run with new inputs, order or parameters needs a new plan whenever
        the upstream states might change. Result records distinguish predictions.
        """
        _require(context == self.context and type(verify_all) is bool, "context changed")
        slices = list(self.slices())
        audit = tuple(audit)
        _require(all(type(i) is int and 0 <= i < len(slices) for i in audit), "invalid batch index")
        original = set(self.unsafe)
        forced = set(range(len(slices))) if verify_all else original.union(audit)
        failed = {}
        got = {}

        def fetch(f, ix):
            sl = slices[ix]
            z = f(sl)
            _check(z, sl.stop - sl.start)
            _require(_sign(z) == self.signatures, "different result signature")
            return {k: t.detach().clone() for k, t in z.items()}

        # Check selected batches before accepting any prediction.
        for ix in sorted(forced):
            got[ix] = fetch(direct, ix)
            if ix not in original:
                diff = _inspect(got[ix], fetch(fast, ix))
                if diff:
                    failed[ix] = diff
        if failed:
            forced.update(range(len(slices)))
        for ix in range(len(slices)):
            if ix not in got:
                got[ix] = fetch(direct if ix in forced else fast, ix)
        result = {k: torch.cat([got[i][k] for i in range(len(slices))]) for k in got[0]}
        return result, dict(
            context=self.context,
            forced=sorted(forced),
            disagreement=failed,
            verified=len(forced) == len(slices),
            provisional_rows=sum(t.stop - t.start for i, t in enumerate(slices) if i not in forced),
        )


def _sign(x):
    return tuple((k, t.shape[1:], t.device, t.dtype) for k, t in x.items())


@torch.no_grad()
def calibrate(context, reference, trial, width):
    """Supply full, already concatenated observations in identical native order."""
    _require(
        type(context) is str and context.strip() and type(width) is int and width > 0,
        "invalid replay context or width",
    )
    mismatch = _inspect(reference, trial)
    unsafe = tuple(sorted({r // width for v in mismatch.values() for r in v["rows"]}))
    return BatchPlan(context, _check(reference), width, unsafe, _sign(reference)), mismatch
