"""Isolate an activation's ordinary path from its direct connections.

For isolated eager PyTorch inference. Intervene on a chosen token of a
module's first positional input. Existing *local pre-hooks* must only
read the input. The first hook installed here runs before those readers,
the last one after. A direct link can therefore see a donor signal while
the original module sees its unchanged input, or vice versa. This does
not isolate forward hooks, global hooks, or any code outside this site.

Pass the same tensor to readers and native to test both paths together.
Use neither for observation. No parameters or optimizer state are edited.
Run the full host and check a self-copy before interpreting the change.
"""

from __future__ import annotations
from contextlib import contextmanager
import torch
from torch import nn
from .systems import finite
from .object_store import require
from .graph_watch import unchanged


def _ids(x):
    return (
        isinstance(x, torch.Tensor)
        and x.ndim == 1
        and x.layout == torch.strided
        and x.device.type == "cpu"
        and x.dtype == torch.long
        and 0 < len(x)
        and int(x.min()) >= 0
    )


def _real(a):
    return (
        isinstance(a, torch.Tensor)
        and a.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and not a.requires_grad
        and finite(a)
    )


def _same(x, y):
    return torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


@contextmanager
def split_input(
    module,
    columns,
    positions,
    *,
    expected=None,
    readers=None,
    native=None,
    visit=0,
    visits=1,
    max_bytes=256 * 1024**2,
):
    """Yield a receipt with the original [batch, channels] CPU signal.

    columns and positions are CPU int64 vectors. For a 2D input, all
    positions must be zero. Only the named visit is patched. expected
    binds the run to the captured activation bytes. Require it whenever
    supplying either replacement. Send already-rounded, finite matrices
    with the captured dtype. max_bytes bounds hook workspace estimates,
    excluding the model itself and downstream computations.
    """
    require(
        isinstance(module, nn.Module)
        and not module.training
        and _ids(columns)
        and _ids(positions)
        and type(visit) is int
        and type(visits) is int
        and 0 <= visit < visits
        and type(max_bytes) is int
        and max_bytes
        >= 65536 + 128 * (len(columns) + len(positions)) + 128 * len(columns) * len(positions),
        "expected eval mode, valid indices, visit and allocation limit",
    )
    require(len(columns.unique()) == len(columns), "duplicate channels")
    ids = columns.clone()
    at = positions.clone()
    shape = (len(at), len(ids))

    def own(x):
        if x is None:
            return None
        require(_real(x) and tuple(x.shape) == shape, "invalid relay values")
        return x.detach().cpu().clone()

    require(
        expected is not None or (readers is None and native is None),
        "bind donor signals to a recorded baseline",
    )
    ref, first, last = (own(x) for x in (expected, readers, native))
    seen = 0
    current = None
    record = dict(visited=0, readers=first is not None, native=last is not None, verified=False)

    def replace(x, index, y):
        z = x.clone()
        z[index] = y.to(x.device)
        return z

    def start(m, args):
        nonlocal seen, current
        require(
            current is None and not m.training and seen < visits and not torch.is_grad_enabled(),
            "re-entry, extra visit or inference mode required",
        )
        seen += 1
        if seen != visit + 1:
            current = False
            return
        require(args and _real(args[0]), "invalid first argument")
        x = args[0]
        require(
            x.ndim in (2, 3)
            and len(x) == len(at)
            and int(ids.max()) < x.size(-1)
            and int(at.max()) < (x.size(1) if x.ndim == 3 else 1),
            "invalid rows, positions or columns",
        )
        # Snapshot what the readers see so even in-place changes in inference
        # mode, where tensors may lack a version counter, cannot slip through.
        require(
            65536 + 128 * (sum(shape) + shape[0] * shape[1]) + 4 * x.numel() * x.element_size()
            <= max_bytes,
            "input exceeds relay workspace",
        )
        require(
            all(r is None or r.dtype == x.dtype for r in (ref, first, last)),
            "different activation dtype",
        )
        row = torch.arange(len(at), device=x.device)[:, None]
        idx = (
            (row, at[:, None].to(x.device), ids.to(x.device))
            if x.ndim == 3
            else (row, ids.to(x.device))
        )
        raw = x[idx].detach().cpu().clone()
        require(ref is None or _same(ref, raw), "activation drift before intervention")
        record["signal"] = raw
        write = replace(x, idx, first) if first is not None else x.clone()
        current = (idx, write, write.clone(), raw.clone())
        return (write, *args[1:])

    def finish(m, args):
        nonlocal current
        require(current is not None, "missing relay entry")
        live = current
        current = None
        if live is False:
            return
        index, write, snapshot, raw = live
        require(
            args and args[0] is write and _same(write, snapshot),
            "reader changed the incoming activation",
        )
        record["visited"] += 1
        # Allocate a different tensor for the module, since a reader may
        # retain its input by reference until a later layer is reached.
        if last is not None or first is not None:
            return (replace(write, index, raw if last is None else last), *args[1:])

    with unchanged(module):
        with (
            module.register_forward_pre_hook(start, prepend=True),
            module.register_forward_pre_hook(finish),
        ):
            yield record
        require(
            current is None and seen == visits and record["visited"] == 1,
            "unexpected relay visit count",
        )
    record["verified"] = True
