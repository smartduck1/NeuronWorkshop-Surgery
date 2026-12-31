"""Interchange tests on the outgoing contribution of a native linear projection."""

from contextlib import contextmanager
import torch
from .graft import _require
from .envelope import _matrix


@torch.no_grad()
def fit_interchange(worlds, targets, *, ridge=0.01, centering=1.0):
    """Train on all worlds for each identical prefix. Supports one or more continuous state coordinates.
    worlds is [interventions, prompts, width]. targets is [interventions, coordinates].
    centering increases the penalty for replying from the prompt alone.
    """
    import math

    _require(
        worlds.ndim == 3
        and min(worlds.shape) > 0
        and len(worlds) >= 2
        and worlds.is_floating_point()
        and torch.isfinite(worlds).all()
        and _matrix(targets)
        and len(targets) == len(worlds)
        and targets.device == worlds.device,
        "invalid crossed experiments",
    )
    _require(
        math.isfinite(ridge) and ridge > 0 and math.isfinite(centering) and centering >= 0,
        "invalid settings",
    )
    _require(
        (targets.mean(0).abs() < 1e-5).all() and (targets.square().sum(0) > 0).all(),
        "balance state interventions",
    )
    x = worlds.double()
    avg = x.mean(0, keepdim=True)
    z = (x - avg + avg * centering).flatten(0, 1)
    y = targets.double()[:, None].expand(-1, x.size(1), -1).flatten(0, 1)
    g = z @ z.T if len(z) < z.size(1) else z.T @ z
    g.diagonal().add_(ridge)
    C = torch.linalg.cholesky(g)
    solution = (
        z.T @ torch.cholesky_solve(y, C) if len(z) < z.size(1) else torch.cholesky_solve(z.T @ y, C)
    )
    _require(torch.isfinite(solution).all(), "nonfinite fit")
    return solution.float()


@contextmanager
def exchange(
    projection,
    start,
    token,
    *,
    replacement=None,
    remove=False,
    visit=0,
    expected=1,
    exact=False,
):
    """Record or replace just the added columns' outgoing signal, at ONE token per example.
    Replacements must be native output vectors. Requests affect only the specified layer visit.
    For a whole bias-free projection, exact=True captures the stored kernel output,
    including the original rounding. Partial modes estimate the contribution
    in float32, and can leave a small residual after subtraction.
    """
    _require(
        isinstance(projection, torch.nn.Linear)
        and not projection.training
        and type(start) is int
        and 0 <= start < projection.in_features,
        "invalid projection or column",
    )
    _require(
        type(visit) is int
        and type(expected) is int
        and type(remove) is bool
        and type(exact) is bool
        and (not exact or (start == 0 and projection.bias is None))
        and 0 <= visit < expected
        and not (remove and replacement is not None),
        "invalid operation",
    )
    _require(
        token.ndim == 1 and token.dtype == torch.long and token.numel() > 0 and (token >= 0).all(),
        "invalid token positions",
    )
    if replacement is not None:
        _require(
            _matrix(replacement) and replacement.shape == (len(token), projection.out_features),
            "bad donor matrix",
        )
    count = 0
    outcome = {}

    def hook(layer, args, out):
        nonlocal count
        n = count
        count += 1
        if n != visit:
            return
        _require(
            not torch.is_grad_enabled()
            and out.ndim == 3
            and len(out) == len(token)
            and token.max() < out.size(1),
            "inference only, check positions",
        )
        rows = torch.arange(len(out), device=out.device)
        at = token.to(out.device)
        v = (
            out[rows, at]
            if exact
            else torch.nn.functional.linear(
                args[0][rows, at, start:].float(), layer.weight[:, start:].float()
            )
        )
        _require(torch.isfinite(v).all(), "nonfinite write")
        outcome["write"] = v.detach().cpu()
        if not remove and replacement is None:
            return
        a = out.clone()
        if exact:
            b = torch.zeros_like(v) if remove else replacement.to(v)
        else:
            b = out[rows, at].float() - v
            if not remove:
                b = b + replacement.to(b)
        a[rows, at] = b.to(a.dtype)
        _require(torch.isfinite(a[rows, at]).all(), "overflow in patch")
        return a

    tap = projection.register_forward_hook(hook)
    try:
        yield outcome
        _require(count == expected, "unexpected projection visits")
    finally:
        tap.remove()


def donors(rows, mode):
    """Choose a different question as the donor. Match turns and nouns, vary one coordinate only."""
    if mode not in ("same", "relevant", "irrelevant"):
        raise ValueError("unknown donor intervention")

    def key(q):
        return (
            q["form"],
            q["noun"],
            q["cw"],
            q["final_x"],
            q["final_y"],
            q["axis"],
            q.get("cw2"),
            q.get("group"),
        )

    index = {key(q): i for i, q in enumerate(rows)}
    if not index or len(index) != len(rows):
        raise ValueError("missing or duplicate cases")
    ids = []
    for row in rows:
        j = list(key(row))
        if j[5] not in [0, 1]:
            raise ValueError("unknown question")
        if mode != "same":
            j[3 + (j[5] ^ (mode == "irrelevant"))] ^= 1
        j[5] ^= 1
        if tuple(j) not in index:
            raise ValueError("incomplete counterfactual grid")
        ids.append(index[tuple(j)])
    return torch.tensor(ids)
