"""Shared factor algebra. Matrices are B @ A, factors are always returned as (A, B)."""

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open

PORTS = ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code")
SUFFIXES = (
    (".lora_A", ".lora_B"),
    ("_a.weight", "_b.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
)


def metadata(path):
    with safe_open(str(path), framework="pt") as f:
        return dict(f.metadata() or {})


def parse_scales(raw, names, legacy=1.0):
    """Return explicit forward scales or the caller's convention for old artifacts.

    New tool adapters retain raw A/B tensors and store alpha/rank alongside.
    A v2 tree contains factors after scaling, so a restore never multiplies twice.
    """
    names = set(names)

    def unique(items):
        values = dict(items)
        if len(values) != len(items):
            raise ValueError("Repeated module in per-module scale map")
        return values

    values = (
        {k: legacy for k in names} if raw is None else json.loads(raw, object_pairs_hook=unique)
    )
    if (
        not isinstance(values, dict)
        or set(values) != names
        or any(
            type(v) not in (int, float)
            or abs(v) > torch.finfo(torch.float32).max
            or not math.isfinite(v)
            for v in values.values()
        )
    ):
        raise ValueError("Invalid or partial per-module scale map")
    return values


def read_scales(path, names, legacy=1.0):
    return parse_scales(metadata(path).get("wsp_scales"), names, legacy)


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
        return h.hexdigest()


@contextmanager
def new_file(path):
    """Publish only complete files. No overwrite, even for concurrent writers."""
    dest = Path(path).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a fresh output path. Already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".tmp")
    os.close(fd)
    try:
        yield tmp
        from workshop_core.common import publish_file
        publish_file(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def pairs(sd, errors=None):
    """Map actual LoRA modules to key pairs. Qwen's mix_a/b are nonlinear mixers."""
    problems = []
    out = {}
    for key in sorted(sd):
        if key.startswith("mixers.") and key.endswith((".mix_a.weight",".mix_b.weight")):
            continue
        for a, b in SUFFIXES:
            if not key.endswith((a, b)):
                continue
            name = key[: -len(a)]
            ka, kb = name + a, name + b
            if ka not in sd or kb not in sd:
                problems.append("unpaired factor " + key)
                break
            if key == kb:
                break
            A, B = sd[ka], sd[kb]
            if name in out:
                problems.append("duplicate naming schemes for " + name)
            elif (
                A.ndim != 2
                or B.ndim != 2
                or A.size(0) != B.size(1)
                or min(*A.shape, *B.shape) < 1
                or not A.is_floating_point()
                or not B.is_floating_point()
            ):
                problems.append(f"bad factors {name} {tuple(A.shape)} {tuple(B.shape)}")
            else:
                out[name] = (ka, kb)
            break
    if errors is not None:
        errors.extend(problems)
    elif problems:
        raise ValueError(", ".join(problems))
    return out


def factors(sd, keys):
    return tuple(sd[key].double() for key in keys)


def inner(x, y):
    """Exact Frobenius inner product via rank-sized Grams, including unequal ranks."""
    a, b = x
    c, d = y
    return float(((a @ c.T) * (b.T @ d)).sum())


def norm(x):
    return max(0.0, inner(x, x)) ** 0.5


def combine(*terms):
    """Non-lossy concatenation of scaled low-rank products."""
    return (
        torch.cat([f[0] for w, f in terms], 0),
        torch.cat([f[1] * w for w, f in terms], 1),
    )


def thin_svd(A, B):
    """Exact non-padded spectrum of B @ A, without constructing the dense delta."""
    qb, rb = torch.linalg.qr(B.double(), mode="reduced")
    qa, ra = torch.linalg.qr(A.T.double(), mode="reduced")
    u, s, v = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u, s, v @ qa.T


def split_svd(u, s, vh, rank):
    h = s[:rank].sqrt()
    return (h[:, None] * vh[:rank]).contiguous(), (u[:, :rank] * h).contiguous()


def port_matrix(sd,names=PORTS):
    """Join one or more compatible, explicitly named protected subspaces."""
    if (not isinstance(names,(tuple,list))or not names or len(set(names))!=len(names)
        or not all(k in sd for k in names)):
        raise ValueError("Expected the specified set of port matrices")
    qs = [sd[k].double()for k in names]
    if any(
        q.ndim != 2
        or min(q.shape) == 0
        or not torch.isfinite(q).all()
        or q.size(0) != qs[0].size(0)
        for q in qs
    ):
        raise ValueError("incompatible, empty or nonfinite ports")
    return torch.cat(qs, 1)


def orth_error(q):
    return float((q.T @ q - torch.eye(q.size(1), dtype=q.dtype, device=q.device)).abs().max())


def max_cos(rows, q):
    return float((torch.nn.functional.normalize(rows.double(), dim=1) @ q.double()).abs().max())


def project(rows, q):
    for _ in range(2):
        rows = rows - (rows @ q) @ q.T
    return rows
