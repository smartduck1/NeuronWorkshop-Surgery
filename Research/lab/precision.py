"""Mixed-bit payload, exact unpack verification, and a frozen full-precision teacher."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from bench import Net, clone, execute, tests
from torch.nn import functional as F

HEADER = struct.Struct("<4sB")
MIX = 125
MATRICES = 98304
PARAMETERS = MATRICES + 2432


def rounded(x):
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite weight")
    return x.clamp(min=2**-20, max=65504).half().float()


@torch.no_grad()
def quantize(weights, bits):
    if (
        weights.ndim != 2
        or weights.shape[1] != 256
        or not torch.isfinite(weights).all()
    ):
        raise ValueError("Expected finite rows of width 256")
    v = weights.reshape(-1, 4, 64)
    mag = v.abs()
    if bits == 4:
        s = rounded(mag.amax(-1, keepdim=True) / 7)
        q = (v / s).round().clamp(-7, 7)
        return (s * q).reshape_as(weights), s, q + 7, None
    if bits != MIX:
        raise ValueError("Choose 4 or 125 (1.25-bit mixed)")
    sign = 1 - 2 * (v < 0).float()
    s1 = rounded(mag.mean(-1, keepdim=True))
    s2 = s1 * 0.625
    for _ in range(2):
        level = 1 + 2 * (mag > 2 * s2).float()
        s2 = rounded(
            (level * mag).sum(-1, keepdim=True) / level.square().sum(-1, keepdim=True)
        )
    level = 1 + 2 * (mag > 2 * s2).float()
    improvement = ((mag - s1).square() - (mag - s2 * level).square()).sum(-1)
    which = improvement.argmax(-1)
    mask = (torch.arange(4)[None, :] == which[:, None]).unsqueeze(-1)
    scales = torch.where(mask, s2, s1)
    code = sign * torch.where(mask, level, 1.0)
    return (code * scales).reshape_as(weights), scales, code, which


def bits_of(a, width):
    x = a.detach().numpy().astype(np.uint8).ravel()
    flags = (x[:, None] >> np.arange(width, dtype=np.uint8)) & 1
    return np.packbits(flags.ravel(), bitorder="little").tobytes()


def encode(w, bits):
    _, s, code, which = quantize(w, bits)
    data = s.numpy().astype("<f2").tobytes()
    if bits == 4:
        return data + bits_of(code, 4)
    selected = code[torch.arange(len(w)), which]
    return (
        data + bits_of(which, 2) + bits_of(code < 0, 1) + bits_of(selected.abs() > 1, 1)
    )


@torch.no_grad()
def pack(m, bits):
    plain = b"".join(
        x.detach().numpy().astype("<f4").tobytes()
        for x in (m.embed.weight, m.a.bias, m.b.bias)
    )
    body = (
        HEADER.pack(b"BP01", bits)
        + plain
        + encode(m.a.weight, bits)
        + encode(m.b.weight, bits)
    )
    return body + hashlib.sha256(body).digest()


@torch.no_grad()
def unpack(raw):
    body = raw[:-32]
    if len(raw) < 37 or hashlib.sha256(body).digest() != raw[-32:]:
        raise ValueError("Damaged model")
    magic, bits = HEADER.unpack_from(body)
    if magic != b"BP01" or bits not in (4, MIX):
        raise ValueError("Unsupported model format")
    offset = HEADER.size

    def take(count, dtype):
        nonlocal offset
        a = np.frombuffer(body, dtype=dtype, count=count, offset=offset).copy()
        offset += a.nbytes
        return torch.from_numpy(a).float()

    def readbits(count, width):
        nonlocal offset
        size = count * width // 8
        group = np.frombuffer(body, dtype=np.uint8, count=size, offset=offset)
        offset += size
        f = np.unpackbits(group, bitorder="little").reshape(-1, width).astype(np.int64)
        return torch.from_numpy(f @ (1 << np.arange(width)))

    m = Net()
    for dest in (m.embed.weight, m.a.bias, m.b.bias):
        dest.copy_(take(dest.numel(), "<f4").reshape_as(dest))
    for dest in (m.a.weight, m.b.weight):
        n = len(dest)
        s = take(n * 4, "<f2").view(n, 4, 1)
        if bits == 4:
            q = readbits(n * 256, 4).view(n, 4, 64).float() - 7
        else:
            which = readbits(n, 2)
            q = 1 - 2 * readbits(n * 256, 1).view(n, 4, 64).float()
            q[torch.arange(n), which] *= 1 + 2 * readbits(n * 64, 1).view(n, 64).float()
        dest.copy_((q * s).view_as(dest))
    if offset != len(body) or any(not torch.isfinite(p).all() for p in m.parameters()):
        raise ValueError("Invalid packed state")
    return m.eval()


def straight(w, bits):
    # Forward uses decoded levels. Backward keeps an identity estimator.
    return quantize(w, bits)[0] + (w - w.detach())


def evaluate(m, bits, data):
    blob = pack(m, bits)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "student.bpq"
        path.write_bytes(blob)
        restored = unpack(path.read_bytes())
    for (name, p), (other, v) in zip(
        m.named_parameters(), restored.named_parameters(), strict=True
    ):
        expected = quantize(p, bits)[0] if name in ("a.weight", "b.weight") else p
        if name != other or not torch.equal(v, expected):
            raise ValueError("Bitpack roundtrip failed")
    return {
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bpw": len(blob) * 8 / PARAMETERS,
        "test": tests(restored, data),
    }


def qat(teacher, data, seed, start, end, kd):
    # Equal examples, steps and order for every variant. No test or guard examples.
    student = clone(teacher)
    opt = torch.optim.Adam(student.parameters(), lr=0.0006)
    gen = torch.Generator().manual_seed(seed + 501)
    for step in range(240):
        bits = start if step < 120 else end
        a = data["old"][torch.randint(len(data["old"]), (192,), generator=gen)]
        x, y = a[:, 1:-1], a[:, -1]
        inp = student.embed(x).flatten(1)
        h = F.relu(F.linear(inp, straight(student.a.weight, bits), student.a.bias))
        z = F.linear(h, straight(student.b.weight, bits), student.b.bias)
        loss = F.cross_entropy(z, y)
        if kd:
            with torch.no_grad():
                target = F.softmax(teacher(x) / 2, dim=-1)
            kl = F.kl_div(F.log_softmax(z / 2, dim=-1), target, reduction="batchmean")
            loss = 0.25 * loss + 0.75 * 4 * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return student


def run(base, data, seed):
    results = {
        "raw_mixed": evaluate(base, MIX, data),
        "raw_four": evaluate(base, 4, data),
    }
    for key, start, end, kd in [
        ("mixed_labels", MIX, MIX, False),
        ("mixed_teacher", MIX, MIX, True),
        ("four_labels", 4, 4, False),
        ("four_teacher", 4, 4, True),
        ("rise_labels", MIX, 4, False),
        ("rise_teacher", MIX, 4, True),
    ]:
        student = qat(base, data, seed, start, end, kd)
        results[key] = evaluate(student, end, data)
    return results


if __name__ == "__main__":
    execute("precision", run)
