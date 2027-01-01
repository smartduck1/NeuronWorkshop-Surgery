"""Compile the phase edit into a four-bit or eight-bit storage artifact."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from wsp_factors import digest, metadata, new_file


def quantize(t, bits):
    if bits not in (4, 8) or not t.isfinite().all() or t.numel() % 64:
        raise ValueError("Invalid quantizer input")
    x = t.float().reshape(-1, 64)
    peak = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(1) / peak).clamp_min(1e-12)
    codes = ((x / scale[:, None]).round().clamp(-peak, peak) + peak).to(torch.uint8)
    if bits == 4:
        codes = codes[:, ::2] | (codes[:, 1::2] << 4)
    return codes.contiguous(), scale


def restore(codes, scale):
    if (
        codes.ndim != 2
        or codes.size(1) not in (32, 64)
        or codes.dtype != torch.uint8
        or scale.shape != (len(codes),)
    ):
        raise ValueError("Invalid code layout")
    four = codes.size(1) == 32
    if four:
        codes = torch.stack((codes & 15, codes >> 4), 2).flatten(1)
    return (codes.float() - (7 if four else 127)) * scale[:, None]


def unpack(d):
    full = restore(d["codes"], d["scale"]).reshape(8, 768)
    return dict(
        D=full[[0, 0, 0, 1]],
        E=torch.cat([full[2:5], torch.zeros_like(full[2:3])]),
        phase=full[5],
        center=full[6],
        gate=full[7],
        **{k: d[k] for k in ("cutoff", "row_ids", "gate_layer", "language_layer")},
    )


def pack(path, out, bits):
    meta = metadata(path)
    state = load_file(path)
    if (
        meta.get("mode") != "phase"
        or "always" in state
        or not (state["D"][:3] == state["D"][0]).all()
        or state["E"][3].any()
    ):
        raise ValueError("Expected an unmodified phase edit")
    target = torch.vstack(
        (state["D"][[0, 3]], state["E"][:3], state["phase"], state["center"], state["gate"])
    )
    codes, scale = quantize(target, bits)
    data = dict(
        codes=codes,
        scale=scale,
        **{k: state[k] for k in ("cutoff", "row_ids", "gate_layer", "language_layer")},
    )
    meta.update(format="wsp-packed-v1", bits=str(bits), parent_sha=digest(path))
    with new_file(out) as tmp:
        save_file(data, tmp, metadata=meta)
        unpack(load_file(tmp))
    return Path(out).stat().st_size


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bits", type=int, default=4, choices=(4, 8))
    a = p.parse_args()
    print(pack(a.phase, a.out, a.bits))
