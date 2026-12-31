"""Separate a transfer error from the rounding specified by a storage path."""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from .object_store import require
from .systems import finite


def _same(x, y):
    return (
        x.contiguous().view(torch.uint8).reshape(len(x), -1)
        == y.contiguous().view(torch.uint8).reshape(len(y), -1)
    ).all(1)


@dataclass(frozen=True)
class Receipt:
    raw_equal: torch.Tensor
    decoded_equal: torch.Tensor
    bits_equal: torch.Tensor
    maximum_rounding: torch.Tensor
    maximum_residual: torch.Tensor
    different_elements: torch.Tensor
    matching_packet: torch.Tensor | None

    def summary(self):
        return dict(
            rows=len(self.bits_equal),
            unrounded=int(self.raw_equal.sum()),
            accounted=int(self.decoded_equal.sum()),
            matching_bits=int(self.bits_equal.sum()),
            other_elements=int(self.different_elements.sum()),
            rounding=float(self.maximum_rounding.max()),
            residual=float(self.maximum_residual.max()),
            packet=None if self.matching_packet is None else int(self.matching_packet.sum()),
        )


@torch.no_grad()
def inspect(
    sent,
    received,
    *,
    storage,
    scale=1.0,
    packet=None,
    previous=None,
    endpoint=None,
    endpoint_formula="native",
    max_bytes=256 * 1024**2,
):
    """Verify a scalar gain, cast, float32 decode and reciprocal gain.

    sent and received are float32 fields [cases,...]. packet, when present,
    is the actual stored tensor. Without a packet only decoded agreement is
    checked. Supply previous when unchanged *elements* are passed through
    byte-for-byte instead of re-encoded. It must be in storage precision.
    If the receiver performs an exact endpoint lerp, supply its prior
    value as endpoint. Verify separately that its weight is exactly one.
    A lerp can change the sign of stored zeros, even at full strength.
    Use 'subtract' only to reproduce end - (end-start)*(1-weight).
    Report that choice separately from the platform's native torch.lerp.
    Signed zeros count in bits_equal. Never infer a gain from the result.
    """
    require(
        endpoint_formula in ("native", "subtract")
        and (endpoint is not None or endpoint_formula == "native"),
        "specify an interpolation start and known endpoint formula",
    )
    require(
        isinstance(sent, torch.Tensor)
        and sent.ndim >= 2
        and isinstance(received, torch.Tensor)
        and sent.dtype == received.dtype == torch.float32
        and storage in (torch.float16, torch.bfloat16, torch.float32)
        and sent.shape == received.shape
        and sent.device == received.device
        and finite(sent)
        and finite(received)
        and type(max_bytes) is int
        and max_bytes >= sent.numel() * 80 + 256 * len(sent),
        "bad transport fields or budget",
    )
    if isinstance(scale, torch.Tensor):
        require(
            scale.numel() == 1 and scale.is_floating_point() and finite(scale),
            "gain must be scalar",
        )
        scale = float(scale)
    require(
        type(scale) in (float, int) and math.isfinite(scale) and scale > 0.0, "invalid storage gain"
    )
    factor = sent.new_tensor(float(scale))
    require(finite(factor) and bool(factor > 0.0), "unrepresentable gain")
    for z in (packet, previous):
        require(
            z is None
            or isinstance(z, torch.Tensor)
            and z.shape == sent.shape
            and z.dtype == storage
            and z.device == sent.device
            and finite(z),
            "invalid recorded packet",
        )
    with torch.autocast(sent.device.type, enabled=False):
        out = (sent * factor).to(storage)
        if previous is not None:
            original = previous.float() / factor
            require(finite(original), "unrepresentable original")
            out = torch.where(sent == original, previous, out)
        decoded = out.float() / factor
        require(finite(out) and finite(decoded), "nonfinite transport")
        if endpoint is not None:
            require(
                isinstance(endpoint, torch.Tensor)
                and endpoint.dtype == torch.float32
                and endpoint.shape == sent.shape
                and endpoint.device == sent.device
                and finite(endpoint),
                "invalid interpolation start",
            )
            if endpoint_formula == "native":
                decoded = torch.lerp(endpoint, decoded, torch.ones_like(decoded))
            else:
                decoded = decoded - (decoded - endpoint) * 0.0
            require(finite(decoded), "receiver interpolation overflow")

    def maxdiff(x, y):
        return (x.double() - y.double()).abs().flatten(1).amax(1)

    count = (received != decoded).flatten(1).sum(1)
    return Receipt(
        (sent == received).flatten(1).all(1),
        count == 0,
        _same(received, decoded),
        maxdiff(sent, decoded),
        maxdiff(received, decoded),
        count,
        None if packet is None else _same(packet, out),
    )
