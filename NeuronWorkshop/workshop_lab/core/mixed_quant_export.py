"""Quantize individual contiguous row blocks and select user-defined layer indices."""
from __future__ import annotations
import numpy as np
BLOCK=32

def q8_codes(W,block_size=32):
    W=np.asarray(W)
    if W.dtype.kind not in 'fiu':raise ValueError("Expected numeric coefficients")
    W=W.astype(np.float64)
    if not np.isfinite(W).all() or W.ndim!=2 or not W.size or type(block_size)is not int or block_size<1:raise ValueError("Invalid matrix or block size")
    BLOCK=block_size
    """Symmetric 8-bit block-32 quantization for MatMulNBits (bits=8, signed -128..127 stored +128)."""
    N, K = W.shape
    pad = -K % BLOCK
    Wp = np.pad(W, ((0, 0), (0, pad))).reshape(N, -1, BLOCK)
    s = np.maximum(np.abs(Wp).max(-1, keepdims=True), 1e-12) / 127.0
    if np.any(s>np.finfo(np.float32).max):raise ValueError("Invalid storage scales")
    q = np.clip(np.round(Wp / s), -128, 127)
    return ((q + 128).reshape(N, -1)[:, :K].astype(np.uint8), s[..., 0].astype(np.float32))

def parse_layers(spec):
    if not spec:
        return set()
    items=[int(x.strip())for x in spec.split(',')if x.strip()]
    if not items or min(items)<0 or len(set(items))!=len(items):raise ValueError("Choose distinct layer indices")
    return set(items)

__all__ = ['q8_codes', 'parse_layers']
