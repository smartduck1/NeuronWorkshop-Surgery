"""Compute reversible XOR bytes for equal-size blocks. Use workshop_core.delivery for verified files."""
from __future__ import annotations
import numpy as np

def xor(a, b):
    if memoryview(a).nbytes!=memoryview(b).nbytes:raise ValueError("Expect equal block sizes")
    return np.bitwise_xor(np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)).tobytes()

__all__ = ['xor']
