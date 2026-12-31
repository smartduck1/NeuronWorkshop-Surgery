"""Construct lower and upper bounds for real-valued axes and binary edit switches."""
from __future__ import annotations
def limits(axes, binary):
    if type(axes)is not int or type(binary)is not int or axes<1 or binary<0:
        raise ValueError("Expected positive direction count and nonnegative switches")
    return (0.,)*(axes+binary),(1.,)*(axes+binary)
__all__=["limits"]
