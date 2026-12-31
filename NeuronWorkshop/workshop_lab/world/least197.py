"""Keep required response directions and remove unconstrained components of an update."""
from __future__ import annotations
from .rescue197 import constrained


def minimum(d,a,b,*,base=None,tolerance=2e-5):
    """Return the minimum-norm linear response candidate and its maximum error."""
    value,report=constrained(d,a,b,base=base,objective="minimum",tolerance=tolerance)
    return value,report["error"]


__all__=["minimum"]
