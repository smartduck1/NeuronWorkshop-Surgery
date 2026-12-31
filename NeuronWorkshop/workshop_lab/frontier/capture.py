"""Identify corresponding named encoding matrices on the training and validation splits."""
from __future__ import annotations
def layers(fit,val):
    found=sorted(int(k[1:])for k in fit if k.startswith("e") and k[1:].isdigit() and k in val)
    if not found:raise ValueError("Store aligned layer samples as e0, e1, and so on")
    for i in found:
        key="e"+str(i)
        if (key not in fit or key not in val or fit[key].ndim!=2 or val[key].ndim!=2 or
            fit[key].shape[1]!=val[key].shape[1]or any('y'in s and len(s['y'])!=len(s[key])for s in (fit,val))):
            raise ValueError("Unaligned features "+key)
    return found
__all__=["layers"]


