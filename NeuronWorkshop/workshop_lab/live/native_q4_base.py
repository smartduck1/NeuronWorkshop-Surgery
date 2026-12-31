"""Shared validation helper for recorded native runs. Use wsp_tools.wsp_native_ab to evaluate new checkpoints."""
from __future__ import annotations
def check(valid, text):
    if not valid:
        raise ValueError(text)

__all__ = []
