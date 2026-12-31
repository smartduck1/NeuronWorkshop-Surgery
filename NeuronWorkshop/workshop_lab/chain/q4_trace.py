"""Validation helper for legacy matched-token experiments. Use wsp_tools.wsp_chaintrace for complete traces."""
from __future__ import annotations

def check(valid, text):
    if not valid:
        raise ValueError(text)

__all__ = []
