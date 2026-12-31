"""Freeze enrollment by distinct input, then measure both actual checkpoint endpoints before repair."""
from __future__ import annotations
from workshop_lab.chain.q4_trace import check

def unique(items):
    result = {}
    seen = {}
    for item in items:
        key = item['id']
        text = item['prompt']
        if text in seen:
            check(all(item.get(k)==seen[text].get(k)for k in ("expected","kind","examples","group")), 'incompatible duplicate')
            check(key not in result or result[key]["prompt"]==text,"id collision")
            continue
        check(key not in result, 'id collision')
        result[key] = item
        seen[text] = item
    return result

__all__ = ['unique']
