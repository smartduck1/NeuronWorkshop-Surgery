"""Reversible token, residual and weight interventions. Every score used as a win is free-running."""
from __future__ import annotations
from workshop_lab.chain.q4_trace import check

def gap(row, k):
    a, b = row['scores'][k]['watched']
    import math
    check(math.isfinite(a-b),"invalid margin")
    return a - b

def same(a, b):
    check(a['prompt_ids'] == b['prompt_ids'] and a['ids'] == b['ids'] and (a['stop'] == b['stop']) and (a['ok'] == b['ok']), 'unstable control ' + a['id'])

def checked(a, r, k, wa):
    check(r['prompt_ids'] == a['prompt_ids'] and r['ids'][:k] == a['ids'][:k] and (len(r['ids']) > k) and (r['watch'] == wa), 'changed comparison prefix')

def toggle(mask, j):
    check(type(mask)is str and not set(mask)-{"0","1"} and type(j)is int and 0<=j<len(mask),"bad switch")
    return mask[:j] + str(1 - int(mask[j])) + mask[j + 1:]

def brief(row):
    return {k: row[k] for k in ('answer', 'stop', 'ids', 'ok', 'free', 'reason')}

__all__ = ['gap', 'same', 'checked', 'toggle', 'brief']
