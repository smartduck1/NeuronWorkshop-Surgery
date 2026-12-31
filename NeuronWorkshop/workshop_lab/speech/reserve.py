"""Estimate a word error interval with a paired source-level bootstrap."""
from __future__ import annotations
import numpy as np


def error_interval(rows, seed=185, repeats=2000):
    """Return 2.5% and 97.5% error percentiles from (group, errors, reference words).

    Use one group for all variants of a source recording. Group labels are
    opaque IDs. Errors can exceed reference length in the presence of insertions.
    """
    rows = list(rows)
    if type(repeats) is not int or repeats < 2 or not rows:
        raise ValueError("Choose at least one record and two bootstrap draws")
    totals = {}
    for group, errors, words in rows:
        if not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                   for v in (errors, words)) or errors < 0 or words <= 0:
            raise ValueError("Invalid error or word count")
        pair = totals.setdefault(group, [0,0])
        pair[0] += int(errors)
        pair[1] += int(words)
    values = np.asarray(list(totals.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    result = np.empty(repeats)
    batch = max(1, min(256, 1_000_000 // len(values)))
    for start in range(0, repeats, batch):
        view = result[start:start+batch]
        sample = rng.integers(0,len(values),size=(len(view),len(values)))
        sums = values[sample].sum(axis=1)
        view[:] = 100*sums[:,0] / sums[:,1]
    return np.quantile(result, [0.025,0.975]).tolist()


__all__ = ["error_interval"]
