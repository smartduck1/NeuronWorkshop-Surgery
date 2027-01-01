"""Decompose paired changes across a complete checkpoint factorial, including hidden losses and repairs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from wsp_history import History, canonical, error_cost, sha, write


def explain(h, suite, manifest):
    factors = manifest["factors"]
    n = len(factors)
    if (
        not 1 <= n <= 10
        or len(set(factors)) != n
        or not all(isinstance(f, str) and f.strip() for f in factors)
    ):
        raise ValueError("Need one to ten uniquely named edits")
    count = 1 << n
    labels = manifest["members"]
    if set(labels) != {str(i) for i in range(count)} or len(set(labels.values())) != count:
        raise ValueError("Incomplete or duplicate coalition")
    cases = h.cases(suite)
    if len({q.get("metric", "accuracy") for q in cases.values()}) != 1:
        raise ValueError("Do not mix accuracy and word counts")
    ids = sorted(cases)
    costs = np.empty((count, len(ids)), np.int64)
    bindings = {}
    for mask in range(count):
        key = labels[str(mask)]
        node = h.node(key)
        h.ancestors(key)
        expected = {labels[str(mask ^ (1 << j))] for j in range(n) if mask & (1 << j)}
        if mask and expected != set(node["parents"]):
            raise ValueError("Factorial parent mismatch " + key)
        if "active" in node["params"] and node["params"]["active"] != [
            factors[j] for j in range(n) if mask & (1 << j)
        ]:
            raise ValueError("Factor metadata differs " + key)
        a = h.answers(suite, key, deep=True)
        costs[mask] = [error_cost(cases[k], a[k]) for k in ids]
        bindings[key] = sha(canonical(h._read("runs/" + suite, key)))
    # Möbius inversion over the Boolean subset lattice. For each case the interaction credits
    # sum exactly to its final error reduction. Shapley splits each interaction equally.
    saved = costs[0] - costs
    dividends = saved.copy()
    for j in range(n):
        bit = 1 << j
        for m in range(count):
            if m & bit:
                dividends[m] -= dividends[m ^ bit]
    if not np.array_equal(dividends.sum(0), saved[-1]):
        raise ArithmeticError("Accounting error")
    credit = np.zeros((n, len(ids)))
    effects = []
    for mask in range(1, count):
        support = [j for j in range(n) if mask & (1 << j)]
        for j in support:
            credit[j] += dividends[mask] / len(support)
        effects.append(
            dict(
                components=[factors[j] for j in support],
                member=labels[str(mask)],
                fixes=int((saved[mask] > 0).sum()),
                losses=int((saved[mask] < 0).sum()),
                net=int(saved[mask].sum()),
                interaction=int(dividends[mask].sum()),
                positive=int((dividends[mask] > 0).sum()),
                negative=int((dividends[mask] < 0).sum()),
            )
        )
    if not np.allclose(credit.sum(0), saved[-1], rtol=0, atol=1e-8):
        raise ArithmeticError("Shapley sum")
    changed = {}
    summary = Counter()
    for i in np.flatnonzero(np.any(saved != 0, axis=0)):
        k = ids[i]
        first = []
        last = []
        for mask in range(1, count):
            v = saved[mask, i]
            if not v:
                continue
            # A minimal set has no strictly smaller subset that causes the same kind of change.
            sub = (mask - 1) & mask
            while sub and saved[sub, i] * v <= 0:
                sub = (sub - 1) & mask
            if not sub:
                (first if v < 0 else last).append(labels[str(mask)])
        final = int(saved[-1, i])
        tags = []
        if final >= 0 and first:
            tags.append("recovered_loss")
        if final <= 0 and last:
            tags.append("forgone_fix")
        if final < 0 and not any(saved[1 << j, i] < 0 for j in range(n)):
            tags.append("joint_loss")
        if final > 0 and not any(saved[1 << j, i] > 0 for j in range(n)):
            tags.append("joint_fix")
        summary.update(tags)
        changed[k] = dict(
            tags=tags,
            final=final,
            minimal_harms=first,
            minimal_fixes=last,
            credit=np.round(credit[:, i], 8).tolist(),
            errors=costs[:, i].tolist(),
        )
    return dict(
        suite=suite,
        factors=factors,
        order=[labels[str(i)] for i in range(count)],
        bindings=bindings,
        count=len(ids),
        combinations=effects,
        shapley=dict(zip(factors, credit.sum(1).round(8).tolist())),
        counts=dict(summary),
        cases=changed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vault", type=Path)
    p.add_argument("suite")
    p.add_argument("manifest", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    data = explain(History(a.vault), a.suite, json.loads(a.manifest.read_bytes()))
    write(a.dest, data)
    print("Attributed", len(data["cases"]), "affected cases", data["counts"], data["shapley"])
