"""Compare alternate checkpoints. Count which regressions they avoid and which fixes would be lost."""
from __future__ import annotations
from workshop_lab.device.history import error_cost

def compare(h, suite, base):
    names = h.names('runs/' + suite)
    if base not in names or len(names) < 2:
        raise ValueError('Need a paired baseline and alternatives')
    cases = h.cases(suite)
    if not cases:
        raise ValueError('No test cases')
    costs = {}
    answers = {}
    for n in names:
        answers[n] = h.answers(suite, n, deep=True)
        costs[n] = {k: error_cost(c, answers[n][k]) for k, c in cases.items()}
    rows = {}
    moves = {}
    parents = {n: h.node(n)['parents'] for n in names}
    missing = {p for n in names for p in parents[n] if p not in names}
    if missing:
        raise ValueError('Untested parents ' + str(sorted(missing)))
    for n in names:
        good = {k for k in cases if costs[n][k] < costs[base][k]}
        bad = {k for k in cases if costs[n][k] > costs[base][k]}
        moves[n] = (good, bad)
        for k, c in cases.items():
            if answers[n][k] != answers[base][k] and k not in rows:
                rows[k] = dict(expected=c.get('accept', [c.get('number')]), group=c.get('group', k), answers=[answers[m][k] for m in names], costs=[costs[m][k] for m in names])
    matrix = []
    for src, (wins, losses) in moves.items():
        for dst, (w, other_losses) in moves.items():
            if src == dst:
                continue
            matrix.append(dict(source=src, alternate=dst, preserved_fixes=len(wins & w), forgone_fixes=len(wins - w), new_fixes=len(w - wins), avoided_losses=len(losses - other_losses), additional_losses=len(other_losses - losses), remaining_losses=len(losses & other_losses)))
    return dict(baseline=base, names=names, parents=parents, cases=rows, matrix=matrix)

__all__ = ['compare']
