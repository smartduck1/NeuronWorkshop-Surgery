"""Direct, bounded controller edits fitted only to first-choice margins on development data."""
from __future__ import annotations
from workshop_lab.live.ink_native import limits
from wsp_tools.live_rubric import reviewed
from workshop_lab.live.repair import directions
from workshop_lab.chain.q4_trace import check
import numpy as np
from scipy.optimize import linprog

def screen(b,deck,p,q,*,axes,binary=0,verbose=False):
    base,edit=limits(axes,binary)
    forks = directions(deck, p, q)
    if not forks:raise ValueError('No conflicting answers to repair')
    wanted = [k for k in deck if reviewed(deck[k], p[k]) or reviewed(deck[k], q[k])]
    scores = {}
    book = []

    def trial(spec):
        spec = tuple((round(float(x), 6) for x in spec))
        if spec in scores:
            return scores[spec]
        m = []
        solved = []
        for k, (t, watch, old) in forks.items():
            row, _ = b.run(deck[k], spec, 'fit', watch=watch)
            check(row.get("free")is True,"forced trial cannot earn a gain")
            ok = reviewed(deck[k], row)
            if ok:
                solved.append(k)
            if len(row['ids']) <= t or row['ids'][:t] != p[k]['ids'][:t]:
                m.append(-3.0 if not ok else 0.1)
            else:
                s = row['scores'][t]
                m.append(s['watched'][0] - (s['logits'][1] if s['preferred'] == watch[0] else s['logits'][0]))
        misses = [k for k in forks if k not in solved]
        book.append(dict(spec=spec, missing=misses, margin=m, old=sum((forks[k][2] for k in misses))))
        scores[spec] = np.asarray(m)
        if verbose:print(len(book), spec, misses, flush=True)
        return scores[spec]
    for x, w in [(0, 0), (1, 1), (1, 0), (0, 1), (0.25, 0), (0.5, 0), (0.75, 0), (0.5, 1)]:
        trial((x,)*axes + (w,)*binary)

    def loss(r):
        return (len(r['missing']) + r['old'] * 2, r['old'], -sum((min(v, 0.15) for v in r['margin'])))
    for radius in (0.55, 0.32, 0.2):
        best = min(book, key=loss)
        z = np.array(best['spec'][:axes])
        flags = best['spec'][axes:]

        def eval4(x):
            return trial(tuple(x) + flags)
        old = eval4(z)
        distances = np.where(z > 0.5, -radius, radius)
        jac = np.array([(eval4(z + v) - old) / h for v, h in zip(np.diag(distances), distances)]).T
        n = len(forks)
        bounds = [(max(-0.5 - u, -radius * 1.35), min(1.5 - u, radius * 1.35)) for u in z] + [(0, None)] * n
        priority = [4.0 if f[2] else 1.0 for f in forks.values()]
        for gap in (0.08, 0.28):
            opt = linprog([0.0]*axes + priority, A_ub=np.hstack((-jac, -np.eye(n))), b_ub=old - gap, bounds=bounds)
            check(opt.success, 'margin fit failure')
            eval4(z + opt.x[:axes])
        if not min(book, key=loss)['missing']:
            break
    shortlist = [a for a in sorted(book, key=loss) if a['spec'] not in (base, edit)][:4]
    for a in shortlist:
        dropped = []
        for k in wanted:
            if k in forks:
                continue
            row = b.run(deck[k], a['spec'], 'protect')[0]
            check(row.get("free")is True,"forced trial cannot earn protection")
            if not reviewed(deck[k], row):
                dropped.append(k)
        a['lost_outside_fit'] = dropped
        if verbose:print('protect', a['spec'], dropped, flush=True)
        if not dropped and (not a['missing']):
            break
    selected = min([a for a in shortlist if 'lost_outside_fit' in a], key=lambda a: (len(a['lost_outside_fit']) + a['old'], len(a['missing']) + len(a['lost_outside_fit']), loss(a)))
    clean=not selected["missing"] and not selected["lost_outside_fit"]
    return dict(forks=forks,book=book,selected=selected,meets_development_targets=clean)

__all__ = ['screen']
