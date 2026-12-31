"""Explain a frozen direct classifier edit without training or saving any model."""
from __future__ import annotations
import numpy as np
import workshop_lab.vision.guardedit as edit
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import sha

def state(y, b, a):
    if b == y:
        return 'lost' if a != b else 'kept'
    return 'fixed' if a == y else 'other' if a != b else 'missed'

def leave_one(z, features, dw, y):
    """Vectorized exact score arithmetic for removing each scalar in isolation.

    Compare the affected class to the highest unaffected competitor. Never
    allocate a cases x weights x classes cube or serialize model variants.
    """
    z,features,dw=(np.asarray(a,dtype=np.float64)for a in (z,features,dw))
    y=np.asarray(y)
    check(z.ndim==2 and y.shape==(len(z),)and y.dtype.kind in 'iu'and (y>=0).all()and (y<z.shape[1]).all(),'invalid class indices')
    check(z.ndim == 2 and features.ndim == 2 and (dw.shape == (z.shape[1], features.shape[1])) and (len(features) == len(z) == len(y)) and (z.shape[1] >= 2) and (len(z) > 0), 'ablation shape mismatch')
    check(all((np.isfinite(a).all() for a in (z, features, dw))), 'non-finite input')
    choices = z.argmax(1)
    correct = choices == y
    out = []
    for row in range(dw.shape[0]):
        if not np.any(dw[row]):
            continue
        other = z.copy()
        other[:, row] = -np.inf
        rival = other.argmax(1)
        limit = other[np.arange(len(z)), rival]
        for col in np.flatnonzero(dw[row]):
            score = z[:, row] - dw[row, col] * features[:, col]
            winner = np.where((score > limit) | (score == limit) & (row < rival), row, rival)
            changed = choices != winner
            goes = winner == y
            uncertainty = np.abs(score - limit) <= 2e-05 * (1 + np.abs(limit))
            out.append(dict(row=int(row), col=int(col), delta=float(dw[row, col]), changed=int(changed.sum()), would_lose=int(np.sum(correct & ~goes)), would_fix=int(np.sum(~correct & goes)), near_ties=int(uncertainty.sum())))
    return out

def details(z, b, f, delta, bank, ridx):
    """Decompose the final winner versus the old winner, with signs."""
    before = z.argmax(1)
    after = b.argmax(1)
    shift = f @ delta.T
    check(np.allclose(z + shift, b, rtol=0.0003, atol=0.0004), 'final classifier replay mismatch')
    lo, hi = edit.intervals(z, shift, bank.y)
    out = []
    for i in ridx:
        old = int(before[i])
        new = int(after[i])
        target = int(bank.y[i])
        check(old != new, 'need a changed winner')
        terms = np.concatenate((f[i] * delta[new], -f[i] * delta[old]))
        order = np.argsort(-np.abs(terms), kind='stable')
        contributors = []
        width = delta.shape[1]
        for j in order[:8]:
            if terms[j] == 0:
                continue
            r = new if j < width else old
            k = int(j % width)
            contributors.append(dict(row=r, col=k, delta=float(delta[r, k]), effect=float(terms[j])))
        gap0 = float(z[i, new] - z[i, old])
        gap1 = float(b[i, new] - b[i, old])
        entry = edit.intervals(z[i:i + 1], shift[i:i + 1], np.array([new]))[0][0]
        leave = edit.intervals(z[i:i + 1], shift[i:i + 1], np.array([old]))[1][0]
        supported = bool(entry <= 1 and leave >= 0 and ((z[i] + shift[i]).argmax() == new))
        out.append(dict(id=sha((bank.file_sha + bank.ids[i]).encode())[:14], slice=bank.slices[i], status=state(target, old, new), truth=target, old=old, new=new, from_margin=gap0, to_margin=gap1, estimated_entry=float(entry) if supported else None, estimated_exit=float(leave) if supported else None, truth_range=[float(lo[i]), float(hi[i])] if lo[i] < hi[i] else None, initial=z[i].tolist(), slope=shift[i].tolist(), measured=b[i].tolist(), residual=float(gap1 - gap0 - terms.sum()), terms=contributors))
    return out

__all__ = ['state', 'leave_one', 'details']
