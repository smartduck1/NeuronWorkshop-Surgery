"""Compare layer sweeps by loss crossings and select nondominated changes."""
from __future__ import annotations
import math
import numpy as np
from workshop_lab.vision.vision_inputs import check
from workshop_lab.vision.vision_inputs import sha

def cohort(s):
    check(isinstance(s, str) and 0 < len(s) <= 90 and s.isprintable(), 'bad label')
    return s

def pseudonym(root, k):
    return sha((root + '\x00' + str(k)).encode())[:16]

def measurements(matrix, floor, slack):
    """Paired measurements against the parent. Count a crossing even inside the dead band."""
    x = np.asarray(matrix, dtype=np.float64)
    check(x.ndim == 2 and min(x.shape) > 0 and np.all(np.isfinite(x)) and (x.min() >= 0), 'invalid loss matrix')
    check(all((math.isfinite(t) and t >= 0 for t in (floor, slack))), 'bad thresholds')
    delta = x[0] - x
    fixed = (x[0] > floor) & (x <= floor)
    broke = (x[0] <= floor) & (x > floor)
    result = []
    for m, y in enumerate(x):
        g = delta[m]
        h = (g > slack) | fixed[m]
        b = (g < -slack) | broke[m]
        result.append(dict(mask=m, helped=int(h.sum()), harmed=int(b.sum()), repaired=int(fixed[m].sum()), regressed=int(broke[m].sum()), meanGain=float(g.mean()), worst=float(min(0.0, g.min())), meanLoss=float(y.mean())))
    return result

def nondominated(rows):
    """Prefer more repaired cases and mean gain, fewer new failures and fewer affected cases for the worse."""
    vec = np.array([[a['repaired'], -a['regressed'], -a['harmed'], a['meanGain']] for a in rows], dtype=float)
    check(np.all(np.isfinite(vec)), 'bad values')
    return [v['mask'] for v, x in zip(rows, vec) if not np.any(np.all(vec >= x, 1) & np.any(vec > x, 1))]

__all__ = ['cohort', 'pseudonym', 'measurements', 'nondominated']
