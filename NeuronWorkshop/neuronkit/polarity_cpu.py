"""Optional compiled pair updates for reusable CPU direction searches.

Private kernel. Inputs are validated by polarity.separate. No machine code
is shipped or written to disk. The tensor path remains the default.
"""

from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def _compiled():
    try:
        from numba import njit
    except ImportError as err:
        raise ImportError("Install numba or select engine='torch' for polarity.separate.") from err

    @njit(fastmath=False)
    def solve(gram, mass, sign, g, steps, tol):
        size = len(mass)
        for step in range(steps):
            best = -np.inf
            src = dst = -1
            for positive in (True, False):
                hi = -np.inf
                lo = np.inf
                i = j = -1
                for k in range(size):
                    if sign[k] != positive:
                        continue
                    z = g[k]
                    if z > hi and mass[k] > 0.0:
                        i, hi = k, z
                    if z < lo:
                        j, lo = k, z
                if i < 0 or j < 0:
                    raise ValueError("lost simplex support")
                need = hi - lo
                if need > best:
                    best, src, dst = need, i, j
            if src < 0 or dst < 0:
                raise ValueError("invalid pair")
            if best <= tol:
                break
            scale = gram[src, src] + gram[dst, dst] - 2.0 * gram[src, dst]
            delta = mass[src]
            if scale > 0.0:
                delta = min(delta, best / scale)
            mass[src] -= delta
            mass[dst] += delta
            for k in range(size):
                g[k] += delta * (gram[k, dst] - gram[k, src])

    return solve


def tighten(gram, mass, sign, steps, tol):
    gradient = gram @ mass
    _compiled()(gram.numpy(), mass.numpy(), sign.numpy(), gradient.numpy(), steps, float(tol))
    return mass
