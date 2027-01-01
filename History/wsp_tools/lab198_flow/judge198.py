"""Minimum-norm confidence calibration. Fit only anonymous margin features. No token, prompt, pose, or recording identity is a feature."""

from base198 import *
import numpy as np
from scipy.optimize import minimize, LinearConstraint


def examples(rows):
    for r in rows:
        if r["gold"] not in (r["old"], r["new"]) or {r["old"], r["new"]} != set(
            r["order"]
        ):
            continue
        a, b = r["prev"], r["next"]
        g = r["gap"]
        agreement = 1 if r["new"] == r["order"][0] else -1
        yield (
            [1, a, b, g, agreement, g * agreement, a * agreement, b * agreement],
            1 if r["new"] == r["gold"] else -1,
        )


def fit(rows):
    features, y = zip(*examples(rows))
    xy = np.array(features) * np.array(y)[:, None]
    print("pairs", len(xy), "original better", y.count(-1))
    for d in [4, 5, 6, 8]:
        x = xy[:, :d]
        res = minimize(
            lambda w: w @ w,
            np.zeros(d),
            jac=lambda w: 2 * w,
            method="SLSQP",
            constraints=[LinearConstraint(x, 1, np.inf)],
            options=dict(maxiter=400),
        )
        if res.success and (x @ res.x).min() > 0.999:
            coeff = np.pad(res.x, (0, 8 - d))
            print("fitted", d, "margin", 1 / np.linalg.norm(coeff), coeff)
            return dict(
                coefficients=coeff.tolist(), terms=d, count=len(y), losses=y.count(-1)
            )
    raise ValueError("Evidence is not separable")


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out = Path(sys.argv[2])
    write(out, dict(**fit(read(src)), input_hash=sha(src), method=sha(__file__)))
