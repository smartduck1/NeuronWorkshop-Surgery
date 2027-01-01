from surgery import *
from safetensors.torch import load_file
import numpy as np


def run():
    b = Workshop(load_file("cache.safetensors", device="cuda"), np.load("bank.npz"))
    print(
        "signal drift",
        (b.signal(b.t[:40], b.base) - b.d["base_signal"]).abs().max().item(),
        "final drift",
        (b.final(b.t[:40], b.base) - b.d["base_final"]).abs().max().item(),
    )
    ref = b.final(b.t, b.base)
    print("baseline", compact(b.scores(b.base, "validation")))
    for a in [0, 0.2, 0.5, 1.0, 1.6, 2.5, 4.0]:
        for c in ["donor", "random"] if a else ["donor"]:
            w = b.fit(a, 0.0005, c)
            y = b.final(b.t, w)
            print(
                a,
                c,
                compact(b.scores(w, "fit")),
                compact(b.scores(w, "validation")),
                "movement",
                round((ref - y).norm(dim=1).mean().item(), 5),
                round((ref - y).norm(dim=1).max().item(), 5),
                "weights",
                [
                    round(float((w[k] - v).float().norm() / v.float().norm()), 3)
                    for k, v in b.base.items()
                ],
            )


if __name__ == "__main__":
    run()
