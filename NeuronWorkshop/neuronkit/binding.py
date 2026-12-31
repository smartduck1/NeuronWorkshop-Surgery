"""Balanced text continuations testing binding, word order and a perspective reversal."""

from itertools import permutations
from random import Random
from .thought import OBJECTS


def scenes(seed=205119, n=40):
    """Return two opposite endings for each context. Options and truth are for scoring only."""
    if type(n) is not int or not 2 <= n <= 90:
        raise ValueError("choose 2 to 90 pairs")
    rng = Random(seed)
    rows = []
    for kind in ("binding", "order", "view"):
        items = rng.sample(list(permutations(OBJECTS, 2)), n)
        for j, (a, b) in enumerate(items):
            directions = ["left", "right"]
            rng.shuffle(directions)
            desc = [f"the {a} on the left", f"the {b} on the right"]
            rng.shuffle(desc)
            if kind == "order":
                x, y = directions
                premise = f"The {a} went {x} and the {b} went {y}. The recording repeated their directions in order."
                opts = ["left", "right"]
                endings = [
                    ("The first direction on the recording was", x),
                    ("The second direction on the recording was", y),
                ]
            elif kind == "binding":
                premise = "The two stickers showed " + " and ".join(desc) + "."
                opts = sorted((a, b))
                endings = [
                    (f"The voice chose the {d} sticker. That sticker showed the", key)
                    for d, key in zip(["left", "right"], (a, b))
                ]
            else:
                premise = (
                    "Looking from the stage I saw "
                    + " and ".join(desc)
                    + ". I moved to the other side and faced the stage."
                )
                opts = sorted((a, b))
                endings = [
                    (f"From here the model on my {d} is the", key)
                    for d, key in zip(["left", "right"], (b, a))
                ]
            rng.shuffle(endings)
            for end, key in endings:
                rows.append(
                    dict(
                        kind=kind,
                        pair=len(rows) // 2,
                        prompt=premise + " " + end,
                        truth=key,
                        options=opts,
                    )
                )
    return rows


def paired_alignment(states, prototypes, labels):
    """Check whether each state difference points toward the corresponding prototype difference.
    Pairs must share a premise and have distinct labels. This is descriptive, separate from ablation.
    """
    import torch
    import torch.nn.functional as F

    if (
        states.ndim != 2
        or len(states) < 2
        or len(states) % 2
        or prototypes.ndim != 2
        or states.size(1) != prototypes.size(1)
        or not states.size(1)
    ):
        raise ValueError("aligned paired states and prototypes required")
    if not all(
        x.device == states.device and x.is_floating_point() and torch.isfinite(x).all()
        for x in (states, prototypes)
    ):
        raise ValueError("expected finite features")
    if (
        labels.shape != (len(states),)
        or labels.dtype != torch.long
        or labels.device != states.device
        or labels.min() < 0
        or labels.max() >= len(prototypes)
        or (labels[::2] == labels[1::2]).any()
    ):
        raise ValueError("each pair needs two distinct valid labels")
    x = states.detach().double()
    y = prototypes.detach().double()[labels]
    change = x[::2] - x[1::2]
    expected = y[::2] - y[1::2]
    cs = F.cosine_similarity(change, expected)
    return dict(
        n=len(cs),
        aligned=int((cs > 0).sum()),
        opposed=int((cs < 0).sum()),
        tied=int((cs == 0).sum()),
        mean=float(cs.mean()),
        values=cs.tolist(),
    )
