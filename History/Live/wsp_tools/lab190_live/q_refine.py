"""Create a separate reserve with no prompt overlap."""

from wsp_validate_weights import fresh


def choose_reserve(old, seed):
    seen = {v["prompt"] for v in old.values()}
    for offset in range(500):
        hold = fresh(seed + offset)
        if not seen.intersection(x["prompt"] for x in hold.values()):
            return {"later." + k: dict(x, id="later." + k) for k, x in hold.items()}
    raise ValueError("no unseen deck")
