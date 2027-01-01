"""Cross-modal loop with the unchanged language head as the only path back to a digit prompt."""

from melded import load, digit_ids, wiring, Path, np, torch, json, require
from media import panel, generate, draw, recognize
from end_to_end import language_answer
import sys


@torch.inference_mode()
def cross(m, t, tag, x, limit=4):
    require(1 <= limit <= 16 and len(x) == 1, "one example and a bounded loop required")
    history = []
    seen = set()
    last = None
    for turn in range(limit):
        first = int(recognize(m, t, tag, x).argmax())
        z = wiring(m, t, [[tag, 0, 0, 0]], panel(tag, x))
        token = int(language_answer(m, t, z)[0])
        history.append(dict(mode=["image", "audio"][tag], internal=first, token=token))
        if token < 0:
            return history, "non-digit"
        if first != token:
            return history, "disagreement"
        if (tag, token) in seen:
            return history, "cycle"
        if token == last:
            return history, "verified echo"
        seen.add((tag, token))
        last = token
        tag = 1 - tag
        x = generate(m, t, str(token), 3)[tag]
    return history, "budget"


def main(folder, out):
    require(not out.exists(), "choose a fresh report")
    m, t = load(folder)
    results = {}
    for tag, panel_data in enumerate(generate(m, t, "0123456789", 3)):
        for i, z in enumerate(panel_data):
            history, reason = cross(m, t, tag, z[None])
            results[f"{tag}.{i}"] = dict(
                history=history,
                reason=reason,
                correct=reason == "verified echo" and history[-1]["token"] == i,
            )
    with out.open("x") as h:
        json.dump(results, h, indent=1)
    print(
        "verified across both directions",
        sum(r["correct"] for r in results.values()),
        "of",
        len(results),
    )


if __name__ == "__main__":
    main(*(Path(k) for k in sys.argv[1:]))
