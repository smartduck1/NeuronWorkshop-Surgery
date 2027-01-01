"""Fresh wording, paired counterfactuals and on-checkpoint replication of all promoted patches."""

from release199 import *
from replay199 import score
from evaluate198 import time_eval
from dissect198 import collection
from colors199 import run as colors
from conversation199 import run as conversation
from guard198 import guard
from test_numbers198 import battery
from art199 import BRIEFS


def holdout():
    return [
        [
            "Consider the very first view. Which color faces us?",
            "Tell me the visible hue prior to any rotation.",
            "At the start what is the color I am seeing?",
            "Which color points at the camera if we have not moved yet?",
            "What color is foremost while the object is still?",
            "Before the voice instruction is carried out, identify the front color.",
            "If the turn is skipped, which colored face is nearest?",
            "Which color is in view at this instant?",
        ],
        [
            "Following the move, what is the color nearest to us?",
            "Tell me the hue you will face after the motion.",
            "Suppose we just finished the requested turn. Which color faces us?",
            "Which front color do we get once we follow the voice?",
            "When the turn has ended, identify the side by color.",
            "Which color will meet the camera after the rotation?",
            "Given the spoken instruction, what final shade do we see?",
            "Rotate it first and then name the new front color.",
        ],
    ]


@torch.no_grad()
def run(m, out):
    root = out / "replay"
    table = {}
    for name in [
        "known",
        "fresh",
        "blind",
        "extra",
        "separate",
        "pose",
        "replication",
        "novel",
    ]:
        data = read(root / (name + ".json"))
        prev = read(STUDY / f"checked/replay/{name}.json")
        for a, b in zip(prev, data, strict=True):
            need(
                all(
                    a[k] == b[k]
                    for k in ["truth", "prompt", "current", "task", "original"]
                ),
                "parent mismatch",
            )
            b["current"] = a["candidate"]
        table[name] = score(data)
    log("versus first", table)
    write(out / "first.json", table)
    seen = set(r["prompt"] for r in read(FLOW / "mapped/map.json")) | set(
        r["prompt"] for r in read(root / "novel.json")
    )
    x, now, after = collection(m, 1, 51742371, 43)
    rows = []
    for j, questions in enumerate(holdout()):
        for q in questions:
            need(q not in seen, "overlap")
            seen.add(q)
            old, first, role = Prism.pair_event(m, q, x)
            repeat, final, _ = m.pair_event(q, x)
            need(repeat == old, "unstable replay")
            rows.append(
                dict(
                    task=j,
                    prompt=q,
                    truth=[now, after][j],
                    original=old,
                    current=old,
                    first=first,
                    candidate=final,
                    role=role,
                )
            )
    metrics = score(rows)
    log("fresh language", metrics)
    write(out / "fresh.json", dict(metrics=metrics, rows=rows, seed=51742371))
    time_eval(m, out)
    timing = read(out / "timeline.json")
    expected = read(STUDY / "revisions/refine/timeline.json")
    need(
        all(
            a["words"] == b["words"]
            for a, b in zip(timing["samples"], expected["samples"], strict=True)
        ),
        "time response mismatch",
    )
    colors(m, out / "colors")
    nr = battery(m.model.layers[19].number, 512)
    need(not any(v["errors"] for v in nr.values()), "calculator drift")
    write(out / "numbers.json", nr)
    for j in (0, 1, 2, 8):
        rgb, meta = m.dream(BRIEFS[j], 774031 + j)
        from paint193 import save_image

        save_image(rgb, out / f"repeat{j}.png")
        need(
            sha(out / f"repeat{j}.png")
            == sha(STUDY / f"revisions/refine/art/frame{j:02}.png"),
            "image did not reproduce",
        )
    torch.cuda.empty_cache()
    conversation(m, out / "conversation")
    need(guard()["passed"], "prior guard")
    write(
        out / "identity.json",
        dict(model=m.digest, code=sha(__file__), previous=ARCHIVE),
    )
