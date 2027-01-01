"""Separate mathematical audit. Never overwrite locked results or accept a partial response."""

from pathlib import Path
import sys
from wsp_math_review import proof
from wsp_q4_trace import read, save, sha
from wsp_follow import pairs
from wsp_chaintrace import retain, outcome


def analyze(job):
    deck, l, r = pairs(job)
    data = {}
    for label, ids in read(job / "preregistered.json")["groups"].items():
        credits = []
        changed = {}
        aa = {}
        bb = {}
        for k in ids:
            for runs, store, name in [(l, aa, "C7"), (r, bb, "Rebuilt")]:
                row = runs[k]
                why = proof(deck[k], row["answer"], row["stop"])
                if why and not row["ok"]:
                    credits.append(
                        dict(id=k, model=name, reason=why, answer=row["answer"])
                    )
                store[k] = row["ok"] or bool(why)
            if l[k]["ids"] != r[k]["ids"]:
                changed[k] = outcome(aa[k], bb[k])
        data[label] = dict(
            credits=credits,
            changed=changed,
            n=len(ids),
            before=sum(aa.values()),
            after=sum(bb.values()),
            **retain([aa], bb),
        )
    return dict(
        panels=data,
        source=sha(job / "summary.json"),
        review=sha(Path(__file__).with_name("wsp_math_review.py")),
    )


if __name__ == "__main__":
    result = analyze(Path(sys.argv[1]))
    save(Path(sys.argv[2]), result)
    for k, z in result["panels"].items():
        print(k, z["before"], z["after"], z["extra"], z["missing"])
