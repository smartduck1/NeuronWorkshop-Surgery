"""Build an offline checkpoint import for the viewer. No external packages needed."""

from pathlib import Path
import argparse, json
from wsp_chaintrace import trace, need


def build(nodes):
    output = trace(nodes)
    need(len(nodes) >= 2, "need two or more checkpoints")
    index = {}
    history = {}
    totals = []
    events = []
    for node, result in zip(nodes, output, strict=True):
        name = node["name"]
        parent = node["parent"]
        data = index[name] = {v["id"]: v for v in node["rows"]}
        history[name] = history.get(parent, []) + [name]
        if parent is None:
            continue
        before = index[parent]
        counts = {
            k: 0 for k in ["gain", "loss", "unresolved", "review", "kept", "unstable"]
        }
        for e in result["events"]:
            k = e["id"]
            a = before[k]
            b = data[k]
            counts[e["verdict"]] += 1
            path = [dict(checkpoint=j, ok=index[j][k]["ok"]) for j in history[name]]
            events.append(
                dict(
                    old=parent,
                    new=name,
                    key=k,
                    kind=e["verdict"],
                    prompt=b.get("prompt", k),
                    expected=b.get("expected", "Unspecified"),
                    path=path,
                    pairs=[
                        dict(
                            edge=e,
                            answers=[
                                {
                                    s: v[s]
                                    for s in (
                                        "ids",
                                        "pieces",
                                        "stop",
                                        "ok",
                                        "answer",
                                        "reason",
                                    )
                                    if s in v
                                }
                                for v in (a, b)
                            ],
                        )
                    ],
                )
            )
        totals.append(
            dict(
                old=parent,
                new=name,
                n=len(data),
                counts=counts,
                correct=[
                    [sum(v["ok"] is True for v in before.values()), result["correct"]]
                ],
            )
        )
    return dict(format="wsp-view-1", totals=totals, events=events)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    data = build(json.loads(a.source.read_bytes()))
    with a.destination.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
