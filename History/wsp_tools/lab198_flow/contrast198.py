"""Trace the two most competitive tokens on the frozen and the edited path."""

from cross198 import *
from time198 import Routed


def bundle(m):
    c = m.model.layers[34].chronology
    frozen = load_file(FLOW / "coupled/weights.safetensors", device="cuda")
    c.install_feedback(frozen["link"], frozen["influence"])
    c.load_state_dict(frozen)
    return c


def cases():
    root = FLOW / "coupled"
    return {
        "pose": read(root / "pose.json")["rows"],
        "separate": read(root / "separate/panel-results.json")["rows"],
        **{
            key: read(root / (key + ".json"))
            for key in ["fresh", "extra", "blind", "known"]
        },
    }


@torch.no_grad()
def trace(m, dest):
    c = bundle(m)
    data = load_file(FLOW / "inspected.safetensors", device="cuda") | load_file(
        FLOW / "witness/poses.safetensors", device="cuda"
    )
    old = m.model.layers[34].exchange
    new = Routed(m, c)
    rows = []
    for key, group in cases().items():
        for r in group:
            if r["task"] != 1 or r["original"] == r["current"]:
                continue
            segment = r.get("panel", key)
            signals = data[
                "new_poses"
                if segment == "replay_poses"
                else segment
                if segment in data
                else "independent"
            ]
            scores = signals[:, 9:18] @ c.readout.T / 4
            query = question(m, r["prompt"])
            for j, t in enumerate(signals.split(16)):
                if not any(
                    a != b
                    for a, b in zip(
                        r["original"][16 * j : 16 * j + 16],
                        r["current"][16 * j : 16 * j + 16],
                    )
                ):
                    continue
                raw = reply(m, old, query, t).float()
                mod = reply(m, new, query, t).float()
                for k in range(len(t)):
                    i = j * 16 + k
                    a, b, g = r["original"][i], r["current"][i], r["truth"][i]
                    if a == b:
                        continue
                    A, B = raw[k].argmax(), mod[k].argmax()
                    sample = [m.tokenizer.decode([int(tok)]).strip() for tok in [A, B]]
                    need(
                        sample == [a, b],
                        "trace drift " + str([segment, i, a, b, sample]),
                    )
                    vals, idx = scores[i].topk(2)
                    order = [NAMES[u] for u in idx.tolist()]
                    v = dict(
                        panel=key,
                        prompt=r["prompt"],
                        index=i,
                        old=a,
                        new=b,
                        gold=g,
                        order=order,
                        gap=float(vals[0] - vals[1]),
                        prev=float(raw[k, A] - raw[k, B]),
                        next=float(mod[k, B] - mod[k, A]),
                        base=float(raw[k].topk(2).values.diff().neg()),
                        edit=float(mod[k].topk(2).values.diff().neg()),
                    )
                    if a == g or (g == b and v["gap"] < 2.2):
                        log(v)
                    rows.append(v)
        log(key, len(rows))
    write(dest, rows)


if __name__ == "__main__":
    trace(load_flow(DORY), Path(sys.argv[1]))
