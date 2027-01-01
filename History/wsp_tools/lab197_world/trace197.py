"""Locate changes along a weight edit and test dependence on predicted pose without changing the observed pose."""

from rescue197 import *
from load197 import load_world


@torch.no_grad()
def run(m, out):
    folder = WORLD / "shield"
    lock = read(folder / "lock.json")
    need(
        lock["parent"] == m.digest and sha(folder / "edit.safetensors") == lock["edit"],
        "unaligned edit",
    )
    audit = read(folder / "audit.json")
    change = load_file(folder / "edit.safetensors", device="cuda")["delta"]
    sig, _ = panel(m, "independent")
    feat, y, fold, *_ = inputs()
    feat = feat[fold == 2]
    y = y[fold == 2]
    ix = torch.cat([torch.where(y == k)[0][176:] for k in range(4)])
    torch.manual_seed(790021)
    p = frame(torch.randn(len(ix), 6, device="cuda"))
    rgb = paint(p, m.visual_atlas(), torch.randint(3, (len(ix),), device="cuda"))
    signals = torch.cat(
        [
            m.predict(rgb[b : b + 16], feat[ix][b : b + 16])[-1]
            for b in range(0, len(p), 16)
        ]
    )
    rows = []
    for group, x in [("wording", sig[0]), ("new_poses", signals)]:
        tests = [
            z for z in audit["rows"] if z["panel"] == group and z["task"] in (0, 1)
        ]
        for r in tests:
            if not r["lost"]:
                continue
            opposite = next(t["truth"] for t in tests if t["task"] != r["task"])
            q = r["prompt"]
            # Retain original batch sizes in the two direct comparisons.
            old = utter(m, q, x)
            with temporary(m, PARAM, change):
                new = utter(m, q, x)
            need(old == r["original"] and new == r["edited"], "replay mismatch")
            hidden = question(m, q)
            scales = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]

            def trial(entries):
                x0 = x[entries].clone()
                # Replace the irrelevant time slot by the other predicted state. No true pose enters the inference.
                altered = x0.clone()
                if r["task"] == 0:
                    altered[:, 9:18] = x0[:, :9]
                else:
                    altered[:, :9] = x0[:, 9:18]
                shuffled = x[
                    torch.tensor([(j + 13) % len(x) for j in entries], device=x.device)
                ]
                shift = x0.clone()
                if r["task"] == 0:
                    shift[:, 9:18] = shuffled[:, 9:18]
                else:
                    shift[:, :9] = shuffled[:, :9]

                def words(t):
                    logits = reply(m, m.model.layers[34].exchange, hidden, t)
                    return [
                        m.tokenizer.decode([k]).strip()
                        for k in logits.argmax(-1).tolist()
                    ]

                result = []
                for scale in scales:
                    with temporary(m, PARAM, change * scale):
                        result.append(words(torch.cat([x0, altered, shift])))
                return result

            lost = r["lost"]
            controls = [i for i, g in enumerate(r["truth"]) if old[i] == new[i] == g][
                : len(lost)
            ]
            ids = lost + controls
            curve = trial(ids)
            n = len(ids)
            for i, k in enumerate(ids):
                path = [a[i] for a in curve]
                rows.append(
                    dict(
                        group=group,
                        task=r["task"],
                        prompt=q,
                        index=k,
                        kind="lost" if k in lost else "control",
                        truth=r["truth"][k],
                        opposite=opposite[k],
                        original=old[k],
                        edited=new[k],
                        batch_match=path[0] == old[k] and path[-1] == new[k],
                        trajectory=path,
                        first_flip=next(
                            (s for s, t in zip(scales, path) if t != path[0]), None
                        ),
                        equalized=[a[i + n] for a in curve],
                        shuffled=[a[i + 2 * n] for a in curve],
                    )
                )
    summary = {}
    for kind in ["lost", "control"]:
        chosen = [z for z in rows if z["kind"] == kind]
        summary[kind] = dict(
            n=len(chosen),
            opposite=sum(z["edited"] == z["opposite"] for z in chosen),
            equalized_correct=sum(z["equalized"][-1] == z["truth"] for z in chosen),
            sensitive=sum(z["shuffled"][-1] != z["edited"] for z in chosen),
            aligned=sum(z["batch_match"] for z in chosen),
        )
    log(summary)
    write(
        out,
        dict(
            model=m.digest,
            delta=lock["edit"],
            audit=sha(folder / "audit.json"),
            scales=scales,
            rows=rows,
            summary=summary,
        ),
    )


if __name__ == "__main__":
    run(load_world(FINAL), Path(sys.argv[1]))
