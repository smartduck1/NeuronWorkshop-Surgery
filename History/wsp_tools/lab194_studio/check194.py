"""Measure unrestricted vocabulary, half precision ties and retention for each old gain."""

from base194 import *
from model193 import *
from repair194 import features
from live194 import repaired
from types import SimpleNamespace


@torch.no_grad()
def run(out):
    out.mkdir()
    info = read("approved/freeze.json")
    w, p = repaired(
        SimpleNamespace(
            digest=info["host"],
            branch=lambda _: load_file(PRE / "deep/native.safetensors", device="cuda"),
        ),
        LAB / "approved",
    )
    t = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    cfg = read(MODEL / "config.json")
    with safe_open(MODEL / "model.safetensors", framework="pt") as m:
        head = m.get_tensor("lm_head.weight").cuda().half()
        scale = (
            m.get_tensor("lm_head.logit_scale").cuda().half().float()
            / cfg["initializer_range"]
        )
    rec = read(PRE / "prospect/result.json")
    for name, panel in [
        ("known", PRE / "prospect/replica.npz"),
        ("blind", LAB / "reserved.npz"),
    ]:
        f, y = features(panel, LAB / (name + ".safetensors"))
        b = f["h55"].cuda()
        states = F.normalize(b) * 0.26 + project(w, "h55", b)
        extra = sum(
            e.gain * (f[e.source].cuda() @ w["write"])
            for e in p
            if e.target == "answer"
        )
        result = F.normalize(states + extra)
        z = torch.cat(
            [
                (v.half() @ head.T).float().mul_(scale).argmax(1)
                for v in result.split(32)
            ]
        )
        other = read("approved/live.json")["results"][name]["pred"]
        match = (z == w["ids"][y.cuda()]).cpu()
        cross = torch.where(z != w["ids"][other])[0].tolist()
        details = [
            dict(
                index=i,
                label=LABELS[int(y[i])],
                restricted=LABELS[other[i]],
                open=t.decode([int(z[i])]),
                previous=rec["measured"]["three"][i] if name == "known" else None,
            )
            for i in cross
        ]
        report = dict(
            open_correct=int(match.sum()), different=details, open_ids=z.tolist()
        )
        if name == "known":
            report.update(
                kept=int(match[rec["wins"]].sum()),
                restored=int(match[rec["losses"]].sum()),
            )
        log(name, {k: v for k, v in report.items() if k != "open_ids"})
        write(out / (name + ".json"), report)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
