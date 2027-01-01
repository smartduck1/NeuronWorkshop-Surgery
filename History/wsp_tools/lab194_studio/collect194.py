from base194 import *
from model193 import *
from experiment193 import parse

CONCEPTS = [
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    "drum piano bass guitar flute violin bell marimba synth strings high low bright soft jazz rock classical electronic ambient dance funk blues pop minor major beat waltz slow fast chord melody rhythm",
    "left right center top bottom north south west east",
]


@torch.no_grad()
def extract(m, path, target):
    d = np.load(path)
    seq = parse(PLAN)
    parts = []
    w = m.branch("route")
    for i, block in enumerate(torch.from_numpy(d["image"]).cuda().split(80)):
        x = [tower(a, m.branch("vision")) for a in block.split(20)]
        f = {k: torch.cat([v[k] for v in x]) for k in x[0]}
        r = Replay(m, w, f, seq)
        _, b, _ = r.replay(seq[:2])
        row = {
            "h55": r.base["h55"].float(),
            "answer": r.base["answer"],
            "z2": b,
            "z3": r.z,
        }
        for k in ["eye", "p21", "p23", "p17", "v21", "v23", "h39", "h47", "h33"]:
            row[k] = F.normalize(r.base[k].float() - w[k + ".center"]) @ w[k + ".A"]
        parts.append({k: t.cpu() for k, t in row.items()})
        if i % 8 == 0:
            log(target, i, len(block))
    save_file(
        {k: torch.cat([v[k] for v in parts]) for k in parts[0]},
        target,
        metadata={"model": m.digest, "plan": PLAN, "panel": sha(path)},
    )


@torch.no_grad()
def prepare(m):
    names = [*CONCEPTS[0], *CONCEPTS[1].split(), *CONCEPTS[2].split()]
    w = m.branch("route")
    ids = w["ids"]
    word = (
        m.lm_head.weight[ids].float()
        * ((m.lm_head.logit_scale[ids].float() * m.lm_head.logit_scale_factor)[:, None])
    )
    features = dict(
        word=word,
        shape=language(m, SHAPES),
        color=language(m, COLORS),
        states=language(m, names),
    )
    save_file(
        features,
        "concepts.safetensors",
        metadata={"names": json.dumps(names), "model": m.digest},
    )
    log("concepts", len(names))


if __name__ == "__main__":
    m = load_sight(MODEL)
    prepare(m)
    extract(m, PRE / "prospect/replica.npz", "known.safetensors")
    extract(m, LAB / "reserved.npz", "blind.safetensors")
