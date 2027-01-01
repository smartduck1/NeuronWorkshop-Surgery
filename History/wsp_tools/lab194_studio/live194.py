"""Embed the chosen repair in the existing readout and verify from raw pixels."""

from base194 import *
from model193 import *
from experiment193 import parse

STYLES = [
    "blues",
    "classical",
    "country",
    "disco",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "reggae",
    "rock",
]


def music_states(m, styles):
    ids = [
        m.tokenizer.encode(
            "Play instrumental music in this genre: " + s, add_special_tokens=False
        ).ids
        for s in styles
    ]
    n = max(map(len, ids))
    tok = torch.tensor([a + [0] * (n - len(a)) for a in ids], device="cuda")
    hidden = m.model(input_ids=tok, use_cache=False).last_hidden_state
    return hidden[torch.arange(len(ids)), [len(a) - 1 for a in ids]].float()


def repaired(m, folder):
    lock = read(folder / "freeze.json")
    file = folder / "deltas.safetensors"
    need(lock["host"] == m.digest and sha(file) == lock["changes"], "invalid parent")
    i = lock["chosen"]
    w = m.branch("route")
    w["h55.A"] = w["h55.A"] + load_file(file, device="cuda")["step" + str(i)]
    path = parse(lock["plan"]) + [
        Edge(k, "answer", v) for k, v in lock["trials"][i]["blend"].items()
    ]
    validate(path, w)
    return w, path


@torch.no_grad()
def audit():
    m = load_sight(MODEL)
    if not Path("style.safetensors").exists():
        save_file(
            {"music": music_states(m, STYLES)},
            "style.safetensors",
            metadata={"styles": json.dumps(STYLES), "host": m.digest},
        )
    w, p = repaired(m, LAB / "approved")
    log("weight updated", p)
    info = read("approved/freeze.json")
    results = {}
    for key, file, label in [
        ("known", PRE / "prospect/replica.npz", info["trials"][info["chosen"]]["pred"]),
        (
            "blind",
            LAB / "reserved.npz",
            read("approved/heldout.json")["results"]["repaired"]["pred"],
        ),
    ]:
        d = np.load(file)
        classifications = []
        ids = []
        for i, x in enumerate(torch.from_numpy(d["image"]).cuda().split(80)):
            f = [tower(b, m.branch("vision")) for b in x.split(20)]
            r = Replay(m, w, {k: torch.cat([v[k] for v in f]) for k in f[0]}, p)
            classifications.extend(r.z.argmax(-1).tolist())
            ids.extend(tokens_all(m, w, r.base).tolist())
            if i % 12 == 0:
                log(key, i)
        y = d["label"]
        ids = torch.tensor(ids)
        results[key] = dict(
            matches=int((np.array(classifications) == label).sum()),
            correct=int((np.array(classifications) == y).sum()),
            tokens=int((ids == w["ids"].cpu()[y]).sum()),
            pred=classifications,
        )
        log(
            key,
            results[key]["matches"],
            results[key]["correct"],
            results[key]["tokens"],
        )
    write(
        "approved/live.json",
        dict(model=m.digest, program=[e.id for e in p], results=results),
    )


if __name__ == "__main__":
    audit()
