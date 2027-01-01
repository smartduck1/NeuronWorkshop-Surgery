"""Trace exact competition between image-answer tokens before common normalization. Audit only. No edit selection."""

from mind195 import *


def crossings(a, b):
    # Each score is affine before dividing by the common positive norm.
    candidates = [0.0, 1.0]
    for j in range(len(a)):
        for k in range(j):
            x = a[j] - a[k]
            y = b[j] - b[k]
            if x * y < 0:
                candidates.append(float(x / (x - y)))
    bounds = sorted(set(candidates))
    seq = []
    for l, r in zip(bounds, bounds[1:]):
        c = int(np.argmax(a + (b - a) * ((l + r) * 0.5)))
        if not seq or seq[-1]["id"] != c:
            seq.append(dict(start=l, id=c))
    return seq


@torch.no_grad()
def trace(m, panels, dest):
    w = m.branch("route")
    need(read(panels / "report.json")["model"] == m.digest, "wrong experimental branch")
    old = dict(w)
    with safe_open(PARENT / "model.safetensors", framework="pt") as f:
        old["h55.A"] = f.get_tensor("route.h55.A").cuda()
    delta = w["h55.A"] - old["h55.A"]
    ids = w["ids"]
    head = (
        m.lm_head.weight[ids].float()
        * (m.lm_head.logit_scale[ids].float() * m.lm_head.logit_scale_factor)[:, None]
    )
    rows = []
    for key, file in [
        ("known", PRE / "prospect/replica.npz"),
        ("recent", LAB / "reserved.npz"),
        ("fresh", WORK / "unseen.npz"),
    ]:
        d = read(panels / (key + ".json"))
        need(d["source"] == sha(file), "photo source changed")
        changes = [i for i, (p, q) in enumerate(zip(d["prior"], d["pred"])) if p != q]
        images = np.load(file)["image"]
        for block in sorted({i // 80 for i in changes}):
            start = block * 80
            x = torch.from_numpy(images[start : start + 80]).cuda()
            chunks = [tower(t, m.branch("vision")) for t in x.split(20)]
            edges = parse(m.program)
            r = Replay(
                m, w, {k: torch.cat([f[k] for f in chunks]) for k in chunks[0]}, edges
            )
            before = dict(r.base)
            orient(m, old, before, edges)
            a = (before["answer"] @ head.T).cpu().double().numpy()
            b = (r.base["answer"] @ head.T).cpu().double().numpy()
            init = F.normalize(r.base["h55"].float() - w["h55.center"])
            for i in [i for i in changes if i // 80 == block]:
                j = i - start
                p, q = int(a[j].argmax()), int(b[j].argmax())
                need(p == d["prior"][i] and q == d["pred"][i], "endpoint mismatch")
                diff = w["write"] @ (head[q] - head[p])
                mat = init[j, :, None] * delta * diff[None]
                m0 = float(a[j, q] - a[j, p])
                m1 = float(b[j, q] - b[j, p])
                residue = abs(m1 - m0 - float(mat.sum()))
                need(residue < 0.002, "bad decomposition")
                best = mat.abs().flatten().topk(12).indices
                ranked = [
                    dict(
                        row=int(k // 10),
                        column=int(k % 10),
                        signed_effect=float(mat.flatten()[k]),
                    )
                    for k in best
                ]
                seq = crossings(a[j], b[j])
                need(seq[0]["id"] == p and seq[-1]["id"] == q, "bad trace")
                truth = d["truth"][i]
                row = dict(
                    panel=key,
                    row=i,
                    source_id=d["indices"][i],
                    before=LABELS[p],
                    after=LABELS[q],
                    truth=LABELS[truth],
                    before_margin=m0,
                    after_margin=m1,
                    events=[
                        dict(fraction=x["start"], answer=LABELS[x["id"]]) for x in seq
                    ],
                    decomposition_error=residue,
                    top_changes=ranked,
                )
                rows.append(row)
                log(key, i, row["events"], residue)
    write(
        dest,
        dict(
            model=m.digest,
            code=sha(__file__),
            matrix="route.h55.A",
            domain="ten image labels, linear path in weight space",
            traces=rows,
        ),
    )


if __name__ == "__main__":
    trace(load_mind(WORK / "DoryMind"), Path(sys.argv[1]), Path(sys.argv[2]))
