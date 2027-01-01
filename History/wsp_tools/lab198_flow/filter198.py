"""Distill speech confidence from the donor's recurrent gates using disjoint speakers and environment folds."""

from probenoise198 import *
from voicegate198 import VoiceFilter, state_vector
from safetensors.torch import save_file


def batches():
    for tag, path, prefix in [
        ("speech", "commands.zip", ""),
        ("sounds", "sounds.zip", "ESC-50-master/audio/"),
    ]:
        with zipfile.ZipFile(SITE / path) as archive:
            items = read(SITE / "recordings" / (tag + ".json"))["records"]
            counts = collections.Counter()
            for z in items:
                key = z["key"]
                k = z["split"]
                if tag == "speech" and counts[k, z["label"]] >= [64, 12, 16][k]:
                    continue
                counts[k, z["label"]] += 1
                yield k, tag, key, mono(io.BytesIO(archive.read(prefix + key)))


def train(out):
    out.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(99119)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    ref = ort.InferenceSession(
        str(KIT.parent / "models/vad/silero_vad.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    data = []
    rng = np.random.default_rng(29181)
    for fold, tag, key, w in batches():
        h = c = np.zeros((2, 1, 64), "f")
        if tag == "sounds" and fold == 0:
            offset = int(rng.uniform(0, max(1, len(w) - 32000)))
            w = w[offset : offset + 32000]
        if fold == 0:
            w = w * rng.uniform(0.35, 1.2) + rng.normal(
                0, rng.uniform(0.00001, 0.012), len(w)
            ).astype("f")
        values = []
        for v in np.pad(w, (1600, 4608))[: ((len(w) + 6208) // 512) * 512].reshape(
            -1, 1, 512
        ):
            y, h, c = ref.run(None, dict(x=v, h=h, c=c))
            values.append(
                np.concatenate([h.reshape(-1), np.tanh(c.reshape(-1)), y.flatten()])
            )
        data.append((fold, tag, key, np.stack(values)))
    log("examples", len(data))
    net = VoiceFilter()

    def examples(fold):
        x = []
        y = []
        for f, tag, key, z in data:
            if f != fold:
                continue
            gate = (
                np.convolve((z[:, -1] >= 0.55).astype(int), np.ones(4), "full")[
                    : len(z)
                ]
                == 4
            )
            if gate.any():
                x.append(z[gate])
                y += [float(tag == "speech")] * int(gate.sum())
        return torch.from_numpy(np.concatenate(x)), torch.tensor(y)

    x, y = examples(0)
    u, v = examples(1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.015)
    yes, neg = [torch.where(y == v)[0] for v in [1.0, 0.0]]
    best = 10
    for i in range(600):
        ids = torch.cat([a[torch.randint(len(a), (64,))] for a in [yes, neg]])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            net(x[ids])[:, 0], y[ids]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i + 1) % 25 == 0:
            net.eval()
            with torch.no_grad():
                val = torch.nn.functional.binary_cross_entropy_with_logits(
                    net(u)[:, 0], v
                )
                if float(val) < best:
                    best = float(val)
                    step = i + 1
                    save = {k: r.detach().clone() for k, r in net.state_dict().items()}
            net.train()
    net.load_state_dict(save)
    net.eval()
    save_file(save, out / "weights.safetensors")
    by = collections.defaultdict(collections.Counter)
    rows = []
    for f, tag, key, z in data:
        if f != 2:
            continue
        gate = (
            np.convolve((z[:, -1] >= 0.55).astype(int), np.ones(4), "full")[: len(z)]
            == 4
        )
        with torch.no_grad():
            q = net(torch.from_numpy(z)).sigmoid()[:, 0].numpy()
        hit = bool((gate & (q > 0.75)).any())
        by[tag].update(dict(n=1, original=int(gate.any()), learned=int(hit)))
        rows.append(dict(key=key, tag=tag, original=bool(gate.any()), learned=hit))
    log(dict(by), step)
    write(
        out / "lock.json",
        dict(
            weights=sha(out / "weights.safetensors"),
            donor=sha(FLOW / "detector/weights.safetensors"),
            step=step,
            report=by,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    train(Path(sys.argv[1]))
