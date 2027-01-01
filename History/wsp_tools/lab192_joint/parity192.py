"""Audit the lowered speech operations against the untouched donor on the same inputs at every stage."""

from compile192 import *
import onnxruntime as ort


def check(root, body, out):
    plan = read(body / "program.json")
    w = load_file(body / "body.safetensors")
    with safe_open(body / "train-only.safetensors", framework="pt") as f:
        table = f.get_tensor("target")
        alphabet = f.metadata()["abc"]
    index = np.fromfile(root / "unicode_indexer.bin", dtype="<i4")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    sessions = {
        k: ort.InferenceSession(
            str(root / name), opt, providers=["CPUExecutionProvider"]
        )
        for k, name in FILES.items()
    }
    report = []

    def compare(name, arguments, **feed):
        ref = sessions[name].run(None, {k: v.numpy() for k, v in arguments.items()})[0]
        y = execute(plan[name], w, feed or arguments)
        a = torch.from_numpy(ref)
        need(a.shape == y.shape, "shape mismatch")
        error = float((a - y).norm() / a.norm())
        report.append(dict(stage=name, relative=error, peak=float((a - y).abs().max())))
        print(name, report[-1])
        return a

    for t, text in enumerate(
        ["<en>The small cabin has two doors.</en>", "<en>Next stop, Main Street!</en>"]
    ):
        chars = table[[alphabet.index(k) for k in text]][None]
        ids = torch.tensor([index[[ord(k) for k in text]].tolist()], dtype=torch.long)
        mask = torch.ones(1, 1, len(text))
        length = {"style_dp": w["speech.pace"][t : t + 1], "text_mask": mask}
        txt = {"style_ttl": w["speech.style"][t : t + 1], "text_mask": mask}
        compare("length", dict(length, text_ids=ids), chars=chars[:, :, :64], **length)
        z = compare("text", dict(txt, text_ids=ids), chars=chars[:, :, 64:], **txt)
        noise = torch.randn(
            (1, 144, 40), generator=torch.Generator().manual_seed(312 + t)
        )
        lat = compare(
            "flow",
            dict(
                txt,
                noisy_latent=noise,
                text_emb=z,
                latent_mask=torch.ones(1, 1, 40),
                current_step=torch.tensor([0.0]),
                total_step=torch.tensor([6.0]),
            ),
        )
        compare("wave", dict(latent=lat))
    write(out, report)


if __name__ == "__main__":
    check(*(Path(x) for x in sys.argv[1:]))
