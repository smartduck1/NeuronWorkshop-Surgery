from base198 import *
from voicegate198 import *
import onnx, onnxruntime as ort, numpy as np
from scipy.signal import resample_poly
from scipy.io import wavfile
from safetensors.torch import save_file


@torch.no_grad()
def donate(folder):
    folder.mkdir()
    src = KIT.parent / "models/vad/silero_vad.onnx"
    net = VoiceGate().eval()
    values = [
        torch.from_numpy(onnx.numpy_helper.to_array(t).copy())
        for t in onnx.load(str(src)).graph.initializer
    ]
    need(len(values) == 40, "wrong donor version")
    net.filters.weight.copy_(values[0])
    net.adapt.weight.copy_(values[1])
    for i, (base, mix) in enumerate([(2, 26), (8, 28), (14, 30), (18, 32)]):
        skip, depth, point, down = net.stages[i]
        for layer, start in [
            (depth, base),
            (point, base + 2),
            (skip, base + 4),
            (down, mix),
        ]:
            if isinstance(layer, nn.Identity):
                continue
            layer.weight.copy_(values[start])
            layer.bias.copy_(values[start + 1])
    net.end.weight.copy_(values[24])
    net.end.bias.copy_(values[25])
    for i, ix in enumerate([34, 37]):
        a, b, c = values[ix : ix + 3]
        for key, v in zip(
            ["weight_ih", "weight_hh", "bias_ih", "bias_hh"],
            [a[0], b[0], *c[0].chunk(2)],
        ):
            # ONNX IOFC to PyTorch IFGO.
            g = v.chunk(4)
            getattr(net.state, key + "_l" + str(i)).copy_(
                torch.cat([g[j] for j in [0, 2, 3, 1]])
            )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    ref = ort.InferenceSession(
        str(src), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    errors = []
    rows = []
    isolated = []
    crossed = 0
    for p in [
        *sorted(
            (FLOW.parent.parent / "outputs/DorySense-196/media").glob("voice?.wav")
        ),
        WORLD / "revised/p_ring/observed.wav",
    ]:
        rate, w = wavfile.read(p)
        x = resample_poly(w.astype("f") / 32768, 16000, rate)
        state = None
        h = c = np.zeros((2, 1, 64), "f")
        probs = []
        for part in np.pad(x, (2048, 8192))[: ((len(x) + 10240) // 512) * 512].reshape(
            -1, 1, 512
        ):
            check, frozen = net(
                torch.from_numpy(part), (torch.from_numpy(h), torch.from_numpy(c))
            )
            y, h, c = ref.run(None, dict(x=part, h=h, c=c))
            isolated.append(
                [
                    float(abs(r - t.numpy()).max())
                    for r, t in zip([y, h, c], [check, *frozen])
                ]
            )
            z, state = net(torch.from_numpy(part), state)
            errors.append(
                [
                    float(abs(r - t.numpy()).max())
                    for r, t in zip([y, h, c], [z, *state])
                ]
            )
            crossed += int((float(z) >= 0.55) != (float(y.item()) >= 0.55))
            probs.append(float(z))
        rows.append(dict(source=p.name, frames=len(probs), peak=max(probs)))
    largest = np.max(errors, axis=0).tolist()
    direct = np.max(isolated, axis=0).tolist()
    log(rows, largest, direct, crossed)
    need(
        largest[0] < 0.0001 and max(direct) < 0.001 and crossed == 0,
        "failed conversion",
    )
    save_file(net.state_dict(), folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            src=sha(src),
            weights=sha(folder / "weights.safetensors"),
            errors=largest,
            one_step=direct,
            disagreements=crossed,
            checks=rows,
            frames=len(errors),
        ),
    )


if __name__ == "__main__":
    donate(Path(sys.argv[1]))
