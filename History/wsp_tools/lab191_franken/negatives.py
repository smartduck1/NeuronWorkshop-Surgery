from native import *
from safetensors.torch import save_file


@torch.inference_mode()
def collect(path, out):
    m, t = open_model(path)
    f = Path.home() / "NeuronWorkshop/texts/calib.i32"
    inputs = np.fromfile(f, dtype="<i4", count=4096)
    if len(inputs) != 4096 or inputs.min() < 0 or inputs.max() >= 131072:
        raise ValueError("bad corpus")
    xs = []
    for r in torch.tensor(inputs.astype("int64"), device="cuda").view(-1, 64).split(8):
        xs.append(observe(m, m.model.embed_tokens(r))["h"].flatten(0, 1).float())
    save_file({"negative": torch.cat(xs).cpu()}, out)
    print("text calibration", len(inputs))


if __name__ == "__main__":
    collect(*sys.argv[1:])
