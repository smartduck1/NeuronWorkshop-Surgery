from base199 import *
from dissect198 import *


@torch.no_grad()
def run(out):
    m = assemble()
    d = load_file(FLOW / "inspected.safetensors")
    for key, seed, start in [
        ("pose", 887781, 32),
        ("replication", 1427599, 64),
        ("novel", 38860271, 15),
    ]:
        x, now, next_ = collection(m, 1, seed, start)
        case = read(STUDY / f"checked/replay/{key}.json")
        need(next_ == next(r for r in case if r["task"] == 1)["truth"], "drift")
        d[key] = x.cpu()
    from safetensors.torch import save_file

    save_file(d, out)
    print("scene cache", list(d))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
