from numbers198 import *
from safetensors.torch import save_file
import random


@torch.no_grad()
def battery(net, count=2048):
    rng = random.Random(15316)
    device = net.decimal.device
    result = {}
    for op in "+-*/%":
        pairs = [
            (rng.randrange(1000000), rng.randrange(int(op in "/%"), 1000000))
            for i in range(count)
        ]
        pairs += [
            (a, b)
            for a in [0, 1, 9, 10, 99, 12345, 100000, 999998, 999999]
            for b in [0, 1, 2, 9, 10, 99, 111, 65535, 499999, 999999]
            if b or op not in "/%"
        ]
        if op in "/%":
            pairs += [
                (rng.randrange(1000000), rng.randrange(1, 50))
                for i in range(count // 4)
            ]
        x = torch.tensor([encode(a, op, b) for a, b in pairs], device=device)
        got = [
            torch.cat(o).cpu().tolist()
            for o in zip(*(net.read(p) for p in x.split(256)))
        ]
        bad = []
        for (a, b), y, r, ok in zip(pairs, *got, strict=True):
            expected = {
                "+": a + b,
                "-": a - b,
                "*": a * b,
                "/": a // max(b, 1),
                "%": a % max(b, 1),
            }[op]
            if (
                not ok
                or (r if op == "%" else y) != expected
                or (op == "/" and r != a % b)
            ):
                bad.append([a, b, y, r, expected])
        result[op] = dict(n=len(pairs), errors=len(bad), examples=bad[:4])
        log(op, result[op])
    return result


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir()
    n = Numeracy().eval()
    data = battery(n)
    write(dest / "test.json", data)
    need(not any(x["errors"] for x in data.values()), "failed arithmetic")
    save_file(n.state_dict(), dest / "weights.safetensors")
    write(
        dest / "lock.json",
        dict(weights=sha(dest / "weights.safetensors"), donor=sha(KIT / "wsp_calc.py")),
    )
