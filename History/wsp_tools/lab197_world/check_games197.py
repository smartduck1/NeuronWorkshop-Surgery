from plan197 import *


def models():
    bank = load_file(WORLD / "planning/weights.safetensors")
    nets = nn.ModuleDict()
    for k in KINDS:
        net = Planner(Game(k))
        net.load_state_dict(
            {n[len(k) + 1 :]: v for n, v in bank.items() if n.startswith(k + ".")}
        )
        nets[k] = net
    return nets.eval().cuda().requires_grad_(False)


if __name__ == "__main__":
    evaluate(layer196(), models(), Path(sys.argv[1]))
