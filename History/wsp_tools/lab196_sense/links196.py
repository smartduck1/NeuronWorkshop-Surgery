"""Shared computations. No rotation targets, speech labels or angle formulas in these forward methods."""

from base196 import *
from inner195 import Inner, nn, F, torch, save_file, load_file, np
from safetensors import safe_open


def layer196(n=19):
    from model193 import DoryConfig
    from transformers.models.dory.modeling_dory import DoryMLP

    cfg = DoryConfig.from_pretrained(str(MIND), local_files_only=True)
    with torch.device("meta"):
        layer = DoryMLP(cfg)
    with safe_open(MIND / "model.safetensors", framework="pt") as f:
        prefix = "backbone.layers." + str(2 * n + 1) + ".mixer."
        state = {
            k[len(prefix) :].replace("g_proj.", "gate_proj."): f.get_tensor(k).to(
                device="cuda", dtype=torch.float16
            )
            for k in f.keys()
            if k.startswith(prefix)
        }
    layer.load_state_dict(state, assign=True)
    return layer.eval().requires_grad_(False)


def frame(raw):
    x, y = raw.chunk(2, -1)
    x = F.normalize(x, dim=-1)
    z = F.normalize(torch.linalg.cross(x, y), dim=-1)
    return torch.stack([x, torch.linalg.cross(z, x), z], dim=-1)


class Turn(nn.Module):
    def __init__(self):
        super().__init__()
        self.command = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 2560))
        self.delta = nn.Linear(2560, 6, bias=False)
        self.register_buffer("rest", torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]))

    def forward(self, shared, command):
        # Continuous action is a signed axis times the amount in half-turns.
        batch = torch.cat([command, torch.zeros_like(command[:1])])
        z = self.delta(Inner.cross(shared, self.command(batch)))
        return frame(self.rest + z[:-1] - z[-1:])

    def roll(self, shared, initial, commands):
        transforms = self(shared, commands.flatten(0, 1)).view(
            *commands.shape[:2], 3, 3
        )
        states = [initial]
        for step in transforms.unbind(1):
            states.append(step @ states[-1])
        return torch.stack(states, 1)


class Retinal(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        k = 3
        for n in [24, 32, 48, 64]:
            stages.extend(
                [nn.Conv2d(k, n, 3, padding=1, stride=2), nn.GroupNorm(4, n), nn.SiLU()]
            )
            k = n
        self.features = nn.Sequential(
            *stages,
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 192),
            nn.SiLU(),
            nn.Linear(192, 2560),
        )
        self.orient = nn.Linear(2560, 6)

    def forward(self, shared, images):
        x = F.interpolate(images, size=(64, 64), mode="area")
        return frame(self.orient(Inner.cross(shared, self.features(x))))
