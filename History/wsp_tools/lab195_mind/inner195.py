"""A recurrent, differentiable placement path. No text observation, bounding-box code, planner or optimizer inside forward."""

from base195 import *
from paint193 import latents, load_file, save_file
from safetensors import safe_open
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np


class Inner(nn.Module):
    def __init__(self, center):
        super().__init__()
        self.register_buffer("center", center)
        self.intent = nn.Sequential(
            nn.Linear(10240, 96, bias=False),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 2560),
        )
        self.place = nn.Linear(2560, 6)
        self.glance = nn.Sequential(
            nn.Conv2d(4, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.Conv2d(24, 12, 3, padding=1, stride=2),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(12 * 6 * 8, 80),
            nn.LayerNorm(80),
        )
        self.reenter = nn.Sequential(nn.Linear(86, 96), nn.SiLU(), nn.Linear(96, 2560))
        self.revise = nn.Linear(2560, 6)
        self.register_buffer("mesh", self.grid())
        self.register_buffer("background", torch.zeros(1, 4, 1, 1))

    @staticmethod
    def grid():
        y, x = torch.meshgrid(
            (torch.arange(48) + 0.5) / 24 - 1,
            (torch.arange(64) + 0.5) / 32 - 1,
            indexing="ij",
        )
        return torch.stack([x, y], -1).reshape(1, 1, 48, 64, 2)

    def paint(self, contents, position, size):
        # All three generated sprite latents share one spatial field, in normalized canvas coordinates.
        n = len(position)
        grid = (
            (self.mesh - position[:, :, None, None, :])
            * position.new_tensor([4.0, 3.0])
            / size[:, :, None, None, None]
        )
        sample = F.grid_sample(
            contents.flatten(0, 1),
            grid.flatten(0, 1),
            align_corners=False,
            padding_mode="border",
            mode="bilinear",
        ).view(n, 3, 4, 48, 64)
        alpha = ((1 - grid.abs().amax(-1)) / 0.16).clamp(0.0, 1.0)[:, :, None]
        field = self.background
        for j in range(3):
            field = field + (sample[:, j] - field) * alpha[:, j]
        return field

    @staticmethod
    def cross(mlp, x):
        # Use the same physical gate, up, sub-normalization and down weights as language.
        h = F.normalize(x).to(mlp.up_proj.weight.dtype)
        return F.normalize(mlp(h).float(), dim=-1) * 32

    def forward(self, mlp, language, contents, size, shift, steps=2, mode="live"):
        h = self.intent(F.normalize(language - self.center) * 32)
        q = 0.86 * self.place(self.cross(mlp, h)).tanh().reshape(-1, 3, 2)
        traversed = []
        history = []
        plans = []
        for i in range(steps + 1):
            plans.append(q)
            # A hidden camera displacement influences the sensory stream only.
            field = self.paint(contents, q + shift, size)
            history.append(field)
            if i == steps:
                break
            obs = (
                field
                if mode == "live"
                else (
                    field.roll(1, 0)
                    if mode == "shuffled"
                    else self.background.expand_as(field)
                )
            )
            features = self.glance(obs - self.background)
            write = self.reenter(torch.cat([features, q.flatten(1)], 1))
            traversed.append(write)
            delta = 0.32 * self.revise(self.cross(mlp, write)).tanh().reshape(-1, 3, 2)
            q = (q + delta).clamp(-1, 1)
        return torch.stack(plans, 1), history, traversed


def make_content(art, representations, a, b):
    shape = representations["shape"][a.flatten()]
    color = representations["color"][b.flatten()]
    return latents(art, shape, color).view(len(a), 3, 4, 16, 16)


def native_block(device="cuda"):
    # Load the precise parent's DoryMLP, without keeping the remaining 10GB resident during fitting.
    from model193 import DoryConfig
    from transformers.models.dory.modeling_dory import DoryMLP

    cfg = DoryConfig.from_pretrained(str(PARENT.resolve()), local_files_only=True)
    with torch.device("meta"):
        mlp = DoryMLP(cfg)
    with safe_open(PARENT / "model.safetensors", framework="pt") as f:
        pref = "backbone.layers.39.mixer."
        state = {
            k[len(pref) :].replace("g_proj.", "gate_proj."): f.get_tensor(k).to(
                device=device, dtype=torch.float16
            )
            for k in f.keys()
            if k.startswith(pref)
        }
    mlp.load_state_dict(state, assign=True)
    return mlp.eval().requires_grad_(False)


def get_network(weights):
    net = Inner(weights["center"])
    net.load_state_dict(weights)
    return net.to(weights["center"].device).eval().requires_grad_(False)
