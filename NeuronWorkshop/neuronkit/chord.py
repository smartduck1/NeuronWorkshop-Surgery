"""Act when several neural features agree across a short time window.

A detector row can participate in many actions. Bind each action to
the product of one or more channel responses, each at a calibrated
nonnegative lag. The control unit reads ordinary hidden activations,
never token IDs or test annotations. Check negation, missing arguments,
unrelated descriptions and other donors before trusting a detector.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F

from .inner_vision import Forecast
from .bilateral import Transition
from .stateflow import _tensor
from .object_store import require
from .systems import finite


class Chord(nn.Module):
    """actions[j] is a list of (evidence row, delay) pairs, all required.

    No future terms are allowed. A missing prior response is exactly zero.
    A call returns activity and a compact history of projected evidence.
    """

    def __init__(self, keys, bands, actions, *, max_elements=1048576):
        super().__init__()
        require(
            _tensor(keys, 2)
            and _tensor(bands, 2)
            and bands.shape == (len(keys), 2)
            and keys.device == bands.device
            and type(actions) in (list, tuple)
            and actions
            and type(max_elements) is int
            and max_elements > 0,
            "invalid command weights",
        )
        for k, v in (("keys", keys), ("bands", bands)):
            self.register_buffer(k, v.detach().float().contiguous().clone())
        require(
            finite(self.keys)
            and finite(self.bands)
            and (self.bands[:, 1] > self.bands[:, 0]).all()
            and finite(self.bands[:, 1] - self.bands[:, 0]),
            "indistinct thresholds or excessive projection",
        )
        for terms in actions:
            require(
                type(terms) in (list, tuple)
                and terms
                and all(
                    type(pair) in (tuple, list)
                    and len(pair) == 2
                    and all(type(v) is int for v in pair)
                    and 0 <= pair[0] < len(keys)
                    and pair[1] >= 0
                    for pair in terms
                )
                and len(set(map(tuple, terms))) == len(terms),
                "missing or duplicate evidence",
            )
        self.actions = tuple(tuple(map(tuple, u)) for u in actions)
        self.delay = max(j for terms in actions for _, j in terms)
        self.width = self.delay * len(keys)
        require(
            self.width + sum(map(len, actions)) <= max_elements, "excessive delay or associations"
        )
        self.detector = nn.Identity()
        self.triggers = nn.Identity()
        self.eval()

    def forward(self, x, *, prior=None):
        require(
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.numel()
            and x.is_floating_point()
            and x.device == self.keys.device
            and x.size(-1) == self.keys.size(1)
            and self.keys.dtype == self.bands.dtype == torch.float32,
            "invalid control stream",
        )
        n, t = x.shape[:2]
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.shape == (n, 1, self.width)
                and prior.device == x.device
                and prior.dtype == torch.float32
            ),
            "invalid previous evidence",
        )
        with torch.autocast(x.device.type, enabled=False):
            a, b = self.bands.unbind(1)
            p = self.detector(((F.linear(x.float(), self.keys) - a) / (b - a)).clamp(0.0, 1.0))
            old = (
                p.new_zeros(n, self.delay, len(a))
                if prior is None
                else prior.reshape(n, self.delay, len(a))
            )
            data = torch.cat([old, p], dim=1)
            values = []
            for terms in self.actions:
                y = 1.0
                for i, delay in terms:
                    j = self.delay - delay
                    y = y * data[:, j : j + t, i]
                values.append(y)
            out = self.triggers(torch.stack(values, dim=-1))
            return out, data[:, t:].reshape(n, 1, self.width).clone()


class Linked(Forecast):
    """Forecast with a separate recurrent coincidence detector.

    limits contains the lower and upper pilot similarity and the blend.
    Motion weights are in the order of detector actions. The opaque
    continuation also carries the most recent detector responses.
    """

    def __init__(
        self, camera, motion, projection, detector, pilot, limits, *, scale=1.0, skip_idle=False
    ):
        require(
            isinstance(detector, Chord)
            and isinstance(motion, Transition)
            and _tensor(limits, 1)
            and limits.numel() == 3
            and detector.keys.device == limits.device
            and len(detector.actions) == len(motion.left),
            "incompatible sequence controls",
        )
        eye = torch.eye(len(motion.left), device=limits.device)
        levels = torch.cat([limits[:2], limits.new_tensor([0.0, 1.0]), limits[-1:]])
        super().__init__(
            camera, motion, projection, eye, pilot, levels, scale=scale, skip_idle=skip_idle
        )
        self.detector = detector
        self.eval()

    def forward(self, embedding, control, neurons, *, prior=None, max_bytes=256 * 1024**2):
        size = math.prod(self.shape) + 1
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.ndim == 3
                and prior.size(-1) == size + self.detector.width
            ),
            "wrong visual and temporal history",
        )
        actions, state = self.detector(control, prior=None if prior is None else prior[..., size:])
        y, z = super().forward(
            embedding,
            actions,
            neurons,
            prior=None if prior is None else prior[..., :size],
            max_bytes=max_bytes,
        )
        return y, torch.cat([z, state], -1)
