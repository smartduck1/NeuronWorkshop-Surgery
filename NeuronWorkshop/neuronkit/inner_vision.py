"""Write anticipated sensory states into existing gated neurons.

A learned camera supplies the first residual. A constant pilot identifies
the sensor channel and carries no command, class, location or timing cue.
Later *host* activity drives orthogonal changes to the latent sensory map.
A learned projection of that map writes through the host's own neurons.
Use the inverse camera only for measurement. No answer scores are inputs.

Calibrate the pilot against all embeddings and other input modalities.
This is an experiment with trusted inputs, not an authentication scheme.
A matching pilot in untrusted embeddings can inject a sensory signal.
"""

from __future__ import annotations
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import math
import torch
from torch import nn
from torch.nn import functional as F

from .optic import Lens
from .bilateral import Transition
from .conduit import cache_before, cache_after, Sessions, Memory
from .scan import State
from .object_store import require
from .stateflow import _tensor
from .systems import finite


def _band(value, bounds):
    return ((value - bounds[0]) / (bounds[1] - bounds[0])).clamp(0.0, 1.0)


class Forecast(nn.Module):
    """Causal visual recurrence in a host decoder.

    limits stores lower and upper pilot similarity, event evidence and
    final blend amount, in order. Matching uses the raw sensor vector
    before input normalization. scale is a positive optical gain.
    Projection maps [...,sites,channels] to [...,neurons]. Keep all
    weights in fp32. Input activations may be half or bfloat16.
    """

    def __init__(
        self, camera, motion, projection, keys, pilot, limits, *, scale=1.0, skip_idle=False
    ):
        super().__init__()
        require(
            isinstance(camera, Lens)
            and isinstance(motion, Transition)
            and isinstance(projection, nn.Module)
            and _tensor(keys, 2)
            and _tensor(pilot, 1)
            and _tensor(limits, 1)
            and len(limits) == 5
            and pilot.norm() > 0
            and len(keys) == len(motion.left)
            and len(camera.kernel) == motion.right.size(1)
            and type(skip_idle) is bool
            and type(scale) in (float, int)
            and math.isfinite(scale)
            and scale > 0,
            "incompatible sensor and host",
        )
        self.camera = camera
        self.motion = motion
        self.projection = projection
        for k, w in [
            ("keys", keys),
            ("pilot", pilot),
            ("limits", limits),
            ("scale", pilot.new_tensor([scale], dtype=torch.float32)),
        ]:
            self.register_buffer(k, w.detach().clone().float().contiguous())
        require(
            all(
                p.device == pilot.device and p.dtype == torch.float32 and finite(p)
                for p in (*self.buffers(), *self.parameters())
            ),
            "expected finite float32 modules on one device",
        )
        a, b, c, d, e = self.limits.tolist()
        require(
            0 < a < b <= 1
            and c >= 0
            and c < d
            and 0 <= e <= 1
            and self.scale > 0
            and self.pilot.norm() > 0
            and finite(self.pilot.norm()),
            "unrepresentable coupling",
        )
        self.skip_idle = skip_idle
        self.shape = (motion.left.size(1), motion.right.size(1))
        self.width = math.prod(self.shape) + len(self.pilot)
        self.enter = nn.Identity()
        self.drives = nn.Identity()
        self.transmitted = nn.Identity()
        self.eval()

    def encode(self, frames):
        signal = self.camera(frames)
        require(signal.shape[1:] == self.shape, "wrong number of sensory sites")
        return torch.cat([signal.flatten(1) * self.scale, self.pilot.expand(len(signal), -1)], 1)

    def evidence(self, x):
        require(
            isinstance(x, torch.Tensor)
            and x.is_floating_point()
            and x.ndim >= 2
            and x.numel()
            and x.size(-1) == self.width
            and x.device == self.pilot.device
            and self.pilot.dtype == torch.float32,
            "unrecognized embedding geometry",
        )
        with torch.autocast(x.device.type, enabled=False):
            v = x[..., -len(self.pilot) :].float()
            # Penalize a pilot with the wrong amplitude, including tiny tails.
            return 1.0 - (v - self.pilot).norm(dim=-1, keepdim=True) / self.pilot.norm()

    def forward(self, embedding, control, neurons, *, prior=None, max_bytes=256 * 1024**2):
        """Input tensors [B,T,D]. Supply raw embeddings and full hidden streams.

        Return modified neuron activations and opaque continuation [B,1,S].
        Use separate continuations for independent examples. The recurrence
        reads incoming signals causally. The presence latch is monotonic
        within a session. Start a new sequence to clear prior visual input.
        """
        require(
            all(
                isinstance(v, torch.Tensor)
                and v.ndim == 3
                and v.numel()
                and v.is_floating_point()
                and v.shape[:2] == embedding.shape[:2]
                and v.device == self.pilot.device
                for v in (embedding, control, neurons)
            )
            and self.width == embedding.size(-1)
            and self.keys.size(-1) == control.size(-1)
            and type(max_bytes) is int
            and max_bytes > 0,
            "unaligned host states",
        )
        n, t = embedding.shape[:2]
        size = math.prod(self.shape)
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.shape == (n, 1, size + 1)
                and prior.device == embedding.device
                and prior.dtype == torch.float32
            ),
            "mismatched continuation",
        )
        with torch.autocast(embedding.device.type, enabled=False):
            incoming = self.enter(_band(self.evidence(embedding), self.limits[:2]))
            if prior is None:
                initial = None
                previous = incoming.new_zeros(n, 1, 1)
            else:
                initial = prior[:, 0, :size].reshape(n, *self.shape)
                previous = prior[:, :, size:]
            if self.skip_idle and not bool((incoming != 0.0).any() | (previous != 0.0).any()):
                return neurons, incoming.new_zeros(n, 1, size + 1)
            confidence = 1.0 - (1.0 - incoming).cumprod(1) * (1.0 - previous)
            fires = self.drives(_band(F.linear(control.float(), self.keys), self.limits[2:4]))
            fresh = embedding[..., :size].float().reshape(n, t, *self.shape) / self.scale
            history = self.motion(fresh, incoming, fires, initial=initial, max_bytes=max_bytes)
            proposal = self.projection(history)
            require(
                isinstance(proposal, torch.Tensor)
                and proposal.shape == neurons.shape
                and proposal.dtype == torch.float32
                and proposal.device == neurons.device,
                "unmatched neural response",
            )
            use = self.transmitted(
                torch.maximum(incoming, fires.amax(-1, keepdim=True) * confidence) * self.limits[4]
            )
            z = torch.lerp(neurons.float(), proposal, use)
            out = torch.where(use == 0.0, neurons, z.to(neurons.dtype))
            end = torch.cat([history[:, -1:].flatten(2), confidence[:, -1:]], 2)
            return out, end


@contextmanager
def connect(
    root, first, controller, neurons, unit, *, binding, before=cache_before, after=cache_after
):
    """Use the input to first, then outputs of controller and neurons.

    Install on three distinct eval nodes called exactly once per decoder
    chunk. Use a plain identity tap or activation module as neurons. The
    context registers the entire unit on that node. Run one exclusive
    session, reorder every cache on branch changes and discard caches
    immediately on errors or when changing weights.
    """
    nodes = [first, controller, neurons]
    require(
        isinstance(root, nn.Module)
        and isinstance(unit, Forecast)
        and type(binding) is str
        and binding
        and callable(before)
        and callable(after)
        and len(set(nodes)) == 3
        and set(nodes) <= set(root.modules())
        and root not in nodes
        and not isinstance(neurons, (nn.Sequential, nn.ModuleList, nn.ModuleDict))
        and not hasattr(neurons, "visual_path")
        and not set(root.modules()).intersection(unit.modules())
        and all(not m.training for m in (*root.modules(), *unit.modules())),
        "need distinct, isolated eval nodes",
    )
    sessions = Sessions()
    active = ContextVar("visual_path", default=None)

    def begin(m, args, kw):
        require(active.get() is None, "nested decoder")
        cache = before(args, kw)
        prev = sessions.current(cache)
        if prev is not None:
            require(prev.trace.binding == binding, "wrong visual continuation")
        active.set(dict(cache=cache, prev=prev))

    def record(m, args):
        slot = active.get()
        require(
            slot is not None
            and "embedding" not in slot
            and "control" not in slot
            and "result" not in slot
            and len(args) >= 1,
            "missed or repeated first residual",
        )
        slot["embedding"] = args[0]

    def observe(m, args, x):
        slot = active.get()
        require(
            slot is not None and "embedding" in slot and "control" not in slot,
            "missing sensor or repeated controller",
        )
        slot["control"] = x

    def emit(m, args, x):
        slot = active.get()
        require(
            slot is not None and "control" in slot and "result" not in slot,
            "missing controller or repeated neuron response",
        )
        prev = slot["prev"]
        result, end = unit(
            slot.pop("embedding"),
            slot.pop("control"),
            x,
            prior=None if prev is None else prev.level,
        )
        slot["result"] = (x.size(1), end)
        return result

    def finish(m, args, result):
        slot = active.get()
        active.set(None)
        if result is None:
            return
        require(slot is not None and "result" in slot, "incomplete visual path")
        cache = after(result)
        if cache is None:
            cache = slot["cache"]
        if cache is None:
            return
        require(slot["cache"] is None or cache is slot["cache"], "cache identity changed")
        n, v = slot["result"]
        if slot["prev"] is not None:
            n += slot["prev"].trace.length
        y = v.detach().clone()
        state = State(binding, n, (("lag", 1, (y.size(2),)),), (y,))
        sessions.commit(cache, Memory(state, y))

    neurons.add_module("visual_path", unit)
    try:
        with ExitStack() as stack:
            stack.enter_context(root.register_forward_pre_hook(begin, with_kwargs=True))
            stack.enter_context(root.register_forward_hook(finish, always_call=True))
            stack.enter_context(first.register_forward_pre_hook(record))
            stack.enter_context(controller.register_forward_hook(observe))
            stack.enter_context(neurons.register_forward_hook(emit))
            yield sessions
    finally:
        active.set(None)
        sessions.clear()
        del neurons.visual_path
