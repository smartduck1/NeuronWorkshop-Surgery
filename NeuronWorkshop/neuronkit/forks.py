"""Keep and selectively reinstate one alternative under further learned changes.

This is a recurrent neural operation. Two matrices advance under the same
motion weights, one without the most recent tentative action. A learned
signal can reinstate that alternative without trying to invert a singular
map. No command text, positions, labels or end-of-sentence signal enter
the forward pass. A session has one pending alternative per example.
"""

from __future__ import annotations
import math

import torch
from torch import nn
from .bilateral import Transition
from .chord import Chord, Linked
from .inner_vision import _band
from .object_store import require


def _validate_selection(channels, k):
    require(
        type(channels) in (tuple, list)
        and channels
        and all(type(i) is int and 0 <= i < k for i in channels)
        and len(set(channels)) == len(channels),
        "need distinct tentative action indexes",
    )


class Fork(nn.Module):
    """One-step rescission carried forward across many other transitions.

    In binary use, the latest tentative action replaces the previous
    alternative. Non-tentative changes affect both. A full incoming
    observation supersedes both at once. When a new tentative action
    coincides with a review, the new action takes priority. Fractional
    signals interpolate and are not an exact undo. A rescission is
    possible only for pending actions on a previously observed frame.

    Both arms use the same learned matrices. No trajectory is stored in
    persistent model parameters. Pass the opaque state to the next chunk
    only for the same session, weights and batch order.
    """

    def __init__(self, cell, channels):
        super().__init__()
        require(isinstance(cell, Transition) and not cell.training, "need an evaluation transition")
        _validate_selection(channels, len(cell.left))
        mask = cell.left.new_zeros(len(cell.left))
        mask[list(channels)] = 1.0
        self.register_buffer("tentative", mask)
        self.cell = cell
        self.alternative = nn.Identity()
        # This read port allows isolated interchange of the retrieved
        # state without mutating the stored alternative on every step.
        self.retrieved = nn.Identity()
        self.review = nn.Identity()
        self.accepted = nn.Identity()
        self.eval()

    def forward(self, supply, enter, actions, review, *, prior=None, max_bytes=256 * 1024**2):
        """Return chosen states, applied reviews and the final continuation.

        Supply has shape [N,T,P,Q], actions [N,T,K], enter and review
        [N,T,1]. Controls saturate to [0,1]. Continuation consists of a
        flattened active state, presence, flattened alternative, and its
        availability. Use only trusted finite tensors and fresh caches.
        """
        cell = self.cell
        mask = self.tentative
        require(
            all(
                isinstance(v, torch.Tensor) and v.device == mask.device and v.dtype == mask.dtype
                for v in (supply, enter, actions, review, cell.left, cell.right)
            )
            and mask.dtype in (torch.float32, torch.float64)
            and supply.ndim == 4
            and min(supply.shape) > 0
            and enter.shape == review.shape == (*supply.shape[:2], 1)
            and supply.shape[2:] == (cell.left.size(1), cell.right.size(1))
            and actions.shape == (*supply.shape[:2], len(mask))
            and type(max_bytes) is int,
            "invalid revision trajectory",
        )
        n, t, p, q = supply.shape
        size = p * q
        k = len(mask)
        # Bound major forward intermediates, excluding autograd, hooks and backend scratch.
        work = (
            supply.element_size()
            * n
            * (size * (2 * t + 24 + 12 * k) + 8 * t * (k + 1) + 2 * k * (p * p + q * q))
        )
        require(max_bytes >= work, "revision workspace exceeds budget")
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.device == mask.device
                and prior.dtype == mask.dtype
                and prior.shape == (n, 1, 2 * (size + 1))
            ),
            "wrong revision continuation",
        )
        with torch.autocast(mask.device.type, enabled=False):
            if prior is None:
                h = supply.new_zeros(n, p, q)
                backup = torch.zeros_like(h)
                presence = enter.new_zeros(n, 1)
                pending = torch.zeros_like(presence)
            else:
                h, presence, backup, pending = prior[:, 0].split((size, 1, size, 1), dim=-1)
                h = h.reshape(n, p, q)
                backup = backup.reshape(n, p, q)
            observations = enter.clamp(0.0, 1.0)
            weights = cell.events(actions).clamp(0.0, 1.0)
            proposals = (weights * mask).amax(-1, keepdim=True)
            shared = weights * (1.0 - mask)
            request = self.review(review).clamp(0.0, 1.0)
            chosen = []
            applied = []
            for i in range(t):
                replace = proposals[:, i]
                arrive = observations[:, i]
                alt = torch.lerp(backup, h, replace[..., None])
                states = torch.cat((h, alt))
                rate = torch.cat((weights[:, i], shared[:, i]))
                active, shadow = cell.advance(states, rate).chunk(2, 0)
                shadow = self.alternative(shadow)
                old = pending * (1.0 - replace)
                undo = request[:, i] * old * (1.0 - arrive)
                keep = old * (1.0 - request[:, i]) + presence * replace
                pending = keep * (1.0 - arrive)
                presence = torch.lerp(presence, torch.ones_like(presence), arrive)
                # Replacement affects both futures. Suppress a review on a fresh image.
                h = torch.lerp(
                    torch.lerp(active, self.retrieved(shadow), undo[..., None]),
                    supply[:, i],
                    arrive[..., None],
                )
                backup = torch.lerp(shadow, supply[:, i], arrive[..., None])
                applied.append(undo)
                chosen.append(h)
            seq = cell.states(torch.stack(chosen, dim=1))
            last = torch.cat((seq[:, -1].flatten(1), presence, backup.flatten(1), pending), -1)[
                :, None
            ]
            return seq, self.accepted(torch.stack(applied, dim=1)), last

    @property
    def events(self):
        return self.cell.events

    @property
    def states(self):
        return self.cell.states

    @property
    def left(self):
        return self.cell.left

    @property
    def right(self):
        return self.cell.right


class Revising(Linked):
    """A learned review signal can bring back a lost sensory feature.

    The second coincidence detector reads the same internal stream as
    the motion detector and returns one channel. Signals only at the
    accepted review steps cause an additional outward neural write.
    This path can be inspected with hooks on motion.alternative,
    motion.review, motion.accepted and motion.states. Patch review
    before the recurrence to disable the actual revision.
    """

    def __init__(
        self,
        camera,
        motion,
        projection,
        detector,
        pilot,
        limits,
        reviewer,
        channels,
        *,
        scale=1.0,
        skip_idle=False,
    ):
        super().__init__(
            camera, motion, projection, detector, pilot, limits, scale=scale, skip_idle=skip_idle
        )
        require(
            isinstance(reviewer, Chord)
            and len(reviewer.actions) == 1
            and reviewer is not detector
            and reviewer.keys.device == pilot.device
            and reviewer.keys.size(1) == detector.keys.size(1),
            "need a separate one-channel reviewer",
        )
        self.motion = Fork(self.motion, channels)
        self.reviewer = reviewer
        self.eval()

    @property
    def continuation(self):
        return 2 * (math.prod(self.shape) + 1) + self.detector.width + self.reviewer.width

    def forward(self, embedding, control, neurons, *, prior=None, max_bytes=256 * 1024**2):
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.ndim == 3
                and t.numel()
                and t.is_floating_point()
                and t.device == self.pilot.device
                and t.shape[:2] == embedding.shape[:2]
                for t in (embedding, control, neurons)
            )
            and embedding.size(-1) == self.width
            and type(max_bytes) is int
            and max_bytes > 0,
            "unaligned revision inputs",
        )
        n, t = embedding.shape[:2]
        size = math.prod(self.shape)
        body = 2 * (size + 1)
        require(
            prior is None
            or (
                isinstance(prior, torch.Tensor)
                and prior.shape == (n, 1, self.continuation)
                and prior.device == embedding.device
                and prior.dtype == torch.float32
            ),
            "invalid revision continuation",
        )
        if prior is None:
            start = motion_memory = review_memory = None
        else:
            start, motion_memory, review_memory = prior.split(
                (body, self.detector.width, self.reviewer.width), dim=-1
            )
        with torch.autocast(embedding.device.type, enabled=False):
            incoming = self.enter(_band(self.evidence(embedding), self.limits[:2]))
            fires, memory = self.detector(control, prior=motion_memory)
            review, backlog = self.reviewer(control, prior=review_memory)
            previous = (
                incoming.new_zeros(n, 1, 1) if start is None else start[:, :, size : size + 1]
            )
            if self.skip_idle and not bool((incoming != 0.0).any() | (previous != 0.0).any()):
                return neurons, torch.cat((incoming.new_zeros(n, 1, body), memory, backlog), -1)
            confidence = 1.0 - (1.0 - incoming).cumprod(1) * (1.0 - previous)
            activity = self.drives(fires)
            fresh = embedding[..., :size].float().reshape(n, t, *self.shape) / self.scale
            states, applied, current = self.motion(
                fresh, incoming, activity, review, prior=start, max_bytes=max_bytes
            )
            proposal = self.projection(states)
            require(
                isinstance(proposal, torch.Tensor)
                and proposal.shape == neurons.shape
                and proposal.dtype == torch.float32
                and proposal.device == neurons.device,
                "unmatched revision readout",
            )
            event = torch.maximum(activity.amax(-1, keepdim=True), applied)
            use = self.transmitted(torch.maximum(incoming, event * confidence) * self.limits[4])
            z = torch.lerp(neurons.float(), proposal, use).to(neurons.dtype)
            out = torch.where(use == 0.0, neurons, z)
            return out, torch.cat((current, memory, backlog), -1)
