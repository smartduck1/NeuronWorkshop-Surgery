"""Queue token arrivals and test interruption in a running cognitive loop."""

from __future__ import annotations

import dataclasses


from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


from .wsp_motherboard import WSPMotherboard


@dataclasses.dataclass
class UserTokenPacket:
    """One live token/text packet exchanged on `USER_IN` or `USER_OUT` while the loop keeps running."""

    direction: str
    tick: int
    world_sec: float
    pulse_steps: float
    text: str
    token_ids: List[int] = dataclasses.field(default_factory=list)
    tag: str = "comment"


class ContinuousCognitiveLoop:
    """Full-duplex continuous inner-loop runtime orchestrating all engines inside `WSPMotherboard`
    with live `USER_IN` prompt/token injection and live `USER_OUT` speech token emission.
    """

    def __init__(
        self,
        mb: WSPMotherboard,
        tokenizer: Any = None,
        on_user_out: Optional[Callable[[UserTokenPacket], None]] = None,
    ):
        self.mb = mb
        self.tok = tokenizer
        self.on_user_out = on_user_out
        self.user_in_queue: List[UserTokenPacket] = []
        self.user_out_stream: List[UserTokenPacket] = []
        self.kv_token_buffer: List[int] = []
        self.event_log: List[Dict[str, Any]] = []
        self.tick_idx: int = 0
        self.running: bool = False
        self.last_h: Optional[torch.Tensor] = None

    def _encode_text(self, text: str) -> List[int]:
        if self.tok is not None:
            return [int(i) for i in self.tok.encode(text, add_special_tokens=False)]
        return [int(b) for b in text.encode("utf-8")]

    def _decode_tokens(self, ids: Sequence[int]) -> str:
        if self.tok is not None:
            return self.tok.decode(list(ids), skip_special_tokens=True)
        return bytes((i % 256 for i in ids)).decode("utf-8", errors="replace")

    def push_user_input(self, text: str, tag: str = "prompt") -> UserTokenPacket:
        """LIVE USER INPUT: Inject a prompt, course-correction, or interrupt WHILE the loop is running!
        Also resets Dual-Clock inter-turn gap to 0.0 (live user presence) and appends tokens to KV buffer.
        """
        tok_ids = self._encode_text(text)
        pkt = UserTokenPacket(
            direction="USER_IN",
            tick=self.tick_idx,
            world_sec=round(self.mb.dual_time.world_elapsed_sec, 3),
            pulse_steps=round(self.mb.dual_time.pulse_steps, 1),
            text=text,
            token_ids=tok_ids,
            tag=tag,
        )
        self.user_in_queue.append(pkt)
        self.kv_token_buffer.extend(tok_ids)
        kind = "USER_STOP" if tag == "stop" else "USER_PROMPT"
        self.mb.computer_use.push_live_interrupt(
            kind, payload={"text": text, "n_tokens": len(tok_ids)}, kv_text=text
        )
        self.event_log.append(
            {
                "tick": self.tick_idx,
                "event": "USER_IN",
                "tag": tag,
                "text": text,
                "n_tokens": len(tok_ids),
            }
        )
        return pkt

    def emit_user_output(self, text: str, tag: str = "comment") -> UserTokenPacket:
        """LIVE USER OUTPUT: Emit spoken text tokens directly to the user WITHOUT ending the loop!"""
        tok_ids = self._encode_text(text)
        decoded = self._decode_tokens(tok_ids)
        pkt = UserTokenPacket(
            direction="USER_OUT",
            tick=self.tick_idx,
            world_sec=round(self.mb.dual_time.world_elapsed_sec, 3),
            pulse_steps=round(self.mb.dual_time.pulse_steps, 1),
            text=decoded,
            token_ids=tok_ids,
            tag=tag,
        )
        self.user_out_stream.append(pkt)
        self.kv_token_buffer.extend(tok_ids)
        self.event_log.append(
            {
                "tick": self.tick_idx,
                "event": "USER_OUT",
                "tag": tag,
                "text": decoded,
                "n_tokens": len(tok_ids),
            }
        )
        if self.on_user_out is not None:
            self.on_user_out(pkt)
        return pkt

    @torch.no_grad()
    def inject_user_tokens_into_hidden(
        self, h: torch.Tensor, pkt: UserTokenPacket, scale: float = 0.04
    ) -> torch.Tensor:
        """Project a live `USER_IN` token packet into `h` via the private orthogonal `Q_io` bus
        (bounded, norm-safe, zero collision with `Q_bus` or `Q_time`) so the running loop feels
        the new user input immediately on the very next pass!
        """
        io_dim = self.mb.computer_use.IO_DIM
        sig = torch.zeros(io_dim, device=h.device, dtype=torch.float32)
        for tid in pkt.token_ids[:32]:
            sig[tid % io_dim] += 1.0
        n = float(sig.norm().item())
        if n > 1e-08:
            sig = sig / n
        delta = torch.mv(self.mb.computer_use.Q_io.to(h.device), sig) * scale
        h_out = h.clone()
        h_out[:, -1, :] = h_out[:, -1, :] + delta.to(h.dtype)
        return h_out

    @torch.no_grad()
    def step_loop_tick(
        self,
        h_state: torch.Tensor,
        loop_step_fn: Callable[[torch.Tensor], torch.Tensor],
        dt_world_sec: float = 0.05,
        d_pulse_steps: float = 1.0,
        budget_frac: float = 0.5,
        damp_alpha: float = 0.35,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Execute ONE continuous tick of the living loop:
        1. Advance Dual-Clock (Pulse Time + World Time + Thought Speed)
        2. Consume any live `USER_IN` prompts/interrupts into `h_state` via `Q_io`
        3. Run one damped, norm-guarded inner-loop pass through `loop_step_fn`
        4. Observe pass agreement via `MetacogLoopController`
        5. Return updated `h_state` + tick telemetry (WITHOUT ending the loop!)
        """
        new_prompts: List[UserTokenPacket] = []
        stop_requested = False
        while self.user_in_queue:
            pkt = self.user_in_queue.pop(0)
            new_prompts.append(pkt)
            if pkt.tag == "stop":
                stop_requested = True
            else:
                h_state = self.inject_user_tokens_into_hidden(h_state, pkt)
        gap_now = 0.0 if new_prompts else None
        dt_st = self.mb.dual_time.advance_time(
            dt_world_sec=dt_world_sec,
            d_pulse_steps=d_pulse_steps,
            budget_frac=budget_frac,
            dt_gap_sec=gap_now,
            decay_memory=True,
        )
        h_next = loop_step_fn(h_state)
        if self.tick_idx >= 3:
            h_state = (1.0 - damp_alpha) * h_state + damp_alpha * h_next
        else:
            h_state = h_next
        h_norm = float(h_state[:, -1, :].float().norm().item())
        if h_norm > 500.0:
            h_state = h_state * (500.0 / h_norm)
            h_norm = 500.0
        mc = self.mb.metacog.observe_pass(
            h_state[0, -1, :],
            uncertainty=0.25,
            budget_frac=budget_frac,
            slow_stall=dt_st["g_slow_stall"],
        )
        self.last_h = h_state
        self.tick_idx += 1
        return (
            h_state,
            {
                "tick": self.tick_idx - 1,
                "new_user_inputs": [p.text for p in new_prompts],
                "stop_requested": stop_requested,
                "speed_mode": dt_st["speed_mode"],
                "thought_speed_hz": dt_st["thought_speed_hz"],
                "h_norm": round(h_norm, 2),
                "metacog_action": mc["action"],
            },
        )
