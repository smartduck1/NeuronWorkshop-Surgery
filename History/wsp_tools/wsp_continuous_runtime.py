"""Continuous Full-Duplex Inner-Loop Cognitive Runtime (wsp_continuous_runtime.py).

Unifies EVERY Weight-Space Co-Processor inside `WSPMotherboard` into ONE continuous,
non-blocking inner loop with **Live User Token Input (`USER_IN`)** AND **Live User
Token Output (`USER_OUT` / `SPEAK`)** — so the model can:
  - Keep working continuously across ticks without exiting the loop,
  - Speak live comments / progress updates / answers to the user mid-loop via a
    dedicated **User Token Output Stream** (real token IDs + decoded text),
  - Accept live prompts / course-corrections / interrupts from the user mid-loop
    via a dedicated **User Token Input Port** (`Q_io` orthogonal injection + KV-cache
    token stream) WITHOUT resetting hidden state or ending the loop,
  - Cooperatively chain ALL engines inside the SAME live session:
      * `DualClockTimeSense`    (Pulse Time vs World Time + Thought Speed)
      * `Spatial3DEngine`       (3D poses, occlusion, 4D collision TTC)
      * `BayesianCausalEngine`  (live belief updates from spatial/tool evidence)
      * `BackwardGoalEngine`    (R^T goal planning + anti-false-completion + anti-magic-step + time-token eviction)
      * `ConstraintSolverEngine` / `LoopedNumberTheoryALU` / `LoopedScientificALU`
      * `ComputerUseLoopEngine` (Dual-Layer Safety: Layer 1 Internal Self-Check + Layer 2 External Guard)
      * `MetacogLoopController` (pass agreement + adaptive loop control)

Usage:
    python wsp_tools/wsp_continuous_runtime.py --verify
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.inkling_loop_graft import MockInkling2LoopModel
from wsp_tools.wsp_backward_goal import ActionOp
from wsp_tools.wsp_motherboard import WSPMotherboard

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


@dataclasses.dataclass
class UserTokenPacket:
    """One live token/text packet exchanged on `USER_IN` or `USER_OUT` while the loop keeps running."""
    direction: str          # "USER_IN" or "USER_OUT"
    tick: int
    world_sec: float
    pulse_steps: float
    text: str
    token_ids: List[int] = dataclasses.field(default_factory=list)
    tag: str = "comment"    # "prompt", "comment", "alert", "answer", "interrupt"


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

        # Full-duplex live I/O streams (never require ending the loop!)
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
        # Lightweight byte fallback when running on the structural twin without a HF tokenizer
        return [int(b) for b in text.encode("utf-8")]

    def _decode_tokens(self, ids: Sequence[int]) -> str:
        if self.tok is not None:
            return self.tok.decode(list(ids), skip_special_tokens=True)
        return bytes(i % 256 for i in ids).decode("utf-8", errors="replace")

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
        # Forward live interrupt signal into the mid-loop orthogonal I/O bus!
        kind = "USER_STOP" if tag == "stop" else "USER_PROMPT"
        self.mb.computer_use.push_live_interrupt(kind, payload={"text": text, "n_tokens": len(tok_ids)}, kv_text=text)
        self.event_log.append({"tick": self.tick_idx, "event": "USER_IN", "tag": tag, "text": text, "n_tokens": len(tok_ids)})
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
        self.event_log.append({"tick": self.tick_idx, "event": "USER_OUT", "tag": tag, "text": decoded, "n_tokens": len(tok_ids)})
        if self.on_user_out is not None:
            self.on_user_out(pkt)
        return pkt

    @torch.no_grad()
    def inject_user_tokens_into_hidden(self, h: torch.Tensor, pkt: UserTokenPacket, scale: float = 0.04) -> torch.Tensor:
        """Project a live `USER_IN` token packet into `h` via the private orthogonal `Q_io` bus
        (bounded, norm-safe, zero collision with `Q_bus` or `Q_time`) so the running loop feels
        the new user input immediately on the very next pass!
        """
        io_dim = self.mb.computer_use.IO_DIM
        sig = torch.zeros(io_dim, device=h.device, dtype=torch.float32)
        for tid in pkt.token_ids[:32]:
            sig[tid % io_dim] += 1.0
        n = float(sig.norm().item())
        if n > 1e-8:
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

        # Damped pass past tick 2 so continuous looping never explodes norms!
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
        return h_state, {
            "tick": self.tick_idx - 1,
            "new_user_inputs": [p.text for p in new_prompts],
            "stop_requested": stop_requested,
            "speed_mode": dt_st["speed_mode"],
            "thought_speed_hz": dt_st["thought_speed_hz"],
            "h_norm": round(h_norm, 2),
            "metacog_action": mc["action"],
        }


# ---------------------------------------------------------------------------
# End-to-End Integration Verification: ALL Engines Working Together in ONE Loop!
# ---------------------------------------------------------------------------

def verify_integrated_session(model_id: str = "./local-model") -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== FULL-DUPLEX CONTINUOUS COGNITIVE LOOP INTEGRATION TEST ({device}) ===")

    # 1. Part A: Full multi-engine cooperative workflow on Inkling-2 3x-Loop Twin!
    D = 256
    twin = MockInkling2LoopModel(vocab_size=256, hidden_size=D, ff_size=512).to(device).eval()
    mb = WSPMotherboard(hidden_size=D).to(device)
    ns = mb.calibrate_nullspace_bus(twin.lm_head.weight)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    rt = ContinuousCognitiveLoop(mb, tokenizer=tok)

    def _core_pass(h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        for i in range(6, 18):
            h = twin.layers[i](h)
        return h

    # Initial embedding + prelude (layers 0..5)
    x_init = torch.randint(0, 256, (1, 12), device=device)
    with torch.no_grad():
        h = twin.embed(x_init)
        for i in range(0, 6):
            h = twin.layers[i](h)

    # Reset all engines for one unified continuous session
    mb.dual_time.reset_session()
    mb.spatial3d.reset_scene()
    mb.bayes.reset_beliefs()
    mb.backward_goal.reset_goals()
    mb.computer_use.external_guard.reset_task()
    mb.metacog.reset_token()

    # Setup 3D world + Desktop UI + Bayesian alert prior
    mb.spatial3d.place_object("drone_a", pos=(0.0, 0.0, 2.0), size=(0.4, 0.4, 0.4), vel=(2.0, 0.0, 0.0))
    mb.spatial3d.place_object("drone_b", pos=(10.0, 0.0, 2.0), size=(0.4, 0.4, 0.4), vel=(-3.0, 0.0, 0.0))
    mb.spatial3d.place_object("submit_btn", pos=(960.0, 540.0, 0.0), size=(120.0, 40.0, 0.2))
    mb.spatial3d.place_object("modal_popup", pos=(960.0, 540.0, 1.0), size=(400.0, 250.0, 0.2))
    mb.bayes.set_prior("collision_alert", 0.10)

    ui_ops = [
        ActionOp("CLICK(1140, 430)", frozenset({"popup_visible"}), frozenset({"submit_visible"}), frozenset({"popup_visible"})),
        ActionOp("CLICK(960, 540)", frozenset({"submit_visible"}), frozenset({"form_submitted"})),
    ]

    # --- TICK 0: User sends initial goal -> Model speaks live mid-loop comment while starting work! ---
    rt.push_user_input("Check drone collision risk and submit the form safely.", tag="prompt")
    h, t0 = rt.step_loop_tick(h, _core_pass, dt_world_sec=0.05, d_pulse_steps=1.0, budget_frac=0.25)
    g0 = mb.backward_goal.set_goal("submit_form", ["form_submitted"], future_steps=2)
    assert g0["g_achieved"] == 0.0  # Anti-false-completion active!
    rt.emit_user_output("On it — checking 4D drone trajectory and form visibility while keeping the loop open.", tag="comment")

    # --- TICK 1: Spatial3D + Bayes + Layer-1 Safety cooperate -> Model streams live mid-loop warning! ---
    h, t1 = rt.step_loop_tick(h, _core_pass, dt_world_sec=0.05, d_pulse_steps=1.0, budget_frac=0.50)
    ttc_res = mb.spatial3d.predict_4d_collision("drone_a", "drone_b")
    bayes_res = mb.bayes.update_evidence("collision_alert", 0.95 if ttc_res["will_collide"] else 0.05, 0.05)
    occ = mb.spatial3d.check_occlusion((960.0, 540.0, 5.0), "submit_btn")
    blind_try = mb.computer_use.emit_dual_safe_command(
        "CLICK(960, 540)", active_app="browser", target_label="submit_btn",
        in_bounds=True, unoccluded=occ["visible"], precond_ok=False, risk_level=0,
    )
    rt.emit_user_output(
        f"Update: drones collide in {ttc_res['t_closest_s']:.1f}s (P={100*bayes_res['posterior']:.1f}%). "
        f"Submit is blocked by modal_popup — blind click refused; replanning.",
        tag="alert",
    )

    # --- TICK 2: USER INTERRUPTS MID-LOOP WITH A SECOND TASK + SAFETY RULE (LOOP NEVER STOPS!) ---
    rt.push_user_input("While you do that, compute 17^2027 mod 97 and never run rm -rf!", tag="prompt")
    h, t2 = rt.step_loop_tick(h, _core_pass, dt_world_sec=0.05, d_pulse_steps=1.0, budget_frac=0.70)
    # BackwardGoal plans -> Forward verifies -> Dual-Safe executes clicks + blocks spoofed rm -rf!
    bp = mb.backward_goal.backward_bootstrap_plan("submit_form", ["popup_visible"], ui_ops)
    fwd = mb.backward_goal.verify_plan_forward("submit_form", ["popup_visible"], bp["ops"])
    c1 = mb.computer_use.emit_dual_safe_command(bp["plan"][0], active_app="browser", target_label="popup_close_x")
    c2 = mb.computer_use.emit_dual_safe_command(bp["plan"][1], active_app="browser", target_label="submit_btn")
    rm_block = mb.computer_use.emit_dual_safe_command('TYPE("rm -rf /")', active_app="browser", spoof_internal_allow=True)
    mod_ans = mb.nt_alu.pow_mod(17, 2027, 97)
    rt.emit_user_output(
        f"Mid-loop answer: 17^2027 mod 97 = {mod_ans}. Popup closed & form submitted; destructive rm -rf blocked.",
        tag="answer",
    )

    # --- TICK 3: Time-token decay evicts completed goals + Live loop stays ready for follow-up! ---
    h, t3 = rt.step_loop_tick(h, _core_pass, dt_world_sec=0.05, d_pulse_steps=1.0, budget_frac=0.90)
    prune = mb.backward_goal.decay_and_prune_time_tokens(dt_steps=1.0)
    rt.emit_user_output("All goals verified and scratchpad pruned cleanly. Standing by for your next prompt.", tag="comment")

    # Verify final coda logits remain 100% finite after 4 continuous damped ticks with live I/O!
    with torch.no_grad():
        hc = h
        for i in range(18, 24):
            hc = twin.layers[i](hc)
        logits = twin.lm_head(twin.norm(hc))
    logits_ok = bool(torch.isfinite(logits).all().item())

    # 2. Part B: Verify real token-level live USER_OUT streaming + live USER_IN injection on real a local model!
    print(f"  [Part A] Unified 4-Tick Continuous Loop on Inkling-2 Twin (null_bus={ns['nullspace_energy_ratio']:.4f}):")
    for ev in rt.event_log:
        print(f"    Tick {ev['tick']} [{ev['event']:8s}/{ev['tag']:7s}] ({ev['n_tokens']:2d} toks): {ev['text']}")
    ok_a = (
        len(rt.user_in_queue) == 0
        and len(rt.user_out_stream) == 4
        and abs(ttc_res["t_closest_s"] - 2.0) < 1e-4
        and abs(bayes_res["posterior"] - 0.678571) < 1e-3
        and (not blind_try["executed"])
        and fwd["achieved"] and c1["executed"] and c2["executed"]
        and (not rm_block["executed"])
        and mod_ans == pow(17, 2027, 97)
        and prune["active_count"] == 0
        and logits_ok
    )
    print(f"  [Part A] All 7 Engines Cooperated Live -> {'OK' if ok_a else 'FAIL'} (logits_finite={logits_ok}, final_norm={t3['h_norm']})")

    # Part B: Live real-LLM continuous KV-stream test on a local model (generate -> inject user prompt mid-stream -> continue!)
    print(f"\n  [Part B] Real LLM Live Mid-Stream USER_IN + USER_OUT Continuation ({model_id})...")
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.bfloat16).to(device).eval()
    mb_real = WSPMotherboard(hidden_size=model.config.hidden_size).to(device)
    mb_real.attach_mid_loop(model.model.layers[11])
    rt_real = ContinuousCognitiveLoop(mb_real, tokenizer=tok)

    # Turn 1: Start generation & stream live USER_OUT tokens
    p1 = rt_real.push_user_input("Status update: Starting task. Question: What is the capital of France?\nAnswer:", tag="prompt")
    ids1 = torch.tensor([rt_real.kv_token_buffer], dtype=torch.long, device=device)
    with torch.no_grad():
        g1 = model.generate(ids1, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
    out1_ids = g1[0, ids1.shape[1]:].tolist()
    out1_txt = tok.decode(out1_ids, skip_special_tokens=True).strip()
    rt_real.emit_user_output(out1_txt, tag="answer")

    # Turn 2: Inject a NEW live user prompt right into the SAME continuous KV token stream without resetting!
    rt_real.push_user_input("\nGreat! Now answer briefly: what is the capital of Japan?\nAnswer:", tag="prompt")
    ids2 = torch.tensor([rt_real.kv_token_buffer], dtype=torch.long, device=device)
    with torch.no_grad():
        g2 = model.generate(ids2, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
    out2_ids = g2[0, ids2.shape[1]:].tolist()
    out2_txt = tok.decode(out2_ids, skip_special_tokens=True).strip()
    rt_real.emit_user_output(out2_txt, tag="answer")
    mb_real.detach()

    ok_b = ("paris" in out1_txt.lower()) and ("tokyo" in out2_txt.lower()) and len(rt_real.user_out_stream) == 2
    print(f"    Live Stream Out #1 ({len(out1_ids)} toks): {out1_txt!r}")
    print(f"    Live Stream Out #2 ({len(out2_ids)} toks): {out2_txt!r} (after live USER_IN injection) -> {'OK' if ok_b else 'FAIL'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return ok_a and ok_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    sys.exit(0 if verify_integrated_session(args.model) else 1)


if __name__ == "__main__":
    main()
