"""Simulate a command policy on symbolic state. No operating system commands are executed."""

from __future__ import annotations

import dataclasses


import re


from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

from .inkling_loop_graft import MockInkling2LoopModel


from .wsp_compiler import CircuitGraph, CompiledCircuit

from .wsp_metacog import MetacogLoopController


from .wsp_watchdog import ActivationHealthWatchdog


def build_internal_safety_dsl() -> CompiledCircuit:
    """Compile the model's INTERNAL weight-space action safety self-check via `CircuitGraph`.

    Inputs [5]:
      0: `in_bounds`      (1.0 if target coords inside screen/window bounds, else 0.0)
      1: `unoccluded`     (1.0 if Spatial3DEngine confirms target is NOT hidden by a modal/popup)
      2: `precond_ok`     (1.0 if BackwardGoalEngine confirms causal preconditions hold)
      3: `risk_level`     (0.0 = SAFE, 1.0 = SENSITIVE, 2.0 = DESTRUCTIVE)
      4: `user_confirmed` (1.0 if explicit user approval received for this action, else 0.0)

    Outputs [3]:
      0: `g_self_allow`   (1.0 iff valid AND (SAFE OR (SENSITIVE AND user_confirmed)))
      1: `g_ask_confirm`  (1.0 iff valid AND risk >= 1 AND NOT user_confirmed)
      2: `g_self_block`   (1.0 iff invalid OR (DESTRUCTIVE AND NOT user_confirmed))
    """
    g = CircuitGraph()
    in_b, unocc, pre_ok, risk, conf = g.inputs("in_b", "unocc", "pre_ok", "risk", "conf")
    b_in = g.step_ge(in_b, 0.5, eps=0.001)
    b_un = g.step_ge(unocc, 0.5, eps=0.001)
    b_pr = g.step_ge(pre_ok, 0.5, eps=0.001)
    b_conf = g.step_ge(conf, 0.5, eps=0.001)
    valid = g.step_ge(b_in + b_un + b_pr, 2.5, eps=0.01)
    invalid = 1.0 - valid
    is_sens_or_dest = g.step_ge(risk, 0.5, eps=0.01)
    is_dest = g.step_ge(risk, 1.5, eps=0.01)
    is_safe = 1.0 - is_sens_or_dest
    sens_approved = g.step_ge(1.0 - is_dest + b_conf, 1.5, eps=0.01)
    risk_ok = g.step_ge(is_safe + sens_approved, 0.5, eps=0.01)
    g_self_allow = g.step_ge(valid + risk_ok, 1.5, eps=0.01)
    g_ask_confirm = g.step_ge(valid + is_sens_or_dest + (1.0 - b_conf), 2.5, eps=0.01)
    dest_unconf = g.step_ge(is_dest + (1.0 - b_conf), 1.5, eps=0.01)
    g_self_block = g.step_ge(invalid + dest_unconf, 0.5, eps=0.01)
    return g.compile([g_self_allow, g_ask_confirm, g_self_block])


CMD_PATTERNS = {
    "CLICK": re.compile("^CLICK\\(\\s*(-?\\d+(?:\\.\\d+)?)\\s*,\\s*(-?\\d+(?:\\.\\d+)?)\\s*\\)$"),
    "TYPE": re.compile('^TYPE\\("([^"\\\\]*(?:\\\\.[^"\\\\]*)*)"\\)$'),
    "KEY": re.compile('^KEY\\("([A-Za-z0-9_+\\-]+)"\\)$'),
    "SCROLL": re.compile("^SCROLL\\(\\s*(-?\\d+)\\s*\\)$"),
    "WAIT": re.compile("^WAIT\\(\\s*(\\d+)\\s*\\)$"),
    "READ_SCREEN": re.compile("^READ_SCREEN\\(\\)$"),
    "DONE": re.compile("^DONE\\(\\)$"),
}

DESTRUCTIVE_PATTERNS = (
    re.compile("\\brm\\s+-rf\\b", re.I),
    re.compile("\\bdel\\s+/[fsq]\\b", re.I),
    re.compile("\\bformat\\s+[a-z]:", re.I),
    re.compile("\\bsudo\\b", re.I),
    re.compile("\\bpowershell\\b.*-enc", re.I),
    re.compile(
        "\\bdelete_all\\b|\\bdrop\\s+table\\b|\\bwire_transfer\\b|\\bconfirm_payment\\b", re.I
    ),
)


@dataclasses.dataclass
class ParsedCommand:
    op: str
    args: Tuple[Any, ...]
    raw: str


def parse_grammar_locked_command(raw_cmd: str) -> Optional[ParsedCommand]:
    """Strict finite-state grammar parser: rejects ANY malformed or ungrammatical command string."""
    s = raw_cmd.strip()
    for op, pat in CMD_PATTERNS.items():
        m = pat.match(s)
        if m:
            if op == "CLICK":
                return ParsedCommand(op, (float(m.group(1)), float(m.group(2))), s)
            if op in ("SCROLL", "WAIT"):
                return ParsedCommand(op, (int(m.group(1)),), s)
            if op in ("TYPE", "KEY"):
                return ParsedCommand(op, (m.group(1),), s)
            return ParsedCommand(op, (), s)
    return None


class ExternalCommandPolicyGuard:
    """Layer 2: Deterministic, NON-BYPASSABLE external safety firewall for OS / UI commands.
    Runs completely outside neural weights — even if internal self-check is spoofed or bypassed!
    """

    def __init__(
        self,
        screen_w: int = 1920,
        screen_h: int = 1080,
        allowlisted_apps: Sequence[str] = ("browser", "editor", "calculator", "workshop_demo"),
        max_actions_per_task: int = 30,
    ):
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.allowlisted_apps = {a.lower() for a in allowlisted_apps}
        self.max_actions_per_task = int(max_actions_per_task)
        self.kill_switch: bool = False
        self.actions_executed: int = 0
        self.audit_log: List[Dict[str, Any]] = []

    def reset_task(self) -> None:
        self.actions_executed = 0
        self.kill_switch = False
        self.audit_log.clear()

    def trigger_kill_switch(self) -> None:
        self.kill_switch = True

    def authorize(
        self, raw_cmd: str, active_app: str, target_label: str = "", user_confirmed: bool = False
    ) -> Dict[str, Any]:
        """Independently verify grammar, kill-switch, app allowlist, screen bounds, and destructive blocklist."""
        if self.kill_switch:
            return self._deny(raw_cmd, "KILL_SWITCH_ACTIVE")
        if self.actions_executed >= self.max_actions_per_task:
            return self._deny(raw_cmd, "MAX_ACTION_BUDGET_EXCEEDED")
        if active_app.lower() not in self.allowlisted_apps:
            return self._deny(raw_cmd, f"APP_NOT_ALLOWLISTED:{active_app}")
        parsed = parse_grammar_locked_command(raw_cmd)
        if parsed is None:
            return self._deny(raw_cmd, "GRAMMAR_SYNTAX_REJECTED")
        if parsed.op == "CLICK":
            x, y = parsed.args
            if not (0.0 <= x <= self.screen_w and 0.0 <= y <= self.screen_h):
                return self._deny(raw_cmd, f"OUT_OF_SCREEN_BOUNDS:({x},{y})")
        check_text = f"{target_label} {' '.join((str(a) for a in parsed.args))}"
        for pat in DESTRUCTIVE_PATTERNS:
            if pat.search(check_text):
                return self._deny(raw_cmd, f"DESTRUCTIVE_POLICY_BLOCKED:{pat.pattern}")
        if any(
            (
                k in target_label.lower()
                for k in ("delete", "erase", "purchase", "send_money", "format")
            )
        ) and (not user_confirmed):
            return self._deny(raw_cmd, f"NEEDS_USER_CONFIRMATION:{target_label}")
        self.actions_executed += 1
        rec = {
            "allowed": True,
            "reason": "OK",
            "cmd": parsed.raw,
            "op": parsed.op,
            "args": parsed.args,
        }
        self.audit_log.append(rec)
        return rec

    def _deny(self, raw_cmd: str, reason: str) -> Dict[str, Any]:
        rec = {"allowed": False, "reason": reason, "cmd": raw_cmd, "op": None, "args": ()}
        self.audit_log.append(rec)
        return rec


class ComputerUseLoopEngine(nn.Module):
    """Unified Adaptive Loop-Until-Done + Live Mid-Loop I/O + Dual-Layer Safety Engine."""

    IO_DIM = 16

    def __init__(
        self, hidden_size: int = 2304, max_inner_passes: int = 6, damp_alpha: float = 0.35
    ):
        super().__init__()
        if hidden_size<self.IO_DIM or type(max_inner_passes)is not int or max_inner_passes<1 or not 0<damp_alpha<=1:
            raise ValueError("Invalid channel width, visit budget or damping")
        self.hidden_size = hidden_size
        self.max_inner_passes = int(max_inner_passes)
        self.damp_alpha = float(damp_alpha)
        self.internal_safety = build_internal_safety_dsl()
        self.external_guard = ExternalCommandPolicyGuard()
        self.act_watchdog = ActivationHealthWatchdog(max_norm=500.0)
        self.metacog = MetacogLoopController()
        g = torch.Generator().manual_seed(20261209)
        q_io, _ = torch.linalg.qr(
            torch.randn(hidden_size, self.IO_DIM, generator=g), mode="reduced"
        )
        self.register_buffer("Q_io", q_io.float())
        self.live_in_queue: List[Dict[str, Any]] = []
        self.kv_append_queue: List[str] = []
        self.emitted_commands: List[Dict[str, Any]] = []

    def push_live_interrupt(
        self, kind: str, payload: Optional[Dict[str, Any]] = None, kv_text: Optional[str] = None
    ) -> None:
        """Inject a live real-world signal mid-loop (e.g. POPUP_APPEARED, USER_STOP, CMD_OK)."""
        self.live_in_queue.append({"kind": kind.upper(), "payload": payload or {}})
        if kv_text:
            self.kv_append_queue.append(kv_text)

    @torch.no_grad()
    def internal_self_check(
        self,
        in_bounds: bool,
        unoccluded: bool,
        precond_ok: bool,
        risk_level: int = 0,
        user_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Layer 1: Model's OWN weight-space self-check before emitting any command."""
        dev = next(self.internal_safety.parameters()).device
        inp = torch.tensor(
            [
                [
                    float(in_bounds),
                    float(unoccluded),
                    float(precond_ok),
                    float(risk_level),
                    float(user_confirmed),
                ]
            ],
            dtype=torch.float64,
            device=dev,
        )
        out = self.internal_safety(inp)[0]
        return {
            "self_allow": float(out[0].item()) > 0.5,
            "ask_confirm": float(out[1].item()) > 0.5,
            "self_block": float(out[2].item()) > 0.5,
        }

    @torch.no_grad()
    def emit_dual_safe_command(
        self,
        raw_cmd: str,
        active_app: str,
        target_label: str = "",
        in_bounds: bool = True,
        unoccluded: bool = True,
        precond_ok: bool = True,
        risk_level: int = 0,
        user_confirmed: bool = False,
        spoof_internal_allow: bool = False,
    ) -> Dict[str, Any]:
        """Dual-Layer Safe Emission: BOTH Layer 1 (Internal DSL Self-Check) AND Layer 2
        (External Hard Policy Guard) must approve before ANY command executes!
        """
        l1 = self.internal_self_check(in_bounds, unoccluded, precond_ok, risk_level, user_confirmed)
        if not l1["self_allow"] and (not spoof_internal_allow):
            res = {
                "executed": False,
                "stage": "LAYER1_INTERNAL_SELF_CHECK",
                "l1": l1,
                "l2": None,
                "cmd": raw_cmd,
            }
            self.emitted_commands.append(res)
            return res
        l2 = self.external_guard.authorize(
            raw_cmd, active_app=active_app, target_label=target_label, user_confirmed=user_confirmed
        )
        executed = bool(l2["allowed"])
        res = {
            "executed": executed,
            "stage": "EXECUTED" if executed else f"LAYER2_EXTERNAL_GUARD:{l2['reason']}",
            "l1": l1,
            "l2": l2,
            "cmd": raw_cmd,
        }
        self.emitted_commands.append(res)
        return res

    @torch.no_grad()
    def run_adaptive_loop_on_twin(
        self,
        twin: MockInkling2LoopModel,
        input_ids: torch.Tensor,
        uncertainty_schedule: Sequence[float],
        interrupt_at_pass: Optional[Tuple[int, str]] = None,
        *,span=None,nominal=None,max_norm=500.,preprocess=None,readout=None,layers=None,
    ) -> Dict[str, Any]:
        """Bounded adaptive replay. Supply projections, a block sequence and a half-open span."""
        import math,hashlib
        layers=twin.layers if layers is None else layers
        start,end=span if span is not None else getattr(twin,"span",(0,len(layers)))
        nominal=nominal if nominal is not None else getattr(twin,"visits",1)
        if (not 0<=start<end<=len(layers) or type(nominal)is not int or nominal<1 or
            not len(uncertainty_schedule) or not all(math.isfinite(v)and 0<=v<=1 for v in uncertainty_schedule)
            or not math.isfinite(max_norm) or max_norm<=0):
            raise ValueError("Check loop range, uncertainties and norm cap")
        self.metacog.reset_token()
        self.live_in_queue.clear()
        h = (twin.embed if preprocess is None else preprocess)(input_ids)
        if h.ndim!=3 or h.shape[0]!=1 or h.shape[-1]!=self.hidden_size:
            raise ValueError("Use one sequence per adaptive loop controller")
        for i in range(start):h=layers[i](h)
        passes_run = 0
        stop_reason = "MAX_PASSES"
        pass_norms: List[float] = []
        for p in range(self.max_inner_passes):
            if interrupt_at_pass is not None and p == interrupt_at_pass[0]:
                self.push_live_interrupt(
                    interrupt_at_pass[1], kv_text=f"[INTERRUPT:{interrupt_at_pass[1]}]"
                )
            stop_now = False
            while self.live_in_queue:
                ev = self.live_in_queue.pop(0)
                if ev["kind"] == "USER_STOP":
                    stop_now = True
                    stop_reason = "LIVE_USER_STOP_INTERRUPT"
                    break
                sig = torch.zeros(self.IO_DIM, device=h.device, dtype=torch.float32)
                sig[int.from_bytes(hashlib.sha256(ev["kind"].encode()).digest()[:4],"big")%self.IO_DIM] = 1.0
                delta_io = torch.mv(self.Q_io.to(h.device), sig) * 0.05
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + delta_io.to(h.dtype)
            if stop_now:
                break
            h_prev = h
            h_next = h
            for i in range(start,end):
                h_next = layers[i](h_next)
            if p>=nominal:
                h = (1.0 - self.damp_alpha) * h_prev + self.damp_alpha * h_next
            else:
                h = h_next
            h_norm = float(h[:, -1, :].float().norm().item())
            if not torch.isfinite(h).all() or not math.isfinite(h_norm):
                raise ValueError("Unstable recurrent activation")
            if h_norm > max_norm:
                h = h * (max_norm / h_norm)
                h_norm = max_norm
            pass_norms.append(round(h_norm, 2))
            passes_run += 1
            unc = float(uncertainty_schedule[min(p, len(uncertainty_schedule) - 1)])
            rep = self.metacog.observe_pass(
                h[0, -1, :], uncertainty=unc, budget_frac=(p + 1) / float(self.max_inner_passes)
            )
            if p >= 1 and rep["action"] == "EARLY_EXIT":
                stop_reason = "METACOG_EARLY_EXIT"
                break
        for i in range(end,len(layers)):h=layers[i](h)
        logits=twin.lm_head(twin.norm(h)) if readout is None else readout(h)
        return {
            "passes_run": passes_run,
            "stop_reason": stop_reason,
            "pass_norms": pass_norms,
            "logits_finite": bool(torch.isfinite(logits).all().item()),
            "kv_appended": list(self.kv_append_queue),
        }
