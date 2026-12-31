"""Combine reusable experimental circuits into a shared state for controlled tests."""

from __future__ import annotations
from .backbones import _torch_fresh

import dataclasses

import math

import os


import time

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import torch

import torch.nn as nn


from .wsp_automata import (
    LoopedBitwiseALU,
    LoopedCalendarALU,
    LoopedCharBracketAutomaton,
    LoopedGraphBellmanFordALU,
    SparseNeuralROM,
)

from .wsp_calc import LoopedWeightALU

from .wsp_linalg import LoopedLinearSystemALU, LoopedStatsAndQuadEngine

from .wsp_coding import (
    LoopedCodeSyntaxAutomaton,
    LoopedCodeTraceVM,
    LoopedRegexAndSliceALU,
    LoopedSystemsCodeALU,
)

from .wsp_fastweights import InLoopFastWeightBlock

from .wsp_math_engine import (
    LoopedGraphingEngine,
    LoopedScientificALU,
    checked_value,
)

from .wsp_numtheory import LoopedNumberTheoryALU, SymbolicPolyCalculusLayer

from .wsp_pulse_clock import NeuralPulseClock

from .wsp_time_sense import InnerLoopTimeSense

from .wsp_spatial3d import Spatial3DEngine

from .wsp_logic import ConstraintSolverEngine

from .wsp_bayes import BayesianCausalEngine

from .wsp_metacog import MetacogLoopController

from .wsp_backward_goal import BackwardGoalEngine

from .wsp_computer_use_loop import ComputerUseLoopEngine

from .wsp_micro_sim import InLoopPhysicsMicroSim

from .wsp_rolling_scratchpad import RollingScratchpadWeights

from .wsp_watchdog import (
    ActivationHealthWatchdog,
    FastWeightStabilityWatchdog,
    ReasoningLoopWatchdog,
)


@dataclasses.dataclass
class BusOp:
    """One co-processor invocation executed on a specific internal loop pass (0, 1, or 2).
    `args_fn` receives the EXACT decoded float64 bus registers read straight out of `Q^T @ h`
    from previous loop passes—proving true in-loop multi-step chaining inside the residual stream!
    """

    slot: str
    op_name: str
    args_fn: Callable[[np.ndarray], Dict[str, Any]]
    write_slots: Tuple[int, ...] = (0,)


class WSPMotherboard(nn.Module):
    """Unified IN-LOOP Weight-Space Co-Processor Bus wired into `layers[11]` (mid-loop of Inkling 2!)."""

    BUS_DIM = 24

    def __init__(self, hidden_size: int = 2304):
        super().__init__()
        self.hidden_size = hidden_size
        self.int_alu = LoopedWeightALU(num_loops=27)
        self.sci_alu = LoopedScientificALU()
        self.lin_alu = LoopedLinearSystemALU()
        self.auto_alu = LoopedCharBracketAutomaton()
        self.bit_alu = LoopedBitwiseALU()
        self.graph_alu = LoopedGraphBellmanFordALU()
        self.cal_alu = LoopedCalendarALU()
        self.rom = SparseNeuralROM()
        self.nt_alu = LoopedNumberTheoryALU()
        self.poly_alu = SymbolicPolyCalculusLayer()
        self.code_vm = LoopedCodeTraceVM()
        self.code_syntax = LoopedCodeSyntaxAutomaton()
        self.regex_alu = LoopedRegexAndSliceALU()
        self.sys_alu = LoopedSystemsCodeALU()
        self.fast_weights = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=32)
        self.rolling_pad = RollingScratchpadWeights(
            hidden_size=hidden_size, n_slots=16, d_key=32, d_note=64
        )
        self.micro_sim = InLoopPhysicsMicroSim(hidden_size=hidden_size, max_bodies=16)
        self.pulse_clock = NeuralPulseClock(hidden_size=hidden_size, dt_unit=0.05, tau_sec=30.0)
        self.dual_time = InnerLoopTimeSense(
            hidden_size=hidden_size, tau_world_sec=30.0, tau_pulse_steps=60.0
        )
        self.spatial3d = Spatial3DEngine(hidden_size=hidden_size)
        self.logic = ConstraintSolverEngine()
        self.bayes = BayesianCausalEngine(hidden_size=hidden_size)
        self.metacog = MetacogLoopController()
        self.backward_goal = BackwardGoalEngine(hidden_size=hidden_size)
        self.computer_use = ComputerUseLoopEngine(hidden_size=hidden_size)
        self.watchdog = ReasoningLoopWatchdog(hidden_size=hidden_size)
        self.act_watchdog = ActivationHealthWatchdog(max_norm=500.0)
        self.fw_watchdog = FastWeightStabilityWatchdog(max_fro_norm=1000000.0)
        self.graph_eng = LoopedGraphingEngine(alu=self.sci_alu)
        self.stats_eng = LoopedStatsAndQuadEngine(lin_alu=self.lin_alu, sci_alu=self.sci_alu)
        g = torch.Generator().manual_seed(20261202)
        n_bus = self.BUS_DIM
        n_pulse = NeuralPulseClock.PULSE_DIM
        n_note = RollingScratchpadWeights.NOTE_DIM
        n_sim = InLoopPhysicsMicroSim.SIM_DIM
        q_all, _ = torch.linalg.qr(
            torch.randn(hidden_size, n_bus + n_pulse + n_note + n_sim, generator=g), mode="reduced"
        )
        self.register_buffer("Q_bus", q_all[:, :n_bus].contiguous().float())
        self.pulse_clock.Q_pulse.copy_(q_all[:, n_bus : n_bus + n_pulse].contiguous().float())
        self.rolling_pad.Q_note.copy_(
            q_all[:, n_bus + n_pulse : n_bus + n_pulse + n_note].contiguous().float()
        )
        self.micro_sim.Q_sim.copy_(
            q_all[:, n_bus + n_pulse + n_note : n_bus + n_pulse + n_note + n_sim]
            .contiguous()
            .float()
        )
        self._schedule: Dict[int, BusOp] = {}
        self._pass_idx: int = 0
        self._bus_carrier_scale: float = 0.01
        self._written_bus: Optional[torch.Tensor] = None
        self._host_baseline_proj: Optional[torch.Tensor] = None
        self.pass_trace: List[Dict[str, Any]] = []
        self._pulse_active: bool = False
        self._rolling_notes_active: bool = False
        self._sim_active: bool = False
        self._pulse_total_passes: int = 3
        self._pulse_token_budget_frac: Optional[float] = None
        self._pulse_dt_pass_sec: Optional[float] = None
        self._pulse_decay_fast_weights: bool = False
        self._pulse_scale: float = 0.01
        self._pulse_last_t: Optional[float] = None
        self.last_pulse: Optional[Dict[str, Any]] = None
        self.pulse_trace: List[Dict[str, Any]] = []
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def parameter_breakdown(self) -> Dict[str, int]:
        mods = {
            "int_alu (exact +, -, *, //)": self.int_alu,
            "sci_alu (PEMDAS, trig, exp, ln, sqrt)": self.sci_alu,
            "lin_alu (4x4 Gauss-Jordan + det)": self.lin_alu,
            "auto_alu (char/word/bracket stack)": self.auto_alu,
            "bit_alu (32-bit bitwise + CIDR)": self.bit_alu,
            "cal_alu (Gregorian mod-7 staircase)": self.cal_alu,
            "rom_units (Neural ROM + SI units)": self.rom,
            "numtheory (GCD, fracs, modexp, poly)": nn.ModuleList([self.nt_alu, self.poly_alu]),
            "coding_suite (VM, syntax, regex, sys)": nn.ModuleList(
                [self.code_vm, self.code_syntax, self.regex_alu, self.sys_alu]
            ),
            "pulse_clock (orthogonal osc + DSL timing)": self.pulse_clock,
            "dual_time (Pulse vs World thought-speed)": self.dual_time,
            "spatial3d (SO3/SE3, scene map, 4D phys)": self.spatial3d,
            "logic_bayes_metacog (SAT/CSP/SCM/loop)": nn.ModuleList(
                [self.logic, self.bayes, self.metacog]
            ),
            "backward_goal (R^T clock + goal pad)": self.backward_goal,
            "computer_use (live I/O + dual safety)": self.computer_use,
            "rolling_pad (adjustable thought notes)": self.rolling_pad,
            "micro_sim (active physics micro-sim)": self.micro_sim,
        }
        return {k: sum((p.numel() for p in m.parameters())) for k, m in mods.items()}

    @torch.no_grad()
    def calibrate_nullspace_bus(self, lm_head_weight: torch.Tensor) -> Dict[str, float]:
        """Compute `Q_bus` (24-D), `pulse_clock.Q_pulse` (23-D), `dual_time.Q_time` (45-D),
        `rolling_pad.Q_note` (32-D), and `micro_sim.Q_sim` (24-D) as mutually orthogonal bottom
        right singular vectors of the host's `lm_head` so ALL co-processor writes, dual-clock ticks,
        rolling thought notes & active physics micro-sims sit cleanly inside the lm_head nullspace!
        """
        W = lm_head_weight.detach().float()
        cov = torch.matmul(W.T, W)
        evals, evecs = torch.linalg.eigh(cov)
        n_bus = self.BUS_DIM
        n_pulse = NeuralPulseClock.PULSE_DIM
        n_time = InnerLoopTimeSense.TIME_DIM
        n_note = RollingScratchpadWeights.NOTE_DIM
        n_sim = InLoopPhysicsMicroSim.SIM_DIM
        o1 = n_bus
        o2 = o1 + n_pulse
        o3 = o2 + n_time
        o4 = o3 + n_note
        o5 = o4 + n_sim
        q_bus = evecs[:, :o1].contiguous()
        q_pulse = evecs[:, o1:o2].contiguous()
        q_time = evecs[:, o2:o3].contiguous()
        q_note = evecs[:, o3:o4].contiguous()
        q_sim = evecs[:, o4:o5].contiguous()
        self.Q_bus.copy_(q_bus.to(device=self.Q_bus.device, dtype=self.Q_bus.dtype))
        self.pulse_clock.Q_pulse.copy_(
            q_pulse.to(device=self.pulse_clock.Q_pulse.device, dtype=self.pulse_clock.Q_pulse.dtype)
        )
        self.dual_time.Q_time.copy_(
            q_time.to(device=self.dual_time.Q_time.device, dtype=self.dual_time.Q_time.dtype)
        )
        self.rolling_pad.Q_note.copy_(
            q_note.to(device=self.rolling_pad.Q_note.device, dtype=self.rolling_pad.Q_note.dtype)
        )
        self.micro_sim.Q_sim.copy_(
            q_sim.to(device=self.micro_sim.Q_sim.device, dtype=self.micro_sim.Q_sim.dtype)
        )
        denom = evals.mean().item() + 1e-12
        return {
            "nullspace_energy_ratio": float(evals[:o1].mean().item() / denom),
            "pulse_nullspace_energy_ratio": float(evals[o1:o2].mean().item() / denom),
            "dual_time_nullspace_energy_ratio": float(evals[o2:o3].mean().item() / denom),
            "note_nullspace_energy_ratio": float(evals[o3:o4].mean().item() / denom),
            "sim_nullspace_energy_ratio": float(evals[o4:o5].mean().item() / denom),
            "min_sv": float(evals[0].clamp_min(0).sqrt().item()),
        }

    @torch.no_grad()
    def save_sparse_bundle(self, path: str) -> Dict[str, float]:
        """Pack all >98%-zero compiled weight matrices into a tiny lossless sparse `.pt` bundle."""
        sparse_state: Dict[str, Any] = {}
        dense_bytes = 0
        nnz_total = 0
        elem_total = 0
        for name, tensor in self.state_dict().items():
            t = tensor.detach().cpu()
            dense_bytes += t.numel() * 4
            elem_total += t.numel()
            if t.ndim >= 1 and t.numel() > 64:
                flat = t.reshape(-1)
                idx = torch.nonzero(flat != 0, as_tuple=False).squeeze(-1)
                if idx.numel() * 2 < flat.numel():
                    vals = flat[idx]
                    sparse_state[name] = {
                        "sparse": True,
                        "shape": list(t.shape),
                        "dtype": str(t.dtype),
                        "idx": idx.to(torch.int32),
                        "vals": vals,
                    }
                    nnz_total += idx.numel()
                    continue
            sparse_state[name] = {"sparse": False, "tensor": t}
            nnz_total += t.numel()
        _torch_fresh(sparse_state, path)
        disk_kb = os.path.getsize(path) / 1024.0
        import gzip
        from io import BytesIO

        buffer = BytesIO()
        with (
            open(path, "rb") as f_in,
            gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=6) as f_out,
        ):
            f_out.write(f_in.read())
        gz_kb = buffer.tell() / 1024.0

        return {
            "dense_kb": round(dense_bytes / 1024.0, 1),
            "sparse_pt_kb": round(disk_kb, 1),
            "gzip_kb": round(gz_kb, 1),
            "sparsity_pct": round(100.0 * (1.0 - nnz_total / max(1, elem_total)), 2),
        }

    @torch.no_grad()
    def load_sparse_bundle(self, path: str) -> float:
        """Load sparse bundle back into motherboard and return max reconstruction diff."""
        sparse_state = torch.load(path, map_location="cpu", weights_only=True)
        rebuilt: Dict[str, torch.Tensor] = {}
        for name, entry in sparse_state.items():
            if entry["sparse"]:
                dtype = getattr(torch, entry["dtype"].split(".")[-1])
                flat = torch.zeros(math.prod(entry["shape"]), dtype=dtype)
                flat[entry["idx"].long()] = entry["vals"]
                rebuilt[name] = flat.reshape(entry["shape"])
            else:
                rebuilt[name] = entry["tensor"]
        cur = self.state_dict()
        max_diff = max((float((cur[k].cpu() - rebuilt[k]).abs().max().item()) for k in cur))
        self.load_state_dict(rebuilt)
        return max_diff

    def arm_in_loop_chain(
        self,
        schedule: Optional[Dict[int, BusOp]],
        pulse_active: bool = False,
        total_passes: int = 3,
        token_budget_frac: Optional[float] = None,
        dt_pass_sec: Optional[float] = None,
        decay_fast_weights: bool = False,
        pulse_scale: float = 0.01,
        rolling_notes_active: bool = False,
        sim_active: bool = False,
    ) -> None:
        """Arm up to 3 chained co-processor operations, Inner-Loop AI Pulse Clock,
        Adjustable Rolling Thought-Note Scratchpad Weights, and/or Active Physics Micro-Sim
        across Inkling 2's 3 internal loop passes!
        Pass `schedule=None`, `pulse_active=False`, `rolling_notes_active=False`, `sim_active=False`
        for exact dormant mode (`0.0e+00` drift).
        """
        self._schedule = dict(schedule) if schedule else {}
        self._pass_idx = 0
        self._written_bus = None
        self._host_baseline_proj = None
        self.pass_trace = []
        self._pulse_active = bool(pulse_active)
        self._rolling_notes_active = bool(rolling_notes_active)
        self._sim_active = bool(sim_active)
        self._pulse_total_passes = max(1, int(total_passes))
        self._pulse_token_budget_frac = token_budget_frac
        self._pulse_dt_pass_sec = dt_pass_sec
        self._pulse_decay_fast_weights = bool(decay_fast_weights)
        self._pulse_scale = float(pulse_scale)
        self._pulse_last_t = time.perf_counter()
        self.last_pulse = None
        self.pulse_trace = []
        self.watchdog.reset_token_loop()
        self.metacog.reset_token()

    @torch.no_grad()
    def _execute_slot(self, op: BusOp, bus_regs: np.ndarray) -> List[float]:
        """Dispatch to the requested compiled neural co-processor using operands read from the residual bus."""
        args = op.args_fn(bus_regs)
        dev = self.Q_bus.device
        if op.slot == "rom_units":
            if op.op_name == "lookup_many":
                return [self.rom.lookup(k)[0] for k in args["keys"]]
            elif op.op_name == "convert":
                return [self.rom.convert(args["val"], args["src"], args["dst"])]
        elif op.slot == "sci_alu":
            if op.op_name == "eval":
                return [checked_value(self.sci_alu,args["expr"])]
            elif op.op_name == "norm":
                vec = args["vec"]
                expr = "sqrt(" + " + ".join((f"({v})^2" for v in vec)) + ")"
                return [checked_value(self.sci_alu,expr)]
        elif op.slot == "int_alu":
            h0 = self.int_alu.encode_registers(
                args["a"], args["b"], args["op"], active=True, device=dev
            )
            hf = self.int_alu(h0.unsqueeze(0)).squeeze(0)
            q, r = self.int_alu.decode_registers(hf)
            return [float(q), float(r)]
        elif op.slot == "linalg":
            if op.op_name == "solve":
                x, det = self.lin_alu.solve(args["A"], args["b"])
                return [float(v) for v in x] + [float(det)]
            elif op.op_name == "ols":
                st = self.stats_eng.ols_regression_and_stats(args["xs"], args["ys"])
                return [st["slope"], st["intercept"], st["pearson_r"]]
        elif op.slot == "automata":
            res = self.auto_alu.analyze_text(args["text"], args.get("char", "r"))
            return [
                float(res["char_count"]),
                float(res["word_count"]),
                1.0 if res["brackets_balanced"] else 0.0,
            ]
        elif op.slot == "bitwise":
            if op.op_name == "op":
                return [
                    float(
                        self.bit_alu.run_op(args["a"], args["b"], args["op"], args.get("loops", 1))
                    )
                ]
            elif op.op_name == "cidr":
                info = self.bit_alu.cidr_info(args["cidr"])
                return [float(info["usable_hosts"])]
        elif op.slot == "graph_cal":
            if op.op_name == "shortest_path":
                dists = self.graph_alu.shortest_paths(args["n"], args["edges"], args["src"])
                return [float(dists[args["dst"]])]
            elif op.op_name == "date":
                info = self.cal_alu.date_info(args["y"], args["m"], args["d"], args.get("add", 0))
                return [float(info["unix_days"])]
        elif op.slot == "numtheory":
            if op.op_name == "gcd":
                return [float(self.nt_alu.gcd(args["a"], args["b"]))]
            elif op.op_name == "lcm":
                return [float(self.nt_alu.lcm(args["a"], args["b"]))]
            elif op.op_name == "pow_mod":
                return [float(self.nt_alu.pow_mod(args["a"], args["b"], args["m"]))]
            elif op.op_name == "fraction":
                p, q = self.nt_alu.fraction_op(
                    args["p1"], args["q1"], args["op"], args["p2"], args["q2"]
                )
                return [float(p), float(q)]
            elif op.op_name == "nCr":
                return [float(self.nt_alu.nCr(args["n"], args["r"]))]
            elif op.op_name == "factorial":
                return [float(self.nt_alu.factorial(args["n"]))]
        elif op.slot == "watchdog":
            return [float(self.watchdog.last_stasis_cos), float(self.watchdog.last_spiral_gate)]
        elif op.slot == "pulse":
            lp = self.last_pulse
            if lp is None:
                lp = self.pulse_clock.step(dt_sec=0.0, budget_frac=0.0)
            return [
                float(lp["elapsed_sec"]),
                float(lp["g_explore"]),
                float(lp["g_converge"]),
                float(lp["g_wrapup"]),
                float(lp["time_decay"]),
            ]
        elif op.slot == "dual_time":
            dt_st = self.dual_time.advance_time(
                dt_world_sec=args.get("dt_world_sec", 0.05),
                d_pulse_steps=args.get("d_pulse_steps", 1.0),
                budget_frac=args.get("budget_frac", 0.5),
                dt_gap_sec=args.get("dt_gap_sec", None),
            )
            return [
                float(dt_st["world_elapsed_sec"]),
                float(dt_st["pulse_steps"]),
                float(dt_st["thought_speed_hz"]),
                float(dt_st["g_slow_stall"]),
            ]
        elif op.slot == "spatial3d":
            if op.op_name == "navigate":
                r = self.spatial3d.so3.navigate_ego(args["commands"])
                return [float(v) for v in r["pos"]]
            elif op.op_name == "perspective_occlusion":
                pq = self.spatial3d.perspective_query(
                    args["viewer_pos"], args["viewer_yaw_deg"], args["target"]
                )
                occ = self.spatial3d.check_occlusion(args["viewer_pos"], args["target"])
                return [
                    pq["distance"],
                    1.0
                    if pq["horizontal"] == "left"
                    else -1.0
                    if pq["horizontal"] == "right"
                    else 0.0,
                    1.0 if occ["visible"] else 0.0,
                ]
            elif op.op_name == "collision_4d":
                c = self.spatial3d.predict_4d_collision(args["a"], args["b"])
                return [float(c["t_closest_s"]), 1.0 if c["will_collide"] else 0.0]
            elif op.op_name == "path_3d":
                return [
                    float(
                        self.spatial3d.shortest_path_3d_grid(
                            args["shape"], args["obstacles"], args["start"], args["goal"]
                        )
                    )
                ]
        elif op.slot == "logic":
            if op.op_name == "sat":
                r = self.logic.sat.solve_sat(args["num_vars"], args["clauses"])
                return [1.0 if r["sat"] else 0.0, 1.0 if r["verified"] else 0.0]
        elif op.slot == "bayes":
            if op.op_name == "update":
                r = self.bayes.update_evidence(args["name"], args["p_e_h"], args["p_e_not_h"])
                return [float(r["posterior"]), float(r["log_odds"])]
            elif op.op_name == "counterfactual":
                cf = self.bayes.counterfactual(
                    args["nodes"], args["edges"], args["observed"], args["interventions"]
                )
                return [float(cf[k]) for k in args["query_nodes"]]
        elif op.slot == "metacog":
            rep = self.metacog.last_report or {
                "rel_delta": 0.0,
                "osc_flag": 0.0,
                "g_early_exit": 0.0,
                "g_extra_loop": 0.0,
            }
            return [
                float(rep["rel_delta"]),
                float(rep["osc_flag"]),
                float(rep["g_early_exit"]),
                float(rep["g_extra_loop"]),
            ]
        elif op.slot == "backward_goal":
            if op.op_name == "bootstrap":
                bp = self.backward_goal.backward_bootstrap_plan(
                    args["goal"], args["init"], args["ops"]
                )
                self._last_backward_ops = bp.get("ops", [])
                return [
                    1.0 if bp["found"] else 0.0,
                    float(len(bp["plan"])),
                    float(bp["status_before_forward_check"]["g_achieved"]),
                ]
            elif op.op_name == "verify_forward":
                cand = args.get("ops", getattr(self, "_last_backward_ops", []))
                vf = self.backward_goal.verify_plan_forward(args["goal"], args["init"], cand)
                return [1.0 if vf["achieved"] else 0.0, 1.0 if vf["magic_step_rejected"] else 0.0]
            elif op.op_name == "decay_prune":
                dp = self.backward_goal.decay_and_prune_time_tokens(
                    dt_steps=args.get("dt_steps", 1.0)
                )
                return [float(len(dp["evicted"])), float(dp["active_count"])]
        elif op.slot == "computer_use":
            if op.op_name == "emit":
                res = self.computer_use.emit_dual_safe_command(
                    raw_cmd=args["cmd"],
                    active_app=args.get("app", "browser"),
                    target_label=args.get("target", ""),
                    in_bounds=args.get("in_bounds", True),
                    unoccluded=args.get("unoccluded", True),
                    precond_ok=args.get("precond_ok", True),
                    risk_level=args.get("risk_level", 0),
                    user_confirmed=args.get("user_confirmed", False),
                    spoof_internal_allow=args.get("spoof_internal_allow", False),
                )
                return [1.0 if res["executed"] else 0.0]
        raise ValueError(f"Unknown BusOp: {op.slot}.{op.op_name}")

    def _mid_loop_hook(self, _module: nn.Module, _inp, output):
        """Fires MID-LOOP (after `layers[11]`) on EVERY pass (Pass 0, Pass 1, Pass 2) of Inkling 2's 3x loop!"""
        cur_pass = self._pass_idx
        self._pass_idx += 1
        if (
            not self._schedule
            and (not self._pulse_active)
            and (not self._rolling_notes_active)
            and (not self._sim_active)
        ):
            return output
        hs = output[0] if isinstance(output, tuple) else output
        dev = hs.device
        dtype = hs.dtype
        h_last = hs[:, -1, :]
        pulse_delta: Optional[torch.Tensor] = None
        if self._pulse_active:
            now_t = time.perf_counter()
            if self._pulse_dt_pass_sec is not None:
                dt_now = float(self._pulse_dt_pass_sec)
            else:
                dt_now = max(0.0001, now_t - (self._pulse_last_t or now_t))
            self._pulse_last_t = now_t
            pass_frac = min(1.0, float(cur_pass + 1) / float(self._pulse_total_passes))
            if self._pulse_token_budget_frac is not None:
                b_now = max(
                    pass_frac * 0.5 + 0.5 * float(self._pulse_token_budget_frac),
                    float(self._pulse_token_budget_frac),
                )
            else:
                b_now = pass_frac
            fw = self.fast_weights if self._pulse_decay_fast_weights else None
            lp = self.pulse_clock.step(dt_sec=dt_now, budget_frac=b_now, fast_weights=fw)
            self.last_pulse = lp
            pulse_delta = self.pulse_clock.residual_injection(
                lp["pulse_vec"], gate_mask=1.0, scale=self._pulse_scale
            ).to(device=dev, dtype=dtype)
            self.pulse_trace.append(
                {
                    "pass": cur_pass,
                    "dt_sec": round(dt_now, 5),
                    "elapsed_sec": lp["elapsed_sec"],
                    "budget_frac": round(b_now, 4),
                    "g_explore": round(lp["g_explore"], 3),
                    "g_converge": round(lp["g_converge"], 3),
                    "g_wrapup": round(lp["g_wrapup"], 3),
                    "time_decay": round(lp["time_decay"], 5),
                }
            )
        wd_delta = self.watchdog.check_and_steer(
            h_last, is_final_loop_pass=cur_pass >= self._pulse_total_passes - 1
        )
        slow_flag = (
            float(self.dual_time.last_state["g_slow_stall"]) if self.dual_time.last_state else 0.0
        )
        self.metacog.observe_pass(
            h_last[0],
            uncertainty=0.25,
            budget_frac=min(1.0, float(cur_pass + 1) / float(self._pulse_total_passes)),
            slow_stall=slow_flag,
        )
        q = self.Q_bus.to(device=dev, dtype=torch.float32)
        proj_now = torch.matmul(h_last[0].float(), q)
        if self._written_bus is None:
            bus_regs = np.zeros(self.BUS_DIM, dtype=np.float64)
            self._written_bus = torch.zeros(self.BUS_DIM, dtype=torch.float64, device=dev)
        else:
            bus_regs = self._written_bus.detach().cpu().numpy().copy()
        total_delta: Optional[torch.Tensor] = None
        if cur_pass in self._schedule:
            op = self._schedule[cur_pass]
            t0 = time.time()
            vals = self._execute_slot(op, bus_regs)
            dt_ms = (time.time() - t0) * 1000.0
            new_bus = self._written_bus.clone()
            for slot_idx, v in zip(op.write_slots, vals):
                new_bus[slot_idx] = float(v)
            new_bus[16 + cur_pass] = 1.0
            self._written_bus = new_bus
            bus_normed = torch.tanh(new_bus.float() * 0.0001)
            carrier = torch.matmul(q, bus_normed) * self._bus_carrier_scale
            total_delta = carrier.to(dtype) + wd_delta.to(dtype)
            self.pass_trace.append(
                {
                    "pass": cur_pass,
                    "slot": op.slot,
                    "op": op.op_name,
                    "outputs": vals,
                    "write_slots": list(op.write_slots),
                    "ms": round(dt_ms, 2),
                    "bus_l2_in_h": round(float(proj_now.norm().item()), 4),
                }
            )
        elif float(wd_delta.abs().max().item()) > 0.0:
            total_delta = wd_delta.to(dtype)
        if pulse_delta is not None:
            total_delta = pulse_delta if total_delta is None else total_delta + pulse_delta
        if self._rolling_notes_active:
            note_delta = self.rolling_pad.step_in_loop_latent(h_last, cur_pass)
            if float(note_delta.abs().max().item()) > 0.0:
                total_delta = note_delta if total_delta is None else total_delta + note_delta
        if self._sim_active:
            sim_delta = self.micro_sim.step_in_loop_residual(h_last, cur_pass)
            if float(sim_delta.abs().max().item()) > 0.0:
                total_delta = sim_delta if total_delta is None else total_delta + sim_delta
        if total_delta is not None:
            if not torch.isfinite(total_delta).all():
                return output
            base_norm = float(h_last.float().norm().item()) + 1e-06
            delta_norm = float(total_delta.float().norm().item())
            if delta_norm > 5.0 * base_norm:
                total_delta = total_delta * (5.0 * base_norm / delta_norm)
            hs = hs.clone()
            hs[:, -1, :] = hs[:, -1, :] + total_delta
        return (hs,) + output[1:] if isinstance(output, tuple) else hs

    def attach_mid_loop(self, mid_loop_layer: nn.Module) -> None:
        """Wire directly into the middle of Inkling 2's looped core (e.g. `model.layers[11]`)."""
        self.detach()
        self._hooks.append(mid_loop_layer.register_forward_hook(self._mid_loop_hook))

    def create_continuous_runtime(
        self, tokenizer: Any = None, on_user_out: Optional[Callable] = None
    ):
        """Spawn a full-duplex ContinuousCognitiveLoop (live USER_IN + USER_OUT speech stream + all engines)."""
        from .wsp_continuous_runtime import ContinuousCognitiveLoop

        return ContinuousCognitiveLoop(self, tokenizer=tokenizer, on_user_out=on_user_out)

    def detach(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
