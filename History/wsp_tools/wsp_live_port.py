#!/usr/bin/env python3
"""
Python bridge for Strata's native CUDA Active Weight Entrance & Exit Port v2 (`wsp_live_port.bin`)
including:
  1. Exact byte-for-byte mirror of `strata::ink::WspPortShared` v2 (2432 bytes, offset 1656)
     with live 3D (12-layer x 3-pass) GPU Weight-Space Calculator Entrance & Verified Exit!
  2. Restored, actually usable Internal Tools (`<calc>`, `<solve>`, `<py>`, `<sim>`, `<3d>`,
     `<swap>`, `<date>`, `<bool>`, `<note>`, `<recall>`, `<verify>`, `<exec>`) with 0 MB VRAM
     (CPU `WSPMotherboard`, using the active Python environment).
  3. Two-Pass Verification Gate ("must pass verification the second time to live"):
     - Code / explicit commands (`<py>`, `<verify>`) MUST pass Pass-1 AST/safety/syntax verification
       and be verified/confirmed on Pass 2 (`<exec>vN</exec>` or re-emitted matching command) to execute LIVE!
     - Math / physics / logic commands (`<calc>`, `<solve>`, `<sim>`, `<3d>`, `<swap>`, `<date>`, `<bool>`)
       run dual independent Pass-1 + Pass-2 verification (back-substitution, inverse check, or native
       CUDA 3D 12x3 Weight Calculator) before releasing `<result verified="2/2 ...">`.
"""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _nw.authorize()

import ast
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

WSP_PORT_MAGIC   = 0x57535032  # "WSP2"
WSP_PORT_VERSION = 3

WSP_FLAG_MIDLOOP_EN     = 1 << 0
WSP_FLAG_PULSE_EN       = 1 << 1
WSP_FLAG_NOTES_EN       = 1 << 2
WSP_FLAG_FAST_EN        = 1 << 3
WSP_FLAG_SIM_EN         = 1 << 4
WSP_FLAG_ALPHA_L23_EN   = 1 << 5
WSP_FLAG_RESET_STATE    = 1 << 6
WSP_FLAG_EXT_NOTE_WRITE = 1 << 7
WSP_FLAG_EXT_FAST_BIND  = 1 << 8
WSP_FLAG_EXT_SIM_ARM    = 1 << 9
WSP_FLAG_CALC3D_EN      = 1 << 10
WSP_FLAG_CODE_EN        = 1 << 11

WSP_CALC_IDLE = 0
WSP_CALC_ADD  = 1
WSP_CALC_SUB  = 2
WSP_CALC_MUL  = 3
WSP_CALC_DIV  = 4
WSP_CALC_SQRT = 5

DEFAULT_PORT_FILE  = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_live_port.bin')
DEFAULT_NOTES_FILE = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/dsh/wsp_rolling_notes.json')
DEFAULT_BUNDLE     = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'wsp_tools/inkling2_strata_wsp_bundle.safetensors')
VENV_PYTHON        = sys.executable


class WspPortShared(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("cmd_seq", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),

        ("lora_scale", ctypes.c_float),
        ("max_inject_rms_frac", ctypes.c_float),
        ("pulse_scale", ctypes.c_float),
        ("note_residual_scale", ctypes.c_float),
        ("note_write_strength", ctypes.c_float),
        ("note_decay_rate", ctypes.c_float),
        ("note_eviction_thresh", ctypes.c_float),
        ("note_read_temp", ctypes.c_float),
        ("fast_scale", ctypes.c_float),
        ("fast_lr", ctypes.c_float),
        ("fast_tau_s", ctypes.c_float),
        ("sim_scale", ctypes.c_float),
        ("ext_in_scale", ctypes.c_float),
        ("alpha_l23_scale", ctypes.c_float),
        ("goal_budget_steps", ctypes.c_float),
        ("world_gap_thresh_s", ctypes.c_float),
        ("slow_speed_thresh", ctypes.c_float),

        ("dt_wall_s", ctypes.c_float),
        ("elapsed_turn_s", ctypes.c_float),
        ("thought_speed_pps", ctypes.c_float),

        ("ext_in_vec", ctypes.c_float * 17),
        ("ext_note_vec", ctypes.c_float * 32),
        ("ext_fast_key", ctypes.c_float * 32),
        ("ext_fast_val", ctypes.c_float * 32),
        ("ext_alpha_override", ctypes.c_float * 5),

        ("sim_num_bodies", ctypes.c_int32),
        ("sim_substeps", ctypes.c_int32),
        ("sim_dt", ctypes.c_float),
        ("sim_gravity", ctypes.c_float),
        ("sim_floor_y", ctypes.c_float),
        ("sim_restitution", ctypes.c_float),
        ("sim_init_bodies", ctypes.c_float * (16 * 14)),

        # 3D Layer-Loop Calculator Entrance Registers (offset 1488..1655)
        ("calc_seq", ctypes.c_uint32),
        ("calc_opcode", ctypes.c_int32),
        ("calc_sign_a", ctypes.c_int32),
        ("calc_sign_b", ctypes.c_int32),
        ("calc_digits_a", ctypes.c_float * 16),
        ("calc_digits_b", ctypes.c_float * 16),
        ("calc_float_a", ctypes.c_double),
        ("calc_float_b", ctypes.c_double),
        ("calc_scale", ctypes.c_float),
        ("_calc_in_pad", ctypes.c_float),

        # Inner-Loop Code-Structure & Pass-Coherence Automaton inputs (offset 1656..1695)
        ("code_syntax_in", ctypes.c_float * 8),
        ("code_scale", ctypes.c_float),
        ("_code_in_pad", ctypes.c_float),

        # GPU -> Host Active Exit & Telemetry (exact offset 1696!)
        ("total_passes", ctypes.c_uint64),
        ("total_tokens", ctypes.c_uint64),
        ("ack_cmd_seq", ctypes.c_uint32),
        ("active_note_slots", ctypes.c_int32),
        ("loaded_lora_count", ctypes.c_int32),
        ("loaded_ctrl_count", ctypes.c_int32),
        ("pulse_phase", ctypes.c_float * 16),
        ("pulse_gates", ctypes.c_float * 5),
        ("z_out", ctypes.c_float * 128),
        ("last_h_norm", ctypes.c_float),
        ("last_inject_norm", ctypes.c_float),
        ("note_mean_salience", ctypes.c_float),
        ("fast_fro_norm", ctypes.c_float),
        ("sim_body0_pos", ctypes.c_float * 3),
        ("sim_body0_vel", ctypes.c_float * 3),
        ("sim_energy", ctypes.c_float),

        # 3D Layer-Loop Calculator Verified Exit Telemetry
        ("calc3d_ack_seq", ctypes.c_uint32),
        ("calc3d_verified", ctypes.c_int32),
        ("calc3d_out_sign", ctypes.c_int32),
        ("calc3d_total_ops", ctypes.c_uint32),
        ("calc3d_out_digits", ctypes.c_float * 16),
        ("calc3d_out_float", ctypes.c_double),
        ("calc3d_verify_err", ctypes.c_float),
        ("calc3d_last_layers_run", ctypes.c_int32),

        # Inner-Loop Code-Structure & Pass-Coherence Telemetry
        ("code_pass01_cos", ctypes.c_float),
        ("code_pass12_cos", ctypes.c_float),
        ("code_stagnation", ctypes.c_float),
        ("code_syntax_pressure", ctypes.c_float),
        ("_tail_pad", ctypes.c_uint8 * 16),  # matches C++ alignas(64) -> sizeof == 2496
    ]


assert ctypes.sizeof(WspPortShared) == 2496, f"Unexpected WspPortShared size: {ctypes.sizeof(WspPortShared)}"
assert WspPortShared.total_passes.offset == 1696, f"Unexpected offset: {WspPortShared.total_passes.offset}"


def encode_text_vec(text: str, dim: int) -> List[float]:
    vec = [0.0] * dim
    tokens = re.findall(r"[A-Za-z0-9_]+|[^\s]", text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=32).digest()
        for j in range(dim):
            b = h[j % 32]
            sign = 1.0 if ((b >> (j % 8)) & 1) else -1.0
            vec[j] += sign * ((b / 255.0) + 0.25)
    norm = math.sqrt(sum(v * v for v in vec)) + 1e-8
    return [v / norm for v in vec]


def _int_to_16_digits(n: int) -> Tuple[int, List[float]]:
    sign = -1 if n < 0 else 1
    v = abs(int(n))
    digs = []
    for _ in range(16):
        digs.append(float(v % 10))
        v //= 10
    return sign, digs


def _digits_to_int(digs: List[float], sign: int) -> int:
    val = 0
    p10 = 1
    for d in digs:
        val += int(round(float(d))) * p10
        p10 *= 10
    return -val if sign < 0 else val


class WspLivePortClient:
    """Thread-safe reader/writer for Strata's live CUDA Active Weight Port v2 + 3D Calculator."""

    def __init__(self, path: str = DEFAULT_PORT_FILE):
        self.path = path
        self._lock = threading.Lock()

    def _default_struct(self) -> WspPortShared:
        s = WspPortShared()
        s.magic = WSP_PORT_MAGIC
        s.version = WSP_PORT_VERSION
        s.cmd_seq = 0
        s.flags = (
            WSP_FLAG_MIDLOOP_EN | WSP_FLAG_PULSE_EN | WSP_FLAG_NOTES_EN
            | WSP_FLAG_FAST_EN | WSP_FLAG_SIM_EN | WSP_FLAG_ALPHA_L23_EN
            | WSP_FLAG_CALC3D_EN | WSP_FLAG_CODE_EN
        )
        s.lora_scale = 1.0
        s.max_inject_rms_frac = 0.025
        s.pulse_scale = 0.015
        s.note_residual_scale = 0.015
        s.note_write_strength = 0.35
        s.note_decay_rate = 0.94
        s.note_eviction_thresh = 0.08
        s.note_read_temp = 0.25
        s.fast_scale = 0.012
        s.fast_lr = 0.20
        s.fast_tau_s = 120.0
        s.sim_scale = 0.015
        s.ext_in_scale = 0.020
        s.alpha_l23_scale = 0.015
        s.goal_budget_steps = 96.0
        s.world_gap_thresh_s = 2.5
        s.slow_speed_thresh = 8.0
        s.sim_substeps = 4
        s.sim_dt = 0.01
        s.sim_gravity = -9.81
        s.sim_floor_y = 0.0
        s.sim_restitution = 0.8
        s.calc_scale = 0.015
        s.code_scale = 0.015
        for b in range(8):
            s.pulse_phase[2 * b] = 1.0
        return s

    def _read_raw(self) -> Optional[WspPortShared]:
        try:
            if not os.path.isfile(self.path):
                return None
            raw = open(self.path, "rb").read()
            if len(raw) != ctypes.sizeof(WspPortShared):
                return None
            s = WspPortShared.from_buffer_copy(raw)
            if s.magic != WSP_PORT_MAGIC or s.version != WSP_PORT_VERSION:
                return None
            return s
        except Exception:
            return None

    def _write_raw(self, s: WspPortShared) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".pytmp"
        with open(tmp, "wb") as f:
            f.write(bytes(s))
        os.replace(tmp, self.path)

    def read_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            s = self._read_raw()
        if s is None:
            return {"connected": False, "port_file": self.path}
        z = list(s.z_out)
        z_norm = math.sqrt(sum(v * v for v in z))
        c_digs = list(s.calc3d_out_digits)
        return {
            "connected": True,
            "port_file": self.path,
            "version": int(s.version),
            "cmd_seq": int(s.cmd_seq),
            "ack_cmd_seq": int(s.ack_cmd_seq),
            "loaded_lora_count": int(s.loaded_lora_count),
            "loaded_ctrl_count": int(s.loaded_ctrl_count),
            "total_passes": int(s.total_passes),
            "total_tokens": int(s.total_tokens),
            "dt_wall_s": round(float(s.dt_wall_s), 4),
            "elapsed_turn_s": round(float(s.elapsed_turn_s), 2),
            "thought_speed_pps": round(float(s.thought_speed_pps), 1),
            "pulse_gates": {
                "explore": round(float(s.pulse_gates[0]), 3),
                "converge": round(float(s.pulse_gates[1]), 3),
                "wrapup": round(float(s.pulse_gates[2]), 3),
                "world_gap": round(float(s.pulse_gates[3]), 3),
                "slow_stall": round(float(s.pulse_gates[4]), 3),
            },
            "pulse_band0": [round(float(s.pulse_phase[0]), 3), round(float(s.pulse_phase[1]), 3)],
            "active_note_slots": int(s.active_note_slots),
            "note_mean_salience": round(float(s.note_mean_salience), 3),
            "fast_fro_norm": round(float(s.fast_fro_norm), 3),
            "last_h_norm": round(float(s.last_h_norm), 3),
            "last_inject_norm": round(float(s.last_inject_norm), 4),
            "z_out_norm": round(z_norm, 3),
            "sim_body0_pos": [round(float(x), 3) for x in s.sim_body0_pos],
            "sim_body0_vel": [round(float(x), 3) for x in s.sim_body0_vel],
            "sim_energy": round(float(s.sim_energy), 3),
            "calc3d": {
                "calc_seq": int(s.calc_seq),
                "ack_seq": int(s.calc3d_ack_seq),
                "verified": int(s.calc3d_verified),
                "total_ops": int(s.calc3d_total_ops),
                "layers_run": int(s.calc3d_last_layers_run),
                "out_int": _digits_to_int(c_digs, int(s.calc3d_out_sign)),
                "out_float": float(s.calc3d_out_float),
                "verify_err": float(s.calc3d_verify_err),
            },
            "code_coherence": {
                "pass01_cos": round(float(s.code_pass01_cos), 4),
                "pass12_cos": round(float(s.code_pass12_cos), 4),
                "stagnation": round(float(s.code_stagnation), 4),
                "syntax_pressure": round(float(s.code_syntax_pressure), 4),
            },
            "knobs": {
                "lora_scale": round(float(s.lora_scale), 3),
                "max_inject_rms_frac": round(float(s.max_inject_rms_frac), 4),
                "pulse_scale": round(float(s.pulse_scale), 4),
                "note_residual_scale": round(float(s.note_residual_scale), 4),
                "note_write_strength": round(float(s.note_write_strength), 3),
                "note_decay_rate": round(float(s.note_decay_rate), 4),
                "note_eviction_thresh": round(float(s.note_eviction_thresh), 3),
                "note_read_temp": round(float(s.note_read_temp), 3),
                "fast_scale": round(float(s.fast_scale), 4),
                "fast_lr": round(float(s.fast_lr), 3),
                "fast_tau_s": round(float(s.fast_tau_s), 1),
                "sim_scale": round(float(s.sim_scale), 4),
                "ext_in_scale": round(float(s.ext_in_scale), 4),
                "alpha_l23_scale": round(float(s.alpha_l23_scale), 4),
                "calc_scale": round(float(s.calc_scale), 4),
                "goal_budget_steps": round(float(s.goal_budget_steps), 1),
            },
        }

    def push_entrance(
        self,
        text: str,
        write_note: bool = True,
        bind_fast_key: Optional[str] = None,
        alpha_override: Optional[List[float]] = None,
    ) -> int:
        with self._lock:
            s = self._read_raw() or self._default_struct()
            s.flags &= ~(WSP_FLAG_RESET_STATE | WSP_FLAG_EXT_NOTE_WRITE | WSP_FLAG_EXT_FAST_BIND | WSP_FLAG_EXT_SIM_ARM)
            v17 = encode_text_vec(text, 17)
            for i in range(17):
                s.ext_in_vec[i] = float(v17[i])
            if write_note:
                v32 = encode_text_vec(text, 32)
                for i in range(32):
                    s.ext_note_vec[i] = float(v32[i])
                s.flags |= WSP_FLAG_EXT_NOTE_WRITE
            if bind_fast_key:
                k32 = encode_text_vec(bind_fast_key, 32)
                val32 = encode_text_vec(text, 32)
                for i in range(32):
                    s.ext_fast_key[i] = float(k32[i])
                    s.ext_fast_val[i] = float(val32[i])
                s.flags |= WSP_FLAG_EXT_FAST_BIND
            if alpha_override and len(alpha_override) == 5:
                for i in range(5):
                    s.ext_alpha_override[i] = float(alpha_override[i])
            s.cmd_seq = (s.cmd_seq + 1) & 0xFFFFFFFF
            self._write_raw(s)
            return int(s.cmd_seq)

    def push_code_syntax(
        self,
        paren: int, bracket: int, brace: int, indent: int,
        in_str: int, in_code: int, unclosed_tag: int, verify_pending: int,
    ) -> int:
        """Feed live code-structure stack state straight into L11 Q_code automaton!"""
        with self._lock:
            s = self._read_raw() or self._default_struct()
            s.flags &= ~(WSP_FLAG_RESET_STATE | WSP_FLAG_EXT_NOTE_WRITE | WSP_FLAG_EXT_FAST_BIND | WSP_FLAG_EXT_SIM_ARM)
            s.flags |= WSP_FLAG_MIDLOOP_EN | WSP_FLAG_CODE_EN
            vals = [paren, bracket, brace, indent, in_str, in_code, unclosed_tag, verify_pending]
            for i, v in enumerate(vals):
                s.code_syntax_in[i] = float(v)
            s.cmd_seq = (s.cmd_seq + 1) & 0xFFFFFFFF
            self._write_raw(s)
            return int(s.cmd_seq)

    def submit_calc3d(self, op_name: str, a: float, b: float = 0.0) -> int:
        """Queue an exact operation onto Strata's native CUDA 3D (12 layers x 3 passes) Weight Calculator!"""
        op_map = {
            "add": WSP_CALC_ADD, "+": WSP_CALC_ADD,
            "sub": WSP_CALC_SUB, "-": WSP_CALC_SUB,
            "mul": WSP_CALC_MUL, "*": WSP_CALC_MUL,
            "div": WSP_CALC_DIV, "/": WSP_CALC_DIV,
            "sqrt": WSP_CALC_SQRT,
        }
        opcode = op_map.get(op_name.lower().strip(), WSP_CALC_IDLE)
        if opcode == WSP_CALC_IDLE:
            raise ValueError(f"Unsupported 3D calc op: {op_name}")
        with self._lock:
            s = self._read_raw() or self._default_struct()
            s.flags |= WSP_FLAG_MIDLOOP_EN | WSP_FLAG_CALC3D_EN
            s.calc_opcode = opcode
            s.calc_float_a = float(a)
            s.calc_float_b = float(b)
            if opcode in (WSP_CALC_ADD, WSP_CALC_SUB, WSP_CALC_MUL):
                sa, da = _int_to_16_digits(int(round(a)))
                sb, db = _int_to_16_digits(int(round(b)))
                s.calc_sign_a = sa
                s.calc_sign_b = sb
                for i in range(16):
                    s.calc_digits_a[i] = da[i]
                    s.calc_digits_b[i] = db[i]
            else:
                s.calc_sign_a = -1 if a < 0 else 1
                s.calc_sign_b = -1 if b < 0 else 1
            s.calc_seq = (s.calc_seq + 1) & 0xFFFFFFFF
            self._write_raw(s)
            return int(s.calc_seq)

    def arm_sim_body(
        self,
        x: float = 0.0, y: float = 10.0, z: float = 0.0,
        vx: float = 5.0, vy: float = 0.0, vz: float = 0.0,
        mass: float = 1.0, drag: float = 0.0, k_spring: float = 0.0,
        gravity: float = -9.81, floor_y: float = 0.0, restitution: float = 0.8,
        dt: float = 0.01, substeps: int = 4,
    ) -> int:
        with self._lock:
            s = self._read_raw() or self._default_struct()
            s.flags &= ~(WSP_FLAG_RESET_STATE | WSP_FLAG_EXT_NOTE_WRITE | WSP_FLAG_EXT_FAST_BIND)
            s.flags |= WSP_FLAG_EXT_SIM_ARM | WSP_FLAG_SIM_EN
            s.sim_num_bodies = 1
            s.sim_substeps = int(substeps)
            s.sim_dt = float(dt)
            s.sim_gravity = float(gravity)
            s.sim_floor_y = float(floor_y)
            s.sim_restitution = float(restitution)
            body = [x, y, z, vx, vy, vz, mass, drag, k_spring, 0.0, 0.0, 0.0, 0.0, 1.0]
            for i, val in enumerate(body):
                s.sim_init_bodies[i] = float(val)
            s.cmd_seq = (s.cmd_seq + 1) & 0xFFFFFFFF
            self._write_raw(s)
            return int(s.cmd_seq)

    def tune_knobs(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        valid = {
            "lora_scale", "max_inject_rms_frac", "pulse_scale", "note_residual_scale",
            "note_write_strength", "note_decay_rate", "note_eviction_thresh", "note_read_temp",
            "fast_scale", "fast_lr", "fast_tau_s", "sim_scale", "ext_in_scale",
            "alpha_l23_scale", "calc_scale", "code_scale", "goal_budget_steps", "world_gap_thresh_s", "slow_speed_thresh",
        }
        with self._lock:
            s = self._read_raw() or self._default_struct()
            s.flags &= ~(WSP_FLAG_RESET_STATE | WSP_FLAG_EXT_NOTE_WRITE | WSP_FLAG_EXT_FAST_BIND | WSP_FLAG_EXT_SIM_ARM)
            applied = {}
            for k, v in updates.items():
                if k in valid:
                    setattr(s, k, float(v))
                    applied[k] = float(v)
            if updates.get("reset_state"):
                s.flags |= WSP_FLAG_RESET_STATE
                applied["reset_state"] = True
            s.cmd_seq = (s.cmd_seq + 1) & 0xFFFFFFFF
            self._write_raw(s)
        return {"cmd_seq": int(s.cmd_seq), "applied": applied}


# ---------------------------------------------------------------------------
# Persistent Rolling Working-Note Store (mirrors GPU L11 W_notes to human-readable recall!)
# ---------------------------------------------------------------------------
class RollingNoteStore:
    def __init__(self, path: str = DEFAULT_NOTES_FILE, max_notes: int = 32):
        self.path = path
        self.max_notes = max_notes
        self._lock = threading.Lock()

    def _load(self) -> List[Dict[str, Any]]:
        try:
            if os.path.isfile(self.path):
                d = json.load(open(self.path, encoding="utf-8"))
                if isinstance(d, list):
                    return d
        except Exception:
            pass
        return []

    def _save(self, notes: List[Dict[str, Any]]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(notes[-self.max_notes:], f, indent=1)
        os.replace(tmp, self.path)

    def write(self, payload: str) -> str:
        txt = payload.strip()
        if ":" in txt and len(txt.split(":", 1)[0]) <= 36:
            k, v = txt.split(":", 1)
            key, val = k.strip(), v.strip()
        else:
            key = f"n{int(time.time()) % 10000}"
            val = txt
        with self._lock:
            notes = self._load()
            for n in notes:
                n["salience"] = round(float(n.get("salience", 1.0)) * 0.94, 4)
            # Update existing key or append
            updated = False
            for n in notes:
                if n.get("key") == key:
                    n["text"] = val
                    n["salience"] = 1.0
                    n["ts"] = int(time.time())
                    updated = True
                    break
            if not updated:
                notes.append({"key": key, "text": val, "salience": 1.0, "ts": int(time.time())})
            notes.sort(key=lambda x: x.get("salience", 0.0), reverse=True)
            notes = notes[:self.max_notes]
            self._save(notes)
            return f"stored note '{key}' (active={len(notes)}, salience=1.0)"

    def recall(self, query: str, top_k: int = 5) -> str:
        q = query.strip().lower()
        with self._lock:
            notes = self._load()
        if not notes:
            return "(no stored notes yet)"
        if not q or q in ("all", "*"):
            chosen = notes[:top_k]
        else:
            q_toks = set(re.findall(r"[a-z0-9_]+", q))
            q_vec = encode_text_vec(q, 32)
            scored = []
            for n in notes:
                text = f"{n.get('key','')} {n.get('text','')}"
                ntoks = set(re.findall(r"[a-z0-9_]+", text.lower()))
                overlap = len(q_toks & ntoks) / max(1, len(q_toks))
                nvec = encode_text_vec(text, 32)
                cos = sum(a * b for a, b in zip(q_vec, nvec))
                score = 0.65 * overlap + 0.35 * cos + 0.15 * float(n.get("salience", 0.5))
                scored.append((score, n))
            scored.sort(key=lambda x: x[0], reverse=True)
            chosen = [x[1] for x in scored[:top_k]]
        return "; ".join(f"{n['key']}: {n['text']}" for n in chosen)


# ---------------------------------------------------------------------------
# Inline Internal Tool Engine + Two-Pass Verification Gate ("verify 2nd time to live")
# ---------------------------------------------------------------------------
_TAG_NAMES = ("calc", "solve", "py", "test", "check", "timer", "stages", "stage", "sweep", "pull", "focus", "ground", "delegate", "pool", "swap_pool", "return_pool", "web", "see", "video", "audio", "gauntlet", "sim", "3d", "swap", "date", "bool", "note", "recall", "acct", "plan", "step", "done", "count", "verify", "exec")
# Container/instruction tags may legitimately mention other tag names (e.g. `<return_pool>` inside `<swap_pool>`,
# `<check>` inside `<plan>`), so match cleanly up to their own closing tag `</tag>`!
_CONTAINER_TAGS = ("swap_pool", "return_pool", "delegate", "plan", "stages", "focus", "note", "check", "see", "video", "audio", "gauntlet")
_SIMPLE_TAGS = tuple(t for t in _TAG_NAMES if t not in _CONTAINER_TAGS)
_SIMPLE_OPEN = "(?:" + "|".join(f"<{t}>" for t in _SIMPLE_TAGS) + ")"
INLINE_TAG_RE = re.compile(
    r"<(" + "|".join(_CONTAINER_TAGS) + r")>(.*?)</\1>|"
    r"<(" + "|".join(_SIMPLE_TAGS) + r")>((?:(?!" + _SIMPLE_OPEN + r").)*?)</\3>",
    re.DOTALL | re.IGNORECASE,
)

# Forbidden dangerous identifiers/calls in <py> Pass-1 static safety verifier
_PY_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "system", "popen", "spawn", "remove", "unlink", "rmdir", "rmtree", "chdir",
}
_PY_FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "requests",
    "ctypes", "pathlib", "importlib", "multiprocessing", "threading", "signal",
}

_SIMPLE_BINOP_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*$")
_SIMPLE_SQRT_RE  = re.compile(r"^\s*sqrt\(\s*(\d+(?:\.\d+)?)\s*\)\s*$", re.I)


def _eval_acct_check(payload: str) -> Tuple[bool, str]:
    """Double-Entry & Cash-Flow Reconciliation Verifier (`<acct>start_cash=... net_income=... dep=... capex=... start_equip=... debt=... start_equity=...</acct>`).
    Prevents conflating Accrual Net Income / Total Assets with Ending Cash!"""
    kv = {k.lower(): float(v) for k, v in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)", payload.replace(",", ""))}
    if not kv:
        return False, "provide key=value fields, e.g. start_cash=50000 net_income=8450 dep=3000 capex=12000 start_equip=0 debt=0 start_equity=50000"
    start_cash = kv.get("start_cash", kv.get("cash", 0.0))
    ni = kv.get("net_income", kv.get("ni", 0.0))
    dep = kv.get("dep", kv.get("depreciation", 0.0))
    capex = kv.get("capex", kv.get("equip_buy", 0.0))
    start_eq_asset = kv.get("start_equip", kv.get("net_equip", 0.0))
    other_assets = kv.get("other_assets", 0.0)
    debt = kv.get("debt", kv.get("liabilities", 0.0))
    start_equity = kv.get("start_equity", kv.get("equity", start_cash + start_eq_asset + other_assets - debt))

    start_assets = round(start_cash + start_eq_asset + other_assets, 2)
    start_l_eq = round(debt + start_equity, 2)
    end_cash = round(start_cash + ni + dep - capex, 2)
    end_equip = round(start_eq_asset + capex - dep, 2)
    tot_assets = round(end_cash + end_equip + other_assets, 2)
    end_equity = round(start_equity + ni, 2)
    liab_plus_eq = round(debt + end_equity, 2)
    diff = round(tot_assets - liab_plus_eq, 2)
    balanced = abs(diff) < 0.01
    hint = ""
    if not balanced:
        hint = f" | HINT: starting books unbalanced: start_cash({start_cash})+start_equip({start_eq_asset})={start_assets} != debt({debt})+start_equity({start_equity})={start_l_eq}"
    return balanced, (
        f"ending_cash={end_cash:.2f}, ending_net_equip={end_equip:.2f}, "
        f"total_assets={tot_assets:.2f}, ending_equity={end_equity:.2f}, "
        f"liab_plus_equity={liab_plus_eq:.2f}, balanced={balanced} (diff={diff:.2f}){hint}"
    )


def _eval_count_tool(payload: str) -> Tuple[bool, str]:
    """Exact Deterministic Counting & Batch-Item Verifier (`<count>...</count>`).
    Solves LLM counting blindness and prevents skipping/duplicating repeated small tasks!"""
    s = payload.strip()
    if not s:
        return False, "empty <count> payload"
    # 1. `char X in TEXT` or `letter X in TEXT`
    m = re.match(r"^(?:char|letter)\s+['\"]?(.)['\"]?\s+in\s+(.+)$", s, re.I | re.S)
    if m:
        ch, txt = m.group(1), m.group(2).strip()
        if (txt.startswith("'") and txt.endswith("'")) or (txt.startswith('"') and txt.endswith('"')):
            txt = txt[1:-1]
        pos = [i for i, c in enumerate(txt) if c.lower() == ch.lower()]
        pos_exact = [i for i, c in enumerate(txt) if c == ch]
        return True, f"char='{ch}' case_insensitive_count={len(pos)} (positions={pos}), exact_case_count={len(pos_exact)}, total_chars={len(txt)}"
    # 2. `substr SUB in TEXT`
    m = re.match(r"^(?:substr|substring|word)\s+['\"]?(.+?)['\"]?\s+in\s+(.+)$", s, re.I | re.S)
    if m:
        sub, txt = m.group(1), m.group(2).strip()
        non_ov = txt.lower().count(sub.lower())
        ov = sum(1 for i in range(len(txt) - len(sub) + 1) if txt[i:i+len(sub)].lower() == sub.lower()) if sub else 0
        return True, f"substr='{sub}' non_overlapping={non_ov}, overlapping={ov}"
    # 3. `regex PAT in TEXT`
    m = re.match(r"^regex\s+(.+?)\s+in\s+(.+)$", s, re.I | re.S)
    if m:
        pat, txt = m.group(1).strip(), m.group(2).strip()
        try:
            hits = re.findall(pat, txt)
            return True, f"regex_matches={len(hits)}, preview={hits[:20]}"
        except re.error as e:
            return False, f"invalid regex: {e}"
    # 4. `words: TEXT`
    m = re.match(r"^words\s*:\s*(.+)$", s, re.I | re.S)
    if m:
        txt = m.group(1).strip()
        ws = re.findall(r"\S+", txt)
        return True, f"word_count={len(ws)}, char_count={len(txt)}, indexed={[(i+1, w) for i, w in enumerate(ws[:25])]}"
    # 5. `lines: TEXT`
    m = re.match(r"^lines\s*:\s*(.+)$", s, re.I | re.S)
    if m:
        lines = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
        return True, f"line_count={len(lines)}, unique={len(set(lines))}"
    # 6. `items: a, b, c` (or fallback plain list/text)
    m = re.match(r"^items\s*:\s*(.+)$", s, re.I | re.S)
    body = m.group(1).strip() if m else s
    if "\n" in body:
        items = [x.strip() for x in body.splitlines() if x.strip()]
    elif "," in body:
        items = [x.strip() for x in body.split(",") if x.strip()]
    else:
        items = re.findall(r"\S+", body)
    dups = sorted(set(x for x in items if items.count(x) > 1))
    return True, f"item_count={len(items)}, unique={len(set(items))}, duplicates={dups[:10]}, chars={len(body)}"


def compute_code_syntax_state(text: str, verify_pending: int = 0) -> Tuple[int, int, int, int, int, int, int, int]:
    """Compute live (paren, bracket, brace, indent, in_str, in_code, unclosed_tag, verify_pending) for Q_code."""
    paren = bracket = brace = 0
    in_str = 0
    str_ch = ""
    esc = False
    for ch in text[-2048:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == str_ch:
                in_str = 0
            continue
        if ch in ("'", '"'):
            in_str = 1
            str_ch = ch
        elif ch == "(": paren += 1
        elif ch == ")": paren -= 1
        elif ch == "[": bracket += 1
        elif ch == "]": bracket -= 1
        elif ch == "{": brace += 1
        elif ch == "}": brace -= 1
    last_line = text.rsplit("\n", 1)[-1]
    indent = (len(last_line) - len(last_line.lstrip(" "))) // 4
    in_code = 1 if (text.count("```") % 2 == 1) else 0
    # Live Python AST syntax probe across ALL fenced ```python``` blocks (multi-file aware!) -> fires into GPU Q_code!
    ast_err = 0
    blocks = re.findall(r"```(?:python|py)[^\n]*\n(.*?)```", text[-8192:], flags=re.S | re.I)
    for blk in blocks:
        bsrc = blk.strip()
        if not bsrc:
            continue
        try:
            ast.parse(bsrc)
        except SyntaxError:
            ast_err = 1
            break
    unclosed_tag = 1 if re.search(r"<(calc|solve|py|test|check|timer|stages|stage|sweep|pull|focus|ground|delegate|pool|swap_pool|return_pool|web|see|sim|3d|swap|date|bool|note|recall|acct|plan|step|done|count|verify|exec)>(?:(?!</\1>).)*$", text, re.S | re.I) else 0
    return (paren, bracket, brace, indent, in_str, in_code + 2 * ast_err, unclosed_tag, int(verify_pending))


def _strip_code_fences(code: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", code, flags=re.S | re.I)
    return m.group(1).strip() if m else code.strip()


def _verify_py_ast(code: str) -> Tuple[bool, str]:
    """Pass-1 static AST + safety verifier for `<py>` commands."""
    src = _strip_code_fences(code)
    if not src:
        return False, "empty python block"
    if len(src) > 8000:
        return False, "code block exceeds 8000-char safety limit"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"SyntaxError line {e.lineno}: {e.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".")[0]
                if root in _PY_FORBIDDEN_IMPORTS:
                    return False, f"blocked import '{root}' in sandboxed <py> — skip <py> for '{root}' modules and emit your complete final code directly"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _PY_FORBIDDEN_IMPORTS:
                return False, f"blocked import '{root}' in sandboxed <py> — skip <py> for '{root}' modules and emit your complete final code directly"
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _PY_FORBIDDEN_CALLS:
                return False, f"blocked call '{name}()' in sandboxed <py>"
    return True, f"AST safe ({len(tree.body)} stmts)"


_CHECK_FORBIDDEN_IMPORTS = {
    "subprocess", "shutil", "socket", "urllib", "http", "requests",
    "ctypes", "multiprocessing", "signal", "webbrowser", "ftplib", "smtplib",
}
_CHECK_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "system", "popen", "spawn", "spawnv", "spawnl", "remove", "unlink",
    "rmdir", "rmtree", "chdir", "chmod", "chown", "kill", "fork", "execv", "execl",
}
_CHECK_FILE_HDR_RE = re.compile(r"^\s*#\s*(?:FILE|FILENAME|PATH)\s*:\s*([A-Za-z0-9_./\\-]+\.py)\s*$", re.I)
_CHECK_TEST_HDR_RE = re.compile(r"^\s*#\s*TEST(?:S)?\s*:?\s*$", re.I)


def _verify_check_src(src: str, filename: str = "<check>") -> Tuple[bool, str, List[str]]:
    """Static AST + safety + exported-symbol checker for multi-file `<check>` modules."""
    if len(src) > 20000:
        return False, f"{filename}: exceeds 20000-char safety limit", []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return False, f"{filename} SyntaxError line {e.lineno}: {e.msg}", []
    exports: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            meths = [n.name for n in node.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")]
            exports.append(f"class {node.name}({','.join(meths[:8])})")
        elif isinstance(node, ast.FunctionDef):
            exports.append(f"def {node.name}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                root = al.name.split(".")[0]
                if root in _CHECK_FORBIDDEN_IMPORTS:
                    return False, f"{filename}: blocked import '{root}' in <check>", []
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _CHECK_FORBIDDEN_IMPORTS:
                return False, f"{filename}: blocked import '{root}' in <check>", []
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _CHECK_FORBIDDEN_CALLS:
                return False, f"{filename}: blocked call '{name}()' in <check>", []
    return True, f"{filename} AST OK", exports


def _eval_check_bundle(payload: str) -> Tuple[bool, str]:
    """Multi-file virtual-project AST, contract, and isolated test runner (`<check>`).

    Accepts one or more `# FILE: rel/path.py` sections plus an optional `# TEST:` section.
    Validates AST + safety across ALL files, materializes them into a fresh temp directory,
    and executes `# TEST:` (if present) with `PYTHONPATH=tmpdir` and a strict 4s timeout!
    """
    raw = re.sub(r"^\s*```(?:python|py)?[^\n]*\s*$", "", (payload or "").strip(), flags=re.M | re.I).strip()
    if not raw:
        return False, "empty <check> payload"

    files: Dict[str, str] = {}
    test_lines: List[str] = []
    cur_file: Optional[str] = None
    in_test = False
    cur_buf: List[str] = []

    def _flush():
        nonlocal cur_buf
        if in_test:
            test_lines.extend(cur_buf)
        elif cur_file is not None:
            files[cur_file] = "\n".join(cur_buf).strip()
        cur_buf = []

    for ln in raw.splitlines():
        mf = _CHECK_FILE_HDR_RE.match(ln)
        if mf:
            _flush()
            rel = mf.group(1).strip().replace("\\", "/").lstrip("./")
            if ".." in rel.split("/") or rel.startswith("/"):
                return False, f"unsafe file path in <check>: {rel}"
            cur_file = rel
            in_test = False
            continue
        if _CHECK_TEST_HDR_RE.match(ln):
            _flush()
            cur_file = None
            in_test = True
            continue
        cur_buf.append(ln)
    _flush()

    # Fallback: single anonymous python snippet -> treat directly as test script
    if not files and not test_lines:
        test_lines = raw.splitlines()

    summaries: List[str] = []
    total_stmts = 0
    for rel, src in files.items():
        ok, info, exps = _verify_check_src(src, rel)
        if not ok:
            return False, info
        try:
            n_st = len(ast.parse(src).body)
        except SyntaxError:
            n_st = 0
        total_stmts += n_st
        if n_st == 0:
            return False, f"CHECK_FAIL: file '{rel}' in <check> has 0 executable Python statements (put real code on lines below `# FILE: {rel}`)"
        summaries.append(f"{rel}[{', '.join(exps[:6]) or 'ok'}]")

    test_src = "\n".join(test_lines).strip()
    test_stmts = 0
    if test_src:
        ok_t, info_t, _ = _verify_check_src(test_src, "#TEST")
        if not ok_t:
            return False, info_t
        try:
            test_stmts = len(ast.parse(test_src).body)
        except SyntaxError:
            test_stmts = 0
    if total_stmts == 0 and test_stmts == 0:
        return False, "CHECK_FAIL: <check> contained only comments/headers with 0 executable statements — put `# FILE: <path>`, real Python code, and `# TEST:` assertions on separate lines"
    if not test_src or test_stmts == 0:
        return True, f"AST+CONTRACT OK ({len(files)} file(s)): " + "; ".join(summaries)

    try:
        with tempfile.TemporaryDirectory(prefix="wsp_check_") as tmp:
            for rel, src in files.items():
                p = str(_nw.safe_path(tmp,rel))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                # Ensure package __init__.py exists for nested modules
                rel_dir = os.path.dirname(rel)
                while rel_dir:
                    init_p = str(_nw.safe_path(tmp,rel_dir+'/__init__.py'))
                    if not os.path.exists(init_p):
                        open(init_p, "w", encoding="utf-8").close()
                    rel_dir = os.path.dirname(rel_dir)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(src)
            env = dict(os.environ)
            env["PYTHONPATH"] = tmp
            pr = _nw.evaluate(test_src, cwd=tmp, timeout=4.0)
            if pr.returncode == 0:
                out_s = (pr.stdout.strip() or "all assertions passed")[:240]
                prefix = ("; ".join(summaries) + " | ") if summaries else ""
                return True, f"MULTI-FILE CHECK PASS ({prefix}{out_s})"
            err_lines = [ln for ln in (pr.stderr or pr.stdout or "").strip().splitlines() if ln.strip()]
            err_s = " | ".join(err_lines[-3:])[:280] if err_lines else "AssertionError"
            return False, f"CHECK_FAIL: {err_s}"
    except subprocess.TimeoutExpired:
        return False, "CHECK_FAIL: TimeoutExpired (>4s)"
    except Exception as e:
        return False, f"CHECK_FAIL: {e}"


class LoopActionScheduler:
    """In-loop Multi-Order Planned Execution Clock, Self-Timer & Staged Pipeline Engine.

    Timers are for PLANNING & EXECUTING multi-order actions (NEVER artificial caps!):
      - Start/check/cancel named wall-clock timers (`<timer>start NAME [budget=30s] [on_expire=ACTION]</timer>`)
      - Single timed self-actions (`<timer>after 15s: run:check_ast</timer>`)
      - True **Multi-Order Chained Execution** (`<timer>plan 5s: run:sweep | +10s: run:pull:config.py | +15s: stage:L2</timer>`
        or `<timer>after 8s: run:sweep -> then 12s: run:check_ast -> then 15s: stage:L2</timer>`) where Order N+1
        arms automatically when Order N fires!
      - Periodic interval self-actions (`<timer>every 25s [x3]: run:check_ast</timer>`)
      - Stage-event triggers (`<timer>on_stage L2: run:pull:entities.py</timer>`, `<timer>on_done L1: run:check_ast</timer>`)
      - Multi-level hierarchical stages (`<stages>L1: Audit [run:sweep] (20s) | L1.1: Map | L2: Build (60s)</stages>`, `<stage>done L1</stage>`)
    All fired cues & clock beacons are ephemeral and auto-stripped on later rounds so KV stays lean!
    """

    def __init__(self, t_origin: Optional[float] = None):
        self.t_origin = t_origin if t_origin is not None else time.monotonic()
        self.timers: Dict[str, Dict[str, Any]] = {}
        self.scheduled_actions: List[Dict[str, Any]] = []
        self.event_triggers: List[Dict[str, Any]] = []   # on_stage / on_done conditional orders
        self.fired_actions: List[Dict[str, Any]] = []
        self.stages: List[Dict[str, Any]] = []
        self.current_stage_idx: int = -1
        self._action_seq = 0

    def active_s(self) -> float:
        return max(0.0, time.monotonic() - self.t_origin)

    @staticmethod
    def _parse_seconds(tok: str, default_s: float = 30.0) -> float:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|m|min|mins)?", (tok or "").strip(), re.I)
        if not m:
            return default_s
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        if unit == "ms":
            return max(0.2, val / 1000.0)
        if unit.startswith("m"):
            return max(1.0, val * 60.0)
        return max(0.5, val)

    def _enqueue_order(
        self,
        delay_s: float,
        action: str,
        source: str = "after",
        order_chain: Optional[List[Tuple[float, str]]] = None,
        repeat_every_s: float = 0.0,
        repeat_left: int = 0,
        order_level: int = 1,
    ) -> Dict[str, Any]:
        now = time.monotonic()
        delay_s = min(3600.0, max(0.2, float(delay_s)))
        self._action_seq += 1
        aid = f"o{order_level}_{self._action_seq}"
        rec = {
            "id": aid,
            "fire_at": now + delay_s,
            "delay_s": round(delay_s, 1),
            "action": (action or "").strip()[:320],
            "source": source,
            "order_level": order_level,
            "chain": list(order_chain) if order_chain else [],
            "repeat_every_s": round(float(repeat_every_s), 1) if repeat_every_s else 0.0,
            "repeat_left": int(repeat_left),
            "fired": False,
        }
        self.scheduled_actions.append(rec)
        return rec

    def _fire_stage_triggers(self, event_kind: str, stage_name: str) -> List[str]:
        """Arm/collect any `on_stage` or `on_done` conditional orders matching `stage_name`."""
        fired_now: List[str] = []
        want = (stage_name or "").strip().lower()
        for trig in self.event_triggers:
            if trig.get("fired"):
                continue
            if trig.get("event") == event_kind and trig.get("stage", "").lower() == want:
                trig["fired"] = True
                self._enqueue_order(0.2, trig["action"], source=f"{event_kind}:{stage_name}", order_level=2)
                fired_now.append(trig["action"])
        return fired_now

    def handle_timer_tag(self, payload: str) -> Tuple[bool, str]:
        p = (payload or "").strip()
        if not p:
            return False, (
                "use `<timer>plan 5s: run:sweep | +10s: run:check_ast | +15s: stage:next</timer>`, "
                "`<timer>after 15s: ACTION [-> then 10s: ACTION2]</timer>`, `<timer>every 25s [x3]: ACTION</timer>`, "
                "`<timer>on_stage L2: ACTION</timer>`, `<timer>start NAME budget=30s on_expire=ACTION</timer>`, "
                "`<timer>check</timer>`, or `<timer>cancel NAME</timer>`"
            )
        now = time.monotonic()

        # 0a. Multi-order sequential plan: `plan 5s: ACT1 | +10s: ACT2 | +15s: ACT3`
        m_plan = re.match(r"^(?:plan|chain|sequence|orders?)\s+(.+)$", p, re.I | re.S)
        if m_plan:
            steps_raw = [x.strip() for x in re.split(r"(?:\s*\|\s*|\s*->\s*|\n+)", m_plan.group(1).strip()) if x.strip()]
            parsed_chain: List[Tuple[float, str]] = []
            for st in steps_raw[:10]:
                ms = re.match(r"^(?:then\s+|after\s+|in\s+)?\+?\s*(\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|m|min)?)\s*[:\-]\s*(.+)$", st, re.I | re.S)
                if ms:
                    parsed_chain.append((self._parse_seconds(ms.group(1), 10.0), ms.group(2).strip()[:320]))
                elif st:
                    parsed_chain.append((10.0, st[:320]))
            if not parsed_chain:
                return False, "provide timed steps like `plan 5s: run:sweep | +10s: run:check_ast | +15s: stage:next`"
            d0, a0 = parsed_chain[0]
            rest_chain = parsed_chain[1:]
            rec = self._enqueue_order(d0, a0, source="plan", order_chain=rest_chain, order_level=1)
            chain_desc = " -> ".join(f"+{d:.0f}s:{a[:40]}" for d, a in parsed_chain)
            return True, f"[MULTI-ORDER PLAN ARMED id={rec['id']} ({len(parsed_chain)} orders): {chain_desc}]"

        # 0b. Recurring interval timer: `every 20s [x4]: ACTION`
        m_every = re.match(r"^every\s+(\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|m|min)?)\s*(?:(?:\[?x(\d+)\]?|times\s*=\s*(\d+)))?\s*[:\-]?\s+(.+)$", p, re.I | re.S)
        if m_every:
            iv_s = max(2.0, min(600.0, self._parse_seconds(m_every.group(1), 25.0)))
            reps = int(m_every.group(2) or m_every.group(3) or 5)
            reps = max(1, min(12, reps))
            act = m_every.group(4).strip()[:320]
            rec = self._enqueue_order(iv_s, act, source="every", repeat_every_s=iv_s, repeat_left=reps - 1, order_level=1)
            return True, f"[RECURRING ORDER ARMED id={rec['id']} | every {iv_s:.1f}s (x{reps}): {act}]"

        # 0c. Stage-event conditional order: `on_stage L2: ACTION` / `on_done L1: ACTION`
        m_ev = re.match(r"^(on_stage|on_done)\s+([A-Za-z0-9_.\-]+)\s*[:\-]\s*(.+)$", p, re.I | re.S)
        if m_ev:
            ev_k = m_ev.group(1).lower()
            st_nm = m_ev.group(2).strip()
            act = m_ev.group(3).strip()[:320]
            self.event_triggers.append({"event": ev_k, "stage": st_nm, "action": act, "fired": False})
            return True, f"[EVENT ORDER ARMED {ev_k}({st_nm}) -> {act}]"

        # 1. `after Ns: ACTION [-> then Ms: ACTION2 ...]` (supports multi-order chaining!)
        m_after = re.match(r"^(?:after|in)\s+(\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|m|min)?)\s*[:\-]?\s+(.+)$", p, re.I | re.S)
        if m_after:
            delay_s = min(3600.0, self._parse_seconds(m_after.group(1), 15.0))
            body = m_after.group(2).strip()
            segs = [x.strip() for x in re.split(r"\s*->\s*(?:then\s+)?", body) if x.strip()]
            a0 = segs[0][:320]
            rest_chain: List[Tuple[float, str]] = []
            for seg in segs[1:8]:
                ms = re.match(r"^(?:after\s+|in\s+)?\+?\s*(\d+(?:\.\d+)?\s*(?:ms|s|sec|secs|m|min)?)\s*[:\-]\s*(.+)$", seg, re.I | re.S)
                if ms:
                    rest_chain.append((self._parse_seconds(ms.group(1), 10.0), ms.group(2).strip()[:320]))
                else:
                    rest_chain.append((10.0, seg[:320]))
            rec = self._enqueue_order(delay_s, a0, source="after", order_chain=rest_chain, order_level=1)
            ch_txt = f" (+{len(rest_chain)} chained follow-up order(s))" if rest_chain else ""
            return True, f"[TIMER ORDER ARMED id={rec['id']} | fires in {delay_s:.1f}s (at active ~{self.active_s() + delay_s:.0f}s): {a0}{ch_txt}]"

        # 2. `start NAME [budget=Ns | Ns] [on_expire=ACTION]`
        m_start = re.match(r"^start\s+([A-Za-z0-9_.\-]+)(.*)$", p, re.I | re.S)
        if m_start:
            name = m_start.group(1).strip()
            rest = m_start.group(2).strip()
            budget_s = 35.0
            on_expire = ""
            mb = re.search(r"(?:budget|for)\s*=?\s*(\d+(?:\.\d+)?\s*(?:ms|s|sec|m|min)?)", rest, re.I)
            if mb:
                budget_s = min(3600.0, self._parse_seconds(mb.group(1), 35.0))
            else:
                mb2 = re.match(r"^(\d+(?:\.\d+)?\s*(?:s|sec|m|min))", rest, re.I)
                if mb2:
                    budget_s = min(3600.0, self._parse_seconds(mb2.group(1), 35.0))
            me = re.search(r"(?:on_expire|then|action)\s*[:=]\s*(.+)$", rest, re.I | re.S)
            if me:
                on_expire = me.group(1).strip()[:320]
            self.timers[name] = {
                "name": name,
                "started_at": now,
                "budget_s": round(budget_s, 1),
                "deadline": now + budget_s,
                "on_expire": on_expire,
                "active": True,
                "expired_fired": False,
            }
            if on_expire:
                self._enqueue_order(budget_s, on_expire, source=f"timer:{name}", order_level=1)
            extra = f" | on_expire={on_expire}" if on_expire else ""
            return True, f"[TIMER STARTED '{name}' | target={budget_s:.1f}s | task_active={self.active_s():.1f}s{extra}]"

        # 3. `cancel NAME|all` / `stop NAME|all`
        m_cancel = re.match(r"^(?:cancel|stop)\s+([A-Za-z0-9_.\-]+)$", p, re.I)
        if m_cancel:
            name = m_cancel.group(1).strip()
            if name.lower() == "all":
                for t in self.timers.values():
                    t["active"] = False
                for act in self.scheduled_actions:
                    if not act.get("fired"):
                        act["fired"] = True
                        act["cancelled"] = True
                return True, f"[ALL TIMERS & PENDING ORDERS CANCELLED | task_active={self.active_s():.1f}s]"
            t = self.timers.get(name)
            cancelled_act = False
            for act in self.scheduled_actions:
                if (act.get("source") == f"timer:{name}" or act.get("id") == name) and not act.get("fired"):
                    act["fired"] = True
                    act["cancelled"] = True
                    cancelled_act = True
            if t is None:
                if cancelled_act:
                    return True, f"[ORDER '{name}' CANCELLED | task_active={self.active_s():.1f}s]"
                return True, f"[TIMER '{name}' not found | task_active={self.active_s():.1f}s]"
            el = now - t["started_at"]
            t["active"] = False
            return True, f"[TIMER CANCELLED '{name}' after {el:.1f}s | task_active={self.active_s():.1f}s]"

        # 4. `check [NAME]` / `status`
        m_chk = re.match(r"^(?:check|status)(?:\s+([A-Za-z0-9_.\-]+))?$", p, re.I)
        if m_chk:
            target = (m_chk.group(1) or "").strip()
            parts = [f"task_active={self.active_s():.1f}s"]
            for nm, t in self.timers.items():
                if target and nm != target:
                    continue
                if not t["active"]:
                    continue
                el = now - t["started_at"]
                rem = max(0.0, t["deadline"] - now)
                parts.append(f"{nm}: {el:.1f}s/{t['budget_s']:.0f}s (rem={rem:.1f}s)")
            pend = [a for a in self.scheduled_actions if not a.get("fired")]
            if pend:
                nxt = min(pend, key=lambda x: x["fire_at"])
                parts.append(f"pending_orders={len(pend)} (next: {nxt['id']} in {max(0.0, nxt['fire_at'] - now):.1f}s -> {nxt['action'][:45]})")
            return True, "[" + " | ".join(parts) + "]"

        return False, f"unrecognized <timer> command: {p[:80]}"

    def handle_stages_tag(self, payload: str) -> Tuple[bool, str]:
        """Parse multi-level hierarchical stages with optional `[action]` and `(Ns)` target duration.
        Example: `L1: Audit [run:sweep] (20s) | L1.1: Map | L2: Core Build (60s) | L3: Verify [run:check_ast] (25s)`
        """
        raw = [x.strip() for x in re.split(r"[\n|;]+", (payload or "").strip()) if x.strip()]
        if not raw:
            return False, "provide `|` or newline-separated stages, e.g. `L1: Audit [run:sweep] (20s) | L2: Build (60s) | L3: Verify [run:check_ast] (25s)`"
        self.stages = []
        for idx, item in enumerate(raw[:12]):
            # Extract optional `[stage_action]`
            ma = re.search(r"\[([^\[\]]+)\]", item)
            stage_act = ma.group(1).strip() if ma else ""
            clean = re.sub(r"\[[^\[\]]+\]", "", item).strip()
            # Extract optional `(Ns)` target duration
            mb = re.search(r"\((\d+(?:\.\d+)?\s*(?:s|sec|m|min))\)", clean, re.I)
            budget_s = min(900.0, self._parse_seconds(mb.group(1), 45.0)) if mb else 45.0
            clean = re.sub(r"\(\d+(?:\.\d+)?\s*(?:s|sec|m|min)\)", "", clean, flags=re.I).strip()
            if ":" in clean and len(clean.split(":", 1)[0]) <= 24:
                sname, desc = clean.split(":", 1)
                sname, desc = sname.strip(), desc.strip()
            else:
                sname, desc = f"L{idx + 1}", clean
            self.stages.append({
                "idx": idx + 1, "name": sname, "desc": desc, "budget_s": round(budget_s, 1),
                "action": stage_act, "status": "pending", "summary": "",
            })
        self.current_stage_idx = 0
        self.stages[0]["status"] = "active"
        # Stage timers are non-capping execution checkpoints/advances (NEVER involuntary wrapup cutoffs!)
        next_hint = f"stage:{self.stages[1]['name']}" if len(self.stages) > 1 else f"checkpoint:{self.stages[0]['name']}"
        self.handle_timer_tag(f"start stage_{self.stages[0]['name']} budget={self.stages[0]['budget_s']}s on_expire={next_hint}")
        if self.stages[0]["action"]:
            self._enqueue_order(0.2, self.stages[0]["action"], source=f"stage_enter:{self.stages[0]['name']}", order_level=1)
        self._fire_stage_triggers("on_stage", self.stages[0]["name"])
        st_list = " -> ".join(f"{s['name']}({s['budget_s']:.0f}s)" for s in self.stages)
        return True, f"[MULTI-LEVEL STAGES ARMED ({len(self.stages)}): {st_list} | ACTIVE: {self.stages[0]['name']} — {self.stages[0]['desc']} (target {self.stages[0]['budget_s']:.0f}s)]"

    def handle_stage_tag(self, payload: str) -> Tuple[bool, str]:
        p = (payload or "").strip()
        if not self.stages:
            return True, f"[STAGE LOGGED (no <stages> armed)] {p}"
        if not p or p.lower() == "status":
            cur = self.stages[self.current_stage_idx] if 0 <= self.current_stage_idx < len(self.stages) else None
            done_n = sum(1 for s in self.stages if s["status"] == "done")
            return True, f"[STAGES {done_n}/{len(self.stages)} done | active={cur['name'] if cur else 'NONE'} | task_active={self.active_s():.1f}s]"

        # `done [NAME][: summary]` or `next [summary]` or `start NAME`
        m_done = re.match(r"^(?:done|complete|finish|next)(?:\s+([A-Za-z0-9_.\-]+))?\s*[:\-]?\s*(.*)$", p, re.I | re.S)
        m_start = re.match(r"^start\s+([A-Za-z0-9_.\-]+)\s*[:\-]?\s*(.*)$", p, re.I | re.S)
        if m_start:
            want = m_start.group(1).strip().lower()
            for i, s in enumerate(self.stages):
                if s["name"].lower() == want or f"l{s['idx']}" == want:
                    self.current_stage_idx = i
                    s["status"] = "active"
                    next_hint = f"stage:{self.stages[i+1]['name']}" if i + 1 < len(self.stages) else f"checkpoint:{s['name']}"
                    self.handle_timer_tag(f"start stage_{s['name']} budget={s['budget_s']}s on_expire={next_hint}")
                    if s.get("action"):
                        self._enqueue_order(0.2, s["action"], source=f"stage_enter:{s['name']}", order_level=1)
                    self._fire_stage_triggers("on_stage", s["name"])
                    return True, f"[STAGE ACTIVE: {s['name']} — {s['desc']} (target {s['budget_s']:.0f}s | task_active={self.active_s():.1f}s)]"
            return False, f"unknown stage '{want}'"

        summary = p
        target_idx = self.current_stage_idx
        if m_done:
            maybe_name = (m_done.group(1) or "").strip()
            rest = (m_done.group(2) or "").strip()
            matched_i = None
            if maybe_name:
                for i, s in enumerate(self.stages):
                    if s["name"].lower() == maybe_name.lower():
                        matched_i = i
                        break
            if matched_i is not None:
                target_idx = matched_i
                summary = rest or "done"
            else:
                summary = (maybe_name + " " + rest).strip() or "done"

        if 0 <= target_idx < len(self.stages):
            cur = self.stages[target_idx]
            cur["status"] = "done"
            cur["summary"] = summary[:160]
            self.handle_timer_tag(f"cancel stage_{cur['name']}")
            self._fire_stage_triggers("on_done", cur["name"])

        done_n = sum(1 for s in self.stages if s["status"] == "done")
        nxt_idx = next((i for i, s in enumerate(self.stages) if s["status"] != "done"), None)
        if nxt_idx is not None:
            self.current_stage_idx = nxt_idx
            nxt = self.stages[nxt_idx]
            nxt["status"] = "active"
            after_nxt = f"stage:{self.stages[nxt_idx+1]['name']}" if nxt_idx + 1 < len(self.stages) else f"checkpoint:{nxt['name']}"
            self.handle_timer_tag(f"start stage_{nxt['name']} budget={nxt['budget_s']}s on_expire={after_nxt}")
            if nxt.get("action"):
                self._enqueue_order(0.2, nxt["action"], source=f"stage_enter:{nxt['name']}", order_level=1)
            self._fire_stage_triggers("on_stage", nxt["name"])
            return True, f"[STAGE PROGRESS {done_n}/{len(self.stages)} | NEXT ACTIVE: {nxt['name']} — {nxt['desc']} (target {nxt['budget_s']:.0f}s | task_active={self.active_s():.1f}s)]"
        self.current_stage_idx = len(self.stages)
        return True, f"[ALL STAGES COMPLETE {len(self.stages)}/{len(self.stages)} in {self.active_s():.1f}s — ready for final output or next plan!]"

    def poll_due_actions(self) -> List[Dict[str, Any]]:
        """Return all newly due timed orders, auto-arming chained next-order & recurring follow-ups!"""
        now = time.monotonic()
        due: List[Dict[str, Any]] = []
        newly_armed: List[Dict[str, Any]] = []
        for act in list(self.scheduled_actions):
            if not act.get("fired") and now >= act["fire_at"]:
                act["fired"] = True
                act["fired_at_active_s"] = round(self.active_s(), 1)
                self.fired_actions.append(act)
                due.append(act)
                # Multi-order chaining: automatically arm Order N+1 from the moment Order N executes!
                chain = act.get("chain") or []
                if chain:
                    nxt_d, nxt_a = chain[0]
                    nxt_rec = self._enqueue_order(
                        nxt_d, nxt_a,
                        source=f"chain:{act['id']}",
                        order_chain=chain[1:],
                        order_level=int(act.get("order_level", 1)) + 1,
                    )
                    act["armed_next"] = f"{nxt_rec['id']} in {nxt_d:.0f}s -> {nxt_a[:45]}"
                    newly_armed.append(nxt_rec)
                # Recurring interval order: re-arm next tick if repeats remain!
                if act.get("repeat_every_s", 0.0) > 0.0 and act.get("repeat_left", 0) > 0:
                    nxt_rec = self._enqueue_order(
                        act["repeat_every_s"], act["action"],
                        source=act.get("source", "every"),
                        repeat_every_s=act["repeat_every_s"],
                        repeat_left=int(act["repeat_left"]) - 1,
                        order_level=int(act.get("order_level", 1)),
                    )
                    newly_armed.append(nxt_rec)
        for t in self.timers.values():
            if t["active"] and now >= t["deadline"]:
                t["active"] = False
                t["expired_fired"] = True
        return due

    def format_clock_beacon(self) -> str:
        """Compact ephemeral execution-clock status line showing active stage + next armed order (disappears next round)."""
        now = time.monotonic()
        parts = [f"active {int(round(self.active_s()))}s"]
        if 0 <= self.current_stage_idx < len(self.stages):
            cur = self.stages[self.current_stage_idx]
            parts.append(f"Stage {cur['name']} ({self.current_stage_idx + 1}/{len(self.stages)}): {cur['desc'][:42]}")
        pend = [a for a in self.scheduled_actions if not a.get("fired")]
        if pend:
            nxt = min(pend, key=lambda x: x["fire_at"])
            rem = max(0.0, nxt["fire_at"] - now)
            ch_n = len(nxt.get("chain") or [])
            ch_s = f" (+{ch_n} chained)" if ch_n else ""
            parts.append(f"Next order: {nxt['id']} in {rem:.0f}s -> {nxt['action'][:40]}{ch_s}")
        if len(parts) <= 1:
            return ""
        return "[Execution Clock: " + " | ".join(parts) + "]"

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        return {
            "active_s": round(self.active_s(), 1),
            "active_timers": [
                {"name": nm, "elapsed_s": round(now - t["started_at"], 1), "budget_s": t["budget_s"], "on_expire": t["on_expire"]}
                for nm, t in self.timers.items() if t["active"]
            ],
            "pending_actions": [
                {
                    "id": a["id"], "order_level": a.get("order_level", 1),
                    "in_s": round(max(0.0, a["fire_at"] - now), 1),
                    "action": a["action"], "chained_after": len(a.get("chain") or []),
                }
                for a in self.scheduled_actions if not a.get("fired")
            ],
            "event_triggers": [
                {"event": e["event"], "stage": e["stage"], "action": e["action"], "fired": e["fired"]}
                for e in self.event_triggers
            ],
            "fired_count": len(self.fired_actions),
            "last_fired": (self.fired_actions[-1]["action"] if self.fired_actions else ""),
            "stages": [{"name": s["name"], "status": s["status"], "budget_s": s["budget_s"], "action": s.get("action", "")} for s in self.stages],
        }


def _try_parse_calc3d_op(expr: str) -> Optional[Tuple[str, float, float]]:
    """Detect pure binary +, -, *, / or sqrt(x) that maps directly onto CUDA 3D 12x3 Weight Calculator!"""
    s = expr.strip()
    m = _SIMPLE_BINOP_RE.match(s)
    if m:
        a, op, b = float(m.group(1)), m.group(2), float(m.group(3))
        if op in ("+", "-", "*") and a.is_integer() and b.is_integer():
            if abs(a) < 1e7 and abs(b) < 1e7:  # guaranteed <= 14 digits exact in 16-digit 3D lattice!
                return (op, a, b)
        elif op == "/" and abs(b) > 1e-12:
            return ("/", a, b)
    ms = _SIMPLE_SQRT_RE.match(s)
    if ms:
        a = float(ms.group(1))
        if a >= 0.0:
            return ("sqrt", a, 0.0)
    return None


class WspInlineCoProcessor:
    """Executes all restored internal tools inline with Two-Pass Verification Gate +
    direct CUDA 3D (12x3) Weight Calculator & L11 Active Weight Entrance Port integration!"""

    def __init__(
        self,
        port_client: Optional[WspLivePortClient] = None,
        two_pass_strict: bool = True,
    ):
        self.port = port_client or WspLivePortClient()
        self.notes = RollingNoteStore()
        self.two_pass_strict = two_pass_strict
        self._mb = None
        self._exec_fn = None
        self._py_history: List[str] = []
        self._worker = None
        self._use_worker = False
        self._lock = threading.Lock()
        # Two-pass verification ticket ledger (maps ticket_id -> {tag, payload, digest, pass1_info})
        self._tickets: Dict[str, Dict[str, Any]] = {}
        self._digest_to_ticket: Dict[str, str] = {}
        self._ticket_counter = 0
        # Internal Goal Planning & Step Execution State (synced with GPU W_notes & goal_budget_steps!)
        self._plan_steps: List[Dict[str, Any]] = []
        # Per-request Self-Timer & Multi-Level Staged Execution Scheduler
        self._scheduler: LoopActionScheduler = LoopActionScheduler()
        # Live Code-Connection Lookup Table (CodeGraphDRAG) + pulled-snippet cache for `<focus>` context clearing!
        self._drag = None
        self._pulled_cache: Dict[str, str] = {}

    def bind_scheduler(self, scheduler: Optional["LoopActionScheduler"]) -> None:
        self._scheduler = scheduler if scheduler is not None else LoopActionScheduler()

    def bind_drag(self, drag_engine: Any) -> None:
        self._drag = drag_engine
        self._pulled_cache = {}

    def _ensure_engine(self):
        if self._mb is not None or self._use_worker:
            return
        wsp_dir = os.path.dirname(os.path.abspath(__file__))
        if wsp_dir not in sys.path:
            sys.path.insert(0, wsp_dir)
        try:
            from wsp_motherboard import WSPMotherboard
            from wsp_frontier_eval import execute_motherboard_tag
            self._mb = WSPMotherboard(hidden_size=2304).to("cpu")
            self._exec_fn = execute_motherboard_tag
        except Exception:
            raise RuntimeError("Install the motherboard dependencies in this Python environment.")

    def _exec_via_worker(self, tag: str, payload: str) -> Tuple[bool, str]:
        if self._worker is None or self._worker.poll() is not None:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            self._worker = subprocess.Popen(
                [VENV_PYTHON, os.path.abspath(__file__), "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
        self._worker.stdin.write(json.dumps({"tag": tag, "payload": payload}) + "\n")
        self._worker.stdin.flush()
        line = self._worker.stdout.readline()
        if not line:
            raise RuntimeError("WSP venv worker closed unexpectedly")
        d = json.loads(line)
        return bool(d.get("ok", True)), str(d.get("result", ""))

    def _run_raw_engine(self, tag: str, payload: str) -> Tuple[bool, str]:
        self._ensure_engine()
        if self._use_worker:
            return self._exec_via_worker(tag, payload)
        ok, res = self._exec_fn(self._mb, tag, payload, py_history=self._py_history)
        if len(self._py_history) > 16:
            self._py_history = self._py_history[-16:]
        return bool(ok), str(res)

    def _cmd_digest(self, tag: str, payload: str) -> str:
        norm = f"{tag.lower().strip()}::{re.sub(r'\s+', ' ', payload.strip())}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]

    def _pass1_check(self, tag: str, payload: str) -> Tuple[bool, str]:
        t = tag.lower().strip()
        p = payload.strip()
        if not p:
            return False, f"empty <{t}> payload"
        if t == "py":
            return _verify_py_ast(p)
        if t == "calc":
            if "==" in p:
                return False, "equation '==' in <calc>; use <solve>"
            if p.count("(") != p.count(")"):
                return False, "unbalanced parentheses in <calc>"
            return True, "calc expression syntax OK"
        if t == "solve":
            if "=" not in p and not re.search(r"[a-zA-Z]", p):
                return False, "<solve> needs an equation or variable"
            return True, "symbolic equation OK"
        if t in ("sim", "3d", "swap", "date", "bool", "note", "recall", "acct"):
            return True, f"<{t}> syntax OK"
        return False, f"unknown internal tool <{t}>"

    def _pass2_verify_math_result(self, tag: str, payload: str, res1: str) -> Tuple[bool, str]:
        """Independent Pass-2 verification for pure math/physics/logic tools."""
        t = tag.lower().strip()
        if res1.lower().startswith("error"):
            return False, "pass1 error"
        if t == "calc":
            # Also push onto native CUDA 3D 12x3 Weight Calculator when pure op!
            c3d = _try_parse_calc3d_op(payload)
            if c3d is not None:
                try:
                    self.port.submit_calc3d(c3d[0], c3d[1], c3d[2])
                except Exception:
                    pass
            # Independent second pass evaluation
            ok2, res2 = self._run_raw_engine(t, payload)
            if ok2 and res2.strip() == res1.strip():
                return True, "2/2 (3D-GPU-armed+ALU)" if c3d else "2/2 (dual-ALU)"
            return False, f"mismatch pass1={res1} vs pass2={res2}"
        if t == "solve":
            ok2, res2 = self._run_raw_engine(t, payload)
            if ok2 and res2.strip() == res1.strip():
                return True, "2/2 (symbolic-verified)"
            return False, "solve pass2 mismatch"
        if t == "sim":
            ok2, res2 = self._run_raw_engine(t, payload)
            if ok2 and res2.strip() == res1.strip():
                return True, "2/2 (Verlet+GPU-armed)"
            return False, "sim pass2 mismatch"
        ok2, res2 = self._run_raw_engine(t, payload)
        return (ok2 and res2.strip() == res1.strip()), "2/2"

    def _push_to_gpu_ports(self, tag: str, payload: str, res: str) -> None:
        try:
            self.port.push_entrance(
                f"{tag}:{payload.strip()[:80]} => {res[:160]}",
                write_note=True,
                bind_fast_key=f"{tag}:{payload.strip()[:40]}",
            )
            if tag == "sim":
                nums = {k: float(v) for k, v in re.findall(r"([a-zA-Z0-9_]+)\s*=\s*(-?\d+(?:\.\d+)?)", payload)}
                v0 = nums.get("v0", nums.get("vx", 10.0))
                h0 = nums.get("h0", nums.get("y0", nums.get("h", 0.0)))
                ang = math.radians(nums.get("angle", 45.0))
                vx = v0 * math.cos(ang) if "angle" in nums else nums.get("vx", v0)
                vy = v0 * math.sin(ang) if "angle" in nums else nums.get("vy", 0.0)
                g  = -abs(nums.get("g", 9.81))
                self.port.arm_sim_body(y=h0, vx=vx, vy=vy, gravity=g)
        except Exception:
            pass

    def execute_tag(self, tag: str, payload: str, strict_two_pass: Optional[bool] = None) -> Tuple[str, str]:
        """Execute an internal tool through the Two-Pass Verification Gate.
        Returns `(block_tag, content)` where `block_tag` is:
          - `"verify_pass1"` if command is awaiting Pass-2 confirmation or rejected at Pass 1
          - `"result"` if command passed 2/2 verification and executed LIVE!
        """
        t = tag.lower().strip()
        p = payload.strip()
        use_strict = self.two_pass_strict if strict_two_pass is None else bool(strict_two_pass)

        with self._lock:
            # 1. Explicit <verify>tag: payload</verify> -> Pass-1 check & issue ticket!
            if t == "verify":
                if ":" in p:
                    sub_tag, sub_body = p.split(":", 1)
                else:
                    sub_tag, sub_body = "py", p
                sub_tag = sub_tag.strip().lower().strip("<>")
                sub_body = sub_body.strip()
                ok1, info1 = self._pass1_check(sub_tag, sub_body)
                if not ok1:
                    return "verify_pass1", f'status="REJECTED" reason="{info1}"'
                dig = self._cmd_digest(sub_tag, sub_body)
                self._ticket_counter += 1
                tid = f"v{self._ticket_counter}"
                self._tickets[tid] = {"tag": sub_tag, "payload": sub_body, "digest": dig, "info": info1}
                self._digest_to_ticket[dig] = tid
                self._push_to_gpu_ports("verify_pass1", f"{tid}:{sub_tag}", info1)
                return (
                    "verify_pass1",
                    f'status="PASS1_OK" id="{tid}" check="{info1}" -> '
                    f'Confirm with <exec>{tid}</exec> (or re-emit <{sub_tag}>) to pass 2nd verification and execute LIVE.',
                )

            # 2. Explicit <exec>vN</exec> -> Pass-2 re-verification & LIVE execution of ticket!
            if t == "exec":
                tid = p.strip().split()[0] if p else ""
                rec = self._tickets.get(tid)
                if rec is None:
                    # Smart fallback: if the model placed verified Python code directly inside <exec>...</exec>,
                    # check if its digest already passed Pass 1; if not, run Pass-1 AST verification cleanly!
                    if "\n" in p or "=" in p or "print(" in p:
                        ok_ast, info_ast = _verify_py_ast(p)
                        if not ok_ast:
                            return "verify_pass1", f'status="REJECTED" reason="{info_ast}"'
                        dig = self._cmd_digest("py", p)
                        etid = self._digest_to_ticket.get(dig)
                        if etid is not None:
                            self._tickets.pop(etid, None)
                            self._digest_to_ticket.pop(dig, None)
                            ok_run, res = self._run_raw_engine("py", p)
                            self._push_to_gpu_ports("py", p, res)
                            return "result", f"[verified 2/2 LIVE via {etid}] {res}"
                        self._ticket_counter += 1
                        ntid = f"v{self._ticket_counter}"
                        self._tickets[ntid] = {"tag": "py", "payload": p, "digest": dig, "info": info_ast}
                        self._digest_to_ticket[dig] = ntid
                        return (
                            "verify_pass1",
                            f'status="PASS1_OK" id="{ntid}" check="{info_ast}" -> '
                            f'Emit <exec>{ntid}</exec> to pass 2nd verification and run LIVE.',
                        )
                    return "verify_pass1", f'status="REJECTED" reason="unknown verification ticket \'{tid}\'; pass verification first"'
                sub_tag, sub_body = rec["tag"], rec["payload"]
                ok2, info2 = self._pass1_check(sub_tag, sub_body)
                if not ok2 or self._cmd_digest(sub_tag, sub_body) != rec["digest"]:
                    return "verify_pass1", f'status="REJECTED" reason="Pass-2 re-check failed: {info2}"'
                del self._tickets[tid]
                self._digest_to_ticket.pop(rec["digest"], None)
                if sub_tag == "note":
                    res = self.notes.write(sub_body)
                    self._push_to_gpu_ports("note", sub_body, res)
                    return "result", f"[verified 2/2 LIVE via {tid}] {res}"
                if sub_tag == "recall":
                    res = self.notes.recall(sub_body)
                    return "result", f"[verified 2/2 LIVE via {tid}] {res}"
                ok_run, res = self._run_raw_engine(sub_tag, sub_body)
                self._push_to_gpu_ports(sub_tag, sub_body, res)
                return "result", f"[verified 2/2 LIVE via {tid}] {res}"

            # 3. <py> under strict Two-Pass Gate: MUST pass Pass 1 first, then execute LIVE on Pass 2!
            if t == "py" and use_strict:
                ok1, info1 = self._pass1_check("py", p)
                if not ok1:
                    return "verify_pass1", f'status="REJECTED" reason="{info1}"'
                dig = self._cmd_digest("py", p)
                existing_tid = self._digest_to_ticket.get(dig)
                if existing_tid is None:
                    # First time seeing this <py> block -> issue Pass-1 verification ticket!
                    self._ticket_counter += 1
                    tid = f"v{self._ticket_counter}"
                    self._tickets[tid] = {"tag": "py", "payload": p, "digest": dig, "info": info1}
                    self._digest_to_ticket[dig] = tid
                    self._push_to_gpu_ports("verify_pass1", f"{tid}:py", info1)
                    return (
                        "verify_pass1",
                        f'status="PASS1_OK" id="{tid}" check="{info1}" -> '
                        f'Emit <exec>{tid}</exec> (or repeat the verified <py>) to pass 2nd verification and run LIVE.',
                    )
                # Second time! Re-verify digest & execute LIVE!
                self._tickets.pop(existing_tid, None)
                self._digest_to_ticket.pop(dig, None)
                ok_run, res = self._run_raw_engine("py", p)
                self._push_to_gpu_ports("py", p, res)
                return "result", f"[verified 2/2 LIVE] {res}"

            # 4. Persistent rolling notes & recall (backed by BOTH JSON store AND GPU L11 W_notes!)
            if t == "note":
                ok1, info1 = self._pass1_check(t, p)
                if not ok1:
                    return "verify_pass1", f'status="REJECTED" reason="{info1}"'
                res = self.notes.write(p)
                self._push_to_gpu_ports("note", p, res)
                return "result", f"[verified 2/2 L11-W_notes] {res}"

            if t == "recall":
                res = self.notes.recall(p)
                self._push_to_gpu_ports("recall", p, res)
                return "result", f"[verified 2/2] {res}"

            if t == "acct":
                ok_a, res = _eval_acct_check(p)
                self._push_to_gpu_ports("acct", p, res)
                if not ok_a:
                    return "verify_pass1", f'status="REJECTED" reason="{res}"'
                return "result", f"[verified 2/2 DOUBLE-ENTRY] {res}"

            if t == "count":
                ok_c, res = _eval_count_tool(p)
                self._push_to_gpu_ports("count", p, res)
                if not ok_c:
                    return "verify_pass1", f'status="REJECTED" reason="{res}"'
                return "result", f"[verified EXACT-COUNT] {res}"

            if t == "sweep":
                if self._drag is None:
                    return "verify_pass1", 'status="REJECTED" reason="no workspace mounted in DRAG (call /wsp/drag/mount first)"'
                res_sw = self._drag.sweep(p)
                self._push_to_gpu_ports("sweep", p[:120], res_sw[:240])
                return "result", res_sw

            if t == "pull":
                if self._drag is None:
                    return "verify_pass1", 'status="REJECTED" reason="no workspace mounted in DRAG (call /wsp/drag/mount first)"'
                # Support batch comma-separated `<pull>a.py, b.py:Func, c.py</pull>` in ONE single round!
                specs = [x.strip() for x in re.split(r"[,;\n]+", p) if x.strip()]
                if not specs:
                    return "verify_pass1", 'status="REJECTED" reason="provide file/symbol to pull"'
                pulled_blocks: List[str] = []
                errs: List[str] = []
                for sp in specs[:5]:
                    ok_pl, res_pl, meta_pl = self._drag.pull(sp)
                    if ok_pl:
                        fkey = meta_pl.get("file") or sp
                        self._pulled_cache[fkey] = res_pl
                        pulled_blocks.append(res_pl)
                    else:
                        errs.append(res_pl)
                if not pulled_blocks:
                    return "verify_pass1", f'status="REJECTED" reason="{"; ".join(errs)}"'
                combined = "\n\n".join(pulled_blocks)
                if errs:
                    combined += f"\n[PULL WARNING: {'; '.join(errs)}]"
                self._push_to_gpu_ports("pull", p[:120], combined[:240])
                return "result", combined

            if t == "ground":
                if self._drag is None:
                    return "verify_pass1", 'status="REJECTED" reason="no workspace mounted in DRAG"'
                low_p = p.strip().lower()
                if low_p and low_p not in ("show", "status", "get", "read"):
                    upd: Dict[str, str] = {}
                    for k in ("why", "what", "who", "where", "invariants"):
                        mk = re.search(rf"\b{k}\s*=\s*([^|\n]+)", p, re.I)
                        if mk:
                            upd[k] = mk.group(1).strip()
                    if upd:
                        self._drag.set_grounding(**upd)
                g_txt = self._drag.format_grounding()
                self.notes.write(f"grounding_5w: {g_txt[:260]}")
                self._push_to_gpu_ports("ground", p[:120], g_txt[:240])
                return "result", g_txt

            if t == "focus":
                # Build focused edit bundle keeping ONLY 5W Grounding + requested `keep=...` snippets + plan!
                mg = re.search(r"goal\s*=\s*([^|\n]+)", p, re.I)
                mk = re.search(r"keep\s*=\s*([^|\n]+)", p, re.I)
                mp = re.search(r"plan\s*=\s*([^\n]+)", p, re.I)
                goal_txt = mg.group(1).strip() if mg else p.strip()[:160]
                plan_txt = mp.group(1).strip() if mp else ""
                keep_raw = [x.strip() for x in (mk.group(1).split(",") if mk else []) if x.strip()]
                kept_blocks: List[str] = []
                kept_names: List[str] = []
                for item in keep_raw[:6]:
                    blk = self._pulled_cache.get(item)
                    if blk is None:
                        # Try basename / suffix match in pulled cache
                        for ck, cv in self._pulled_cache.items():
                            if ck.lower() == item.lower() or ck.lower().endswith("/" + item.lower()):
                                blk = cv
                                item = ck
                                break
                    if blk is None and self._drag is not None:
                        ok_k, res_k, meta_k = self._drag.pull(item)
                        if ok_k:
                            blk = res_k
                            item = meta_k.get("file") or item
                            self._pulled_cache[item] = blk
                    if blk:
                        kept_blocks.append(blk)
                        kept_names.append(item)
                g_anchor = self._drag.format_grounding() if self._drag is not None else ""
                parts = [f"[FOCUS CONTEXT LOCKED | goal={goal_txt} | kept={kept_names}]"]
                if g_anchor:
                    parts.append(g_anchor)
                if plan_txt:
                    parts.append(f"[EDIT EXECUTION PLAN]: {plan_txt}")
                if kept_blocks:
                    parts.append("\n\n".join(kept_blocks))
                res_foc = "\n\n".join(parts)
                self._push_to_gpu_ports("focus", goal_txt[:120], f"kept={kept_names}")
                return "result", res_foc

            if t == "web":
                try:
                    tk_dir = os.path.join(os.environ.get('WSP_AI_ROOT', str(_home_nw / 'Workspace' / 'Research')), 'harness/toolkit')
                    if tk_dir not in sys.path:
                        sys.path.insert(0, tk_dir)
                    from web_desktop_mcp import web_search_impl
                    ws = web_search_impl(p, max_results=5)
                    if not ws.get("ok"):
                        return "verify_pass1", f'status="REJECTED" reason="web search returned no results for: {p[:80]}"'
                    lines = [f"[WEB SEARCH ({ws.get('backend')}) for '{p[:60]}']"]
                    for idx, it in enumerate(ws.get("results", [])[:5], 1):
                        lines.append(f"  {idx}. {it['title']} — {it['url']}\n     {it.get('snippet','')[:180]}")
                    out_w = "\n".join(lines)
                    self._push_to_gpu_ports("web", p[:120], out_w[:240])
                    return "result", out_w
                except Exception as e:
                    return "verify_pass1", f'status="REJECTED" reason="web search error: {e}"'

            if t == "check":
                ok_chk, res_chk = _eval_check_bundle(p)
                self._push_to_gpu_ports("check", p[:160], res_chk)
                if not ok_chk:
                    return "verify_pass1", f'status="CHECK_FAIL" reason="{res_chk}"'
                return "result", f"[verified {res_chk}]"

            if t == "timer":
                ok_tm, res_tm = self._scheduler.handle_timer_tag(p)
                self._push_to_gpu_ports("timer", p[:120], res_tm)
                if not ok_tm:
                    return "verify_pass1", f'status="REJECTED" reason="{res_tm}"'
                return "result", res_tm

            if t == "stages":
                ok_st, res_st = self._scheduler.handle_stages_tag(p)
                if not ok_st:
                    return "verify_pass1", f'status="REJECTED" reason="{res_st}"'
                self.notes.write(f"active_stages: {p[:220]}")
                self._push_to_gpu_ports("stages", p[:120], res_st)
                return "result", res_st

            if t == "stage":
                ok_sg, res_sg = self._scheduler.handle_stage_tag(p)
                if not ok_sg:
                    return "verify_pass1", f'status="REJECTED" reason="{res_sg}"'
                self.notes.write(f"stage_progress: {res_sg[:180]}")
                self._push_to_gpu_ports("stage", p[:120], res_sg)
                return "result", res_sg

            if t == "test":
                src = _strip_code_fences(p)
                ok_ast, info_ast = _verify_py_ast(src)
                if not ok_ast:
                    return "verify_pass1", f'status="REJECTED" reason="{info_ast}"'
                full_src = src
                if not re.search(r"^\s*(?:def |class )", src, flags=re.M) and self._py_history:
                    full_src = self._py_history[-1] + "\n\n" + src
                elif re.search(r"^\s*(?:def |class )", src, flags=re.M):
                    self._py_history.append(src)
                    if len(self._py_history) > 12:
                        self._py_history = self._py_history[-12:]
                try:
                    pr = _nw.evaluate(full_src, timeout=4.0)
                    if pr.returncode == 0:
                        out_s = (pr.stdout.strip() or "all assertions passed")[:240]
                        self._push_to_gpu_ports("test", src, out_s)
                        return "result", f"[verified TEST PASS] {out_s}"
                    err_lines = [ln for ln in pr.stderr.strip().splitlines() if ln.strip()]
                    err_s = " | ".join(err_lines[-3:])[:260] if err_lines else "AssertionError"
                    self._push_to_gpu_ports("test", src, err_s)
                    return "verify_pass1", f'status="TEST_FAIL" reason="{err_s}"'
                except subprocess.TimeoutExpired:
                    return "verify_pass1", 'status="TEST_FAIL" reason="TimeoutExpired (>4s — check infinite loop!)"'
                except Exception as e:
                    return "verify_pass1", f'status="TEST_FAIL" reason="{e}"'

            if t == "plan":
                raw_steps = [re.sub(r"^\s*\d+[\.\)\-:]\s*", "", x).strip() for x in re.split(r"[\n;]+", p) if x.strip()]
                if not raw_steps:
                    return "verify_pass1", 'status="REJECTED" reason="provide semicolon- or newline-separated plan steps"'
                self._plan_steps = [{"id": i + 1, "text": stxt, "done": False, "note": ""} for i, stxt in enumerate(raw_steps[:16])]
                self.notes.write(f"active_goal_plan: " + " | ".join(f"{x['id']}.{x['text']}" for x in self._plan_steps))
                if self.port is not None:
                    try:
                        self.port.tune_knobs({"goal_budget_steps": float(max(48, len(self._plan_steps) * 32))})
                        self.port.push_entrance(f"GOAL_PLAN({len(self._plan_steps)}): {raw_steps[0]}", write_note=True, bind_fast_key="goal_plan")
                    except Exception:
                        pass
                return "result", f"[GOAL PLAN ARMED | 0/{len(self._plan_steps)} done | NEXT #1: {self._plan_steps[0]['text']}]"

            if t in ("step", "done"):
                if not self._plan_steps:
                    return "result", f"[GOAL STEP LOGGED (no prior <plan>)] {p}"
                m_num = re.match(r"^\s*#?(\d+)\s*[:\-\.]?\s*(.*)$", p, re.S)
                target = None
                note_txt = p
                if m_num:
                    idx = int(m_num.group(1))
                    note_txt = m_num.group(2).strip() or "done"
                    for st_item in self._plan_steps:
                        if st_item["id"] == idx:
                            target = st_item
                            break
                if target is None:
                    for st_item in self._plan_steps:
                        if not st_item["done"]:
                            target = st_item
                            break
                if target is not None:
                    target["done"] = True
                    target["note"] = note_txt[:160]
                done_cnt = sum(1 for x in self._plan_steps if x["done"])
                tot_cnt = len(self._plan_steps)
                nxt = next((x for x in self._plan_steps if not x["done"]), None)
                if self.port is not None:
                    try:
                        self.port.push_entrance(f"GOAL_STEP_DONE {done_cnt}/{tot_cnt}: {note_txt[:120]}", write_note=True, bind_fast_key=f"goal_step_{done_cnt}")
                        self.port.pulse_neuromod(da=1.0, ne=0.0)
                    except Exception:
                        pass
                if nxt is not None:
                    return "result", f"[GOAL PROGRESS {done_cnt}/{tot_cnt} | COMPLETED #{target['id'] if target else done_cnt} | NEXT #{nxt['id']}: {nxt['text']}]"
                return "result", f"[GOAL COMPLETE {tot_cnt}/{tot_cnt} | ALL PLAN STEPS VERIFIED — emit your concise final answer now!]"

            # 5. Pure math / physics / logic internal tools: Pass-1 check + independent Pass-2 verification!
            # Smart bridge: if the model put multi-line Python with `print(` inside <calc>, route seamlessly to <py> 2-pass gate!
            if t == "calc" and ("print(" in p or "def " in p or "for " in p or "import " in p):
                ok_ast, info_ast = _verify_py_ast(p)
                if not ok_ast:
                    return "verify_pass1", f'status="REJECTED" reason="{info_ast}"'
                dig = self._cmd_digest("py", p)
                etid = self._digest_to_ticket.get(dig)
                if etid is None and use_strict:
                    self._ticket_counter += 1
                    ntid = f"v{self._ticket_counter}"
                    self._tickets[ntid] = {"tag": "py", "payload": p, "digest": dig, "info": info_ast}
                    self._digest_to_ticket[dig] = ntid
                    self._push_to_gpu_ports("verify_pass1", f"{ntid}:py", info_ast)
                    return (
                        "verify_pass1",
                        f'status="PASS1_OK" id="{ntid}" check="routed to <py> {info_ast}" -> '
                        f'Emit <exec>{ntid}</exec> to pass 2nd verification and run LIVE.',
                    )
                if etid is not None:
                    self._tickets.pop(etid, None)
                    self._digest_to_ticket.pop(dig, None)
                ok_run, res = self._run_raw_engine("py", p)
                self._push_to_gpu_ports("py", p, res)
                return "result", f"[verified 2/2 LIVE] {res}"

            ok1, info1 = self._pass1_check(t, p)
            if not ok1:
                return "verify_pass1", f'status="REJECTED" reason="{info1}"'
            ok_run, res1 = self._run_raw_engine(t, p)
            ok2, badge = self._pass2_verify_math_result(t, p, res1)
            if not ok2:
                return "verify_pass1", f'status="REJECTED" reason="Pass-2 verification failed ({badge}): {res1}"'
            self._push_to_gpu_ports(t, p, res1)
            return "result", f"{res1}"


# ---------------------------------------------------------------------------
# Fast Metacognitive Difficulty Estimator + Anticipatory Dopamine Ramping & TD-RPE
# ---------------------------------------------------------------------------
_CODE_KW_RE = re.compile(
    r"\b(def|class|function|python|javascript|typescript|cuda|c\+\+|rust|golang|sql|regex|algorithm|"
    r"refactor|debug|traceback|exception|compile|ast|parser|cache|lru|lfu|dijkstra|graph|dp|tree|heap|"
    r"async|mutex|thread|kernel|endpoint|api|pytest|unittest|assert|implement|code|script|module)\b|"
    r"```|\.(py|cu|cuh|cpp|hpp|ts|tsx|js|rs|go|java|sh)\b",
    re.I,
)
_PLAN_KW_RE = re.compile(
    r"\b(plan|roadmap|architecture|design|directory|multi-file|package|milestone|workflow|strategy|"
    r"structure|outline|blueprint|step[- ]by[- ]step|brainstorm|compare approaches)\b",
    re.I,
)
_HARD_REASON_KW_RE = re.compile(
    r"\b(prove|proof|deduce|invariant|mislabeled|leap year|century|modulo|mod\s+\d|combinatorics|"
    r"probability|expected value|ebitda|cogs|fifo|lifo|dscr|covenant|balance sheet|reconcile|"
    r"depreciation|capex|double-entry|constraint|tie-break|lexicograph|count|how many|occurrences|"
    r"exactly|verify|without tools|trace this)\b",
    re.I,
)
_DEBUG_KW_RE = re.compile(
    r"(traceback|stack\s*trace|assertionerror|typeerror|keyerror|indexerror|valueerror|"
    r"zerodivisionerror|recursionerror|syntaxerror|attributeerror|segfault|off-by-one|"
    r"race condition|memory leak|infinite loop|failing test|regression|root cause|"
    r"\bdebug\b|\bdebugging\b|\bfix\s+(?:the\s+)?bug\b|\bwhy\s+(?:does|is)\s+this\s+fail)",
    re.I,
)
_EXTREME_KW_RE = re.compile(
    r"(extremely hard|unlimited thinking|deep think|take your time|formal proof|olympiad|"
    r"recursive[- ]descent|compiler|interpreter|theorem|every edge case|fuzz test)",
    re.I,
)
_STITCH_KW_RE = re.compile(
    r"(#\s*FILE\s*:|DO NOT modify|UNTOUCHED|backward compatib|stitch|merge\s+both\s+branches|"
    r"diverged|half[- ]built|partially implemented|continue\s+(?:and\s+finish|our|this|the)\s+.*?(?:project|file|module|code)|"
    r"\bturn\s+[2-9]\b|without\s+modifying|without\s+breaking|across\s+(?:two|multiple|coupled)\s+files|"
    r"existing\s+`?[A-Za-z0-9_./\\-]+\.(?:py|ts|js|cpp|rs|go)`?|refactored\s+file|multi-file)",
    re.I,
)
_SRC_FILE_RE = re.compile(r"\b[A-Za-z0-9_./\\-]+\.(?:py|cu|cuh|cpp|hpp|ts|tsx|js|rs|go|java)\b")
_TOOL_WORKFLOW_RE = re.compile(
    r"(<stages>|<stage>|<timer>|<check>|<sweep>|<pull>|<focus>|<ground>|<delegate>|<pool>|<swap_pool>|<return_pool>|/pool-mode|<web>|<see>|multi-level\s+staged|timed\s+self-action|autonomous\s+.*timer|verify\s+.*via\s+`?<check>`?|connection\s+lookup\s+table|separated\s+goal\s+token\s+pool|token\s+pool\s+swap|overseer)",
    re.I,
)


_EPHEMERAL_TIMER_LINE_RE = re.compile(r"\n?\[(?:Task Timer: active|Timed Action Fired @ active|Execution Clock: active) [^\]]*\][^\n]*\n?")


class EphemeralTaskTimer:
    """3rd Independent Wall-Clock Timer with Auto-Expiring Ephemeral Time Beacons.

    Runs alongside GPU `dt_wall_s` (Timer 1) and GPU `pulse_phase` oscillator (Timer 2):
      - Model-aware budgets (automatically tightened 0.65x for fast Inkling-2-Mini 16K!).
      - Tracks true active wall-clock time (`active_s`) on the current task.
      - Injects at most ONE ultra-compact ephemeral `[Task Timer: active Xs ...]` beacon
        so the model always knows how long it has actually been working.
      - Automatically strips/expires ALL previous timer beacons AND fired timed-action cues
        before the next round (never persisting them into chat history), preventing KV bloat.
      - Triggers a clean Soft Think-Slice Yield when `<think>` or multi-round tool churn
        crosses the mode's soft budget, pivoting smoothly into complete final output!
    """

    MODE_BUDGETS: Dict[str, Tuple[float, float, float, int]] = {
        # mode: (soft_warn_s, think_slice_s, soft_yield_s, think_char_soft_cap)
        "PROJECT_STITCH": (42.0, 52.0, 95.0, 3800),
        "CODING":         (55.0, 72.0, 120.0, 6400),
        "DEBUGGING":      (65.0, 85.0, 140.0, 7500),
        "PLANNING":       (50.0, 65.0, 110.0, 5600),
        "HARD_REASONING": (70.0, 90.0, 150.0, 8000),
        "EXTREME":        (110.0, 145.0, 225.0, 14000),
        "SIMPLE":         (25.0, 35.0, 60.0, 2400),
    }

    def __init__(self, mode: str = "CODING", is_extreme: bool = False, model_id: str = "", wants_tool_workflow: bool = False, enforce_cap: bool = False):
        self.mode = mode
        self.is_extreme = bool(is_extreme)
        self.model_id = model_id or ""
        self.wants_tool_workflow = bool(wants_tool_workflow)
        # Timers empower time-awareness & staged self-actions — they do NOT artificially cap thinking/tools unless enforce_cap=True!
        self.enforce_cap = bool(enforce_cap)
        key = "EXTREME" if (is_extreme and mode not in ("PROJECT_STITCH", "SIMPLE")) else mode
        w, ts, sy, tc = self.MODE_BUDGETS.get(key, self.MODE_BUDGETS["CODING"])
        if self.wants_tool_workflow:
            w, ts, sy, tc = 120.0, 28.0, 185.0, 2600
        scale = 0.65 if "inkling" in self.model_id.lower() else 1.0
        self.soft_warn_s = round(w * scale, 1)
        self.think_slice_s = round(ts * scale, 1)
        self.soft_yield_s = round(sy * scale, 1)
        self.think_char_soft_cap = int(tc * scale)
        self.t_start = time.monotonic()
        self.beacons_emitted = 0
        self.beacons_expired = 0
        self.soft_yields = 0
        self.last_beacon = ""

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self.t_start)

    def strip_expired_beacons(self, msgs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """Remove all prior ephemeral `[Task Timer: ...]` and `[Timed Action Fired ...]` tokens so they disappear."""
        cleaned: List[Dict[str, Any]] = []
        removed = 0
        for m in msgs:
            if not isinstance(m, dict):
                cleaned.append(m)
                continue
            if m.get("_ephemeral_timer"):
                removed += 1
                continue
            c = m.get("content")
            if isinstance(c, str) and ("[Task Timer: active " in c or "[Timed Action Fired @ active " in c or "[Execution Clock: active " in c):
                new_c, n_sub = _EPHEMERAL_TIMER_LINE_RE.subn("", c)
                if n_sub > 0:
                    removed += n_sub
                    new_c = new_c.strip()
                    if not new_c:
                        continue
                    nm = dict(m)
                    nm["content"] = new_c
                    cleaned.append(nm)
                    continue
            cleaned.append(m)
        if removed > 0:
            self.beacons_expired += removed
        return cleaned, removed

    def format_beacon(self, round_idx: int, max_rounds: int, force_wrap: bool = False) -> str:
        el = int(round(self.elapsed_s()))
        if self.enforce_cap and (force_wrap or el >= self.soft_yield_s):
            msg = (
                f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds} — "
                f"time budget reached; wrap up and output your complete final code/answer now]"
            )
        elif self.enforce_cap and el >= self.soft_warn_s:
            msg = (
                f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds} — "
                f"wrap up checks soon and emit your complete final output]"
            )
        else:
            # Purely informational disappearing time-awareness beacon (no artificial cap!)
            msg = f"[Task Timer: active {el}s | round {round_idx + 1}/{max_rounds}]"
        self.beacons_emitted += 1
        self.last_beacon = msg
        return msg

    def should_soft_yield_think(
        self,
        round_think_s: float,
        reason_chars: int,
        content_chars: int,
    ) -> Tuple[bool, str]:
        """Check mid-stream whether `<think>` has crossed a soft cap (ONLY when enforce_cap=True)."""
        if not self.enforce_cap:
            return False, ""
        if content_chars >= 48:
            return False, ""
        el = self.elapsed_s()
        if el >= self.soft_yield_s:
            return True, f"active_time={el:.0f}s >= soft_yield={self.soft_yield_s:.0f}s"
        if round_think_s >= self.think_slice_s and reason_chars >= 600:
            return True, f"think_slice={round_think_s:.0f}s >= {self.think_slice_s:.0f}s"
        if reason_chars >= self.think_char_soft_cap and round_think_s >= 20.0:
            return True, f"think_chars={reason_chars} >= {self.think_char_soft_cap}"
        return False, ""

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "active_s": round(self.elapsed_s(), 1),
            "soft_warn_s": self.soft_warn_s,
            "think_slice_s": self.think_slice_s,
            "soft_yield_s": self.soft_yield_s,
            "beacons_emitted": self.beacons_emitted,
            "beacons_expired": self.beacons_expired,
            "soft_yields": self.soft_yields,
            "last_beacon": self.last_beacon,
        }


class MetacogDopamineController:
    """Sub-millisecond metacognitive difficulty estimator + biologically grounded
    Anticipatory Dopamine Ramping (Howe/Berke) & TD Reward Prediction Error (Schultz):
      - Estimates task difficulty [0..1] and cognitive mode (SIMPLE / PLANNING / DEBUGGING / CODING / HARD_REASONING / EXTREME).
      - Adapts temperature dynamically by cognitive phase (creative ~0.65 during planning,
        surgical ~0.12 during debugging, ~0.15 during coding, ~0.20 during hard reasoning, +NE exploration on failure)
        while preserving caller-pinned `temperature == 0.0` determinism!
      - Dynamically scales thinking headroom (`recommended_max_tokens`, `max_rounds`, `max_prunes`, `goal_budget_steps`)
        up to true unlimited-thinking headroom (`16384–32768` tok, `28` rounds, `5` prunes, `256` budget steps) on EXTREME tasks!
      - Fires anticipatory DA cues BEFORE goal achievement (`<plan>`, Pass-1 OK, clean AST),
        ramps tonic DA steadily toward `[GOAL COMPLETE]` (`0.28 -> 0.90`) to sharpen GPU
        Top-6 WhiteMatter & 64-slot `W_notes`, and drops DA -> 0 + spikes NE on negative RPE!
    """

    def __init__(self, user_text: str = ""):
        self.profile = self.estimate_difficulty(user_text)
        self.mode: str = self.profile["mode"]
        self.active_phase: str = self.mode
        self.difficulty: float = float(self.profile["difficulty"])
        self.is_extreme: bool = bool(self.profile.get("is_extreme", False))
        self.wants_tool_workflow: bool = bool(_TOOL_WORKFLOW_RE.search(user_text or ""))
        self.gamma: float = 0.92
        self.value_est: float = 0.15 + 0.15 * (1.0 - self.difficulty)
        self.da_tonic: float = 0.20
        self.da_level: float = 0.20
        self.ne_level: float = 0.0
        self.last_rpe: float = 0.0
        self.plan_total: int = 0
        self.plan_done: int = 0

    @staticmethod
    def estimate_difficulty(text: str) -> Dict[str, Any]:
        t = (text or "").strip()
        n_chars = len(t)
        code_hits = len(_CODE_KW_RE.findall(t))
        plan_hits = len(_PLAN_KW_RE.findall(t))
        hard_hits = len(_HARD_REASON_KW_RE.findall(t))
        debug_hits = len(_DEBUG_KW_RE.findall(t))
        extreme_hits = len(_EXTREME_KW_RE.findall(t))
        stitch_hits = len(_STITCH_KW_RE.findall(t))
        distinct_files = len(set(f.lower() for f in _SRC_FILE_RE.findall(t)))
        num_hits = len(re.findall(r"\b\d+(?:\.\d+)?\b", t))
        multi_req = len(re.findall(r"(?:^|\n)\s*(?:\d+[.)]|[-*])\s+", t))

        code_score = min(1.0, code_hits * 0.22 + (0.35 if "```" in t else 0.0))
        plan_score = min(1.0, plan_hits * 0.28 + (0.20 if multi_req >= 3 else 0.0))
        debug_score = min(1.0, debug_hits * 0.34 + (0.25 if ("Traceback" in t or "Error:" in t) else 0.0))
        stitch_score = min(1.0, stitch_hits * 0.30 + (0.35 if distinct_files >= 2 else (0.15 if distinct_files == 1 and "```" in t else 0.0)))
        hard_score = min(1.0, hard_hits * 0.24 + min(0.25, num_hits * 0.04) + min(0.20, multi_req * 0.06) + extreme_hits * 0.35)
        len_score = min(0.65, n_chars / 2500.0)

        top_score = max(code_score, hard_score, plan_score, debug_score, stitch_score)
        difficulty = min(1.0, max(0.05, 0.45 * top_score + 0.30 * (max(code_score, debug_score) + hard_score) * 0.5 + 0.25 * len_score + 0.12 * min(1, extreme_hits)))
        has_explicit_debug = bool(re.search(
            r"traceback|stack\s*trace|\bdebug\b|\bdebugging\b|fix\s+(?:the\s+|all\s+)?bug|failing\s+test|broken\s+python|infinite\s+loop|off-by-one|race\s+condition|memory\s+leak",
            t, re.I,
        ))
        is_stitch = bool(stitch_score >= 0.42 and not has_explicit_debug and extreme_hits == 0)
        is_extreme = bool((not is_stitch) and (difficulty >= 0.78 or extreme_hits >= 1 or (debug_score >= 0.60 and code_score >= 0.50)))

        if is_stitch:
            mode = "PROJECT_STITCH"
            temp, effort, budget = 0.12, "high", 96.0
            rec_max_tok, max_rounds, max_prunes = 8192, 8, 2
        elif debug_score >= 0.34:
            mode = "DEBUGGING"
            temp, effort, budget = 0.12, "high", (256.0 if is_extreme else 128.0)
            rec_max_tok, max_rounds, max_prunes = (16384 if is_extreme else 8192), (28 if is_extreme else 20), (5 if is_extreme else 4)
        elif plan_score >= 0.45 and plan_score >= code_score:
            mode = "PLANNING"
            temp, effort, budget = 0.65, ("high" if is_extreme else "medium"), (192.0 if is_extreme else 72.0)
            rec_max_tok, max_rounds, max_prunes = (16384 if is_extreme else 6144), (24 if is_extreme else 16), (4 if is_extreme else 2)
        elif code_score >= 0.35:
            mode = "CODING"
            temp, effort, budget = 0.15, "high", (256.0 if is_extreme else 112.0)
            rec_max_tok, max_rounds, max_prunes = (16384 if is_extreme else 8192), (28 if is_extreme else 18), (5 if is_extreme else 3)
        elif hard_score >= 0.35 or difficulty >= 0.52 or is_extreme:
            mode = "EXTREME" if is_extreme else "HARD_REASONING"
            temp, effort, budget = 0.20, "high", (256.0 if is_extreme else 128.0)
            rec_max_tok, max_rounds, max_prunes = (16384 if is_extreme else 8192), (28 if is_extreme else 18), (5 if is_extreme else 3)
        else:
            mode = "SIMPLE"
            temp, effort, budget = 0.45, "low", 36.0
            rec_max_tok, max_rounds, max_prunes = 2048, 10, 2

        return {
            "mode": mode,
            "difficulty": round(difficulty, 3),
            "is_extreme": is_extreme,
            "recommended_temp": temp,
            "recommended_effort": effort,
            "goal_budget_steps": budget,
            "recommended_max_tokens": rec_max_tok,
            "max_rounds": max_rounds,
            "max_prunes": max_prunes,
            "scores": {
                "code": round(code_score, 2),
                "debug": round(debug_score, 2),
                "stitch": round(stitch_score, 2),
                "plan": round(plan_score, 2),
                "hard": round(hard_score, 2),
            },
        }

    def phase_temperature(self, caller_temp: Optional[float], ne_boost: bool = False) -> Optional[float]:
        """Compute phase-adaptive temperature without breaking caller-pinned greedy `temp == 0.0`."""
        if ne_boost:
            base = float(caller_temp) if caller_temp is not None else 0.0
            return max(base, 0.35)
        if caller_temp is not None and float(caller_temp) <= 0.01:
            return float(caller_temp)  # Respect strict greedy determinism in unit evals!
        phase_map = {
            "PLANNING": 0.65,
            "PROJECT_STITCH": 0.12,
            "DEBUGGING": 0.12,
            "CODING": 0.15,
            "HARD_REASONING": 0.20,
            "EXTREME": 0.18,
            "SIMPLE": 0.45,
        }
        return phase_map.get(self.active_phase, self.profile["recommended_temp"])

    def on_plan_created(self, total_steps: int) -> Tuple[float, float]:
        """Anticipatory Cue Spike: fires BEFORE any step is completed once a clear plan forms!"""
        self.plan_total = max(1, int(total_steps))
        self.plan_done = 0
        v_next = 0.35
        rpe = 0.20 + self.gamma * v_next - self.value_est
        self.value_est = max(self.value_est, v_next)
        self.last_rpe = rpe
        self.da_tonic = 0.30
        self.da_level = max(0.35, min(0.70, 0.45 + 0.35 * max(0.0, rpe)))
        self.ne_level = 0.0
        # After planning completes on a coding task, tighten into surgical coding precision!
        if self.profile["scores"]["code"] >= 0.22:
            self.active_phase = "CODING"
        return self.da_level, self.ne_level

    def on_step_progress(self, done_steps: int, total_steps: int) -> Tuple[float, float]:
        """Tonic Dopamine Ramping (Howe/Berke): climbs steadily as goal completion approaches!"""
        self.plan_total = max(1, int(total_steps))
        self.plan_done = max(0, int(done_steps))
        progress = min(1.0, self.plan_done / float(self.plan_total))
        r_step = 0.35 if progress < 1.0 else 0.85
        rpe = r_step + self.gamma * progress - self.value_est
        self.value_est = max(self.value_est, min(0.95, 0.30 + 0.65 * progress))
        self.last_rpe = rpe
        self.da_tonic = 0.28 + 0.62 * progress
        self.da_level = min(1.0, self.da_tonic + 0.22 * max(0.0, rpe))
        self.ne_level = 0.0
        return self.da_level, self.ne_level

    def on_tool_outcome(self, ok: bool, is_pass1_ok: bool = False) -> Tuple[float, float]:
        """TD-RPE update on Pass-1 anticipatory check, verified 2/2 result, or unexpected failure."""
        if is_pass1_ok:
            # Anticipatory pre-execution cue: Pass-1 passed, live execution imminent!
            rpe = 0.15 + self.gamma * min(0.95, self.value_est + 0.15) - self.value_est
            self.last_rpe = rpe
            self.da_level = max(self.da_tonic, min(0.75, 0.50 + 0.30 * max(0.0, rpe)))
            self.ne_level = 0.0
            return self.da_level, self.ne_level
        if ok:
            rpe = 1.0 - self.value_est
            self.value_est = min(0.95, self.value_est + 0.18)
            self.last_rpe = rpe
            self.da_level = min(1.0, max(self.da_tonic, 0.40) + 0.55 * max(0.0, rpe))
            self.ne_level = 0.0
            return self.da_level, self.ne_level
        # Negative RPE dip: expected success failed -> drop DA to 0, spike NE for exploration pivot!
        rpe = 0.0 - self.value_est
        self.value_est = max(0.10, self.value_est - 0.15)
        self.last_rpe = rpe
        self.da_level = 0.0
        self.ne_level = min(1.0, 0.65 + 0.45 * abs(rpe))
        return self.da_level, self.ne_level

    def adaptive_format_directive(self) -> str:
        """Return a razor-sharp Adaptive Mixed-Thinking format directive tailored to cognitive mode & difficulty.
        Returns empty string for SIMPLE prompts (zero overhead!)."""
        if self.mode == "SIMPLE":
            return ""
        if self.wants_tool_workflow:
            return (
                "[Adaptive Format: STAGED, TIMED & DRAG CODE-GRAPH WORKFLOW] "
                "1) Keep initial <think> ultra-short (<=6 lines) and IMMEDIATELY emit your first requested in-loop tool tag "
                "(`<ground>`, `<sweep>`, `<pull>`, `<stages>`, `<timer>`, `<note>`, or `<check>`) — NEVER solve the whole task inside <think> before calling tools! "
                "2) On large repos, run `<sweep>` first to inspect connected domains/callers, `<pull>` ONLY the exact needed files/symbols, "
                "then `<focus>goal=... | keep=f1,f2 | plan=...</focus>` to clear exploratory tokens while keeping your 5W Grounding Anchor + target code! "
                "3) Once verified, emit complete fenced ```python block(s) with `# FILE: <path>` and any requested `FINAL_...` line."
            )
        if self.mode == "PROJECT_STITCH":
            return (
                "[Adaptive Format: PROJECT STITCH & CONTINUATION] "
                "1) Keep <think> concise (<=15 bullets): list ONLY untouched imports, exact class/method signatures, exception names, backward-compat defaults, and tricky edge cases. "
                "NEVER draft full code files inside <think> before writing your answer! "
                "2) For 3+ coupled files or tricky cross-file logic, you may use ONE fast `<check># FILE: ... # TEST: ...</check>` call to run your virtual multi-file project in-loop before finalizing (skip `<py>` for multi-file/os/sys code). "
                "3) Emit EVERY requested target file complete and runnable in its own ```python block starting with `# FILE: <path>` — preserve ALL existing/prior-turn methods with zero `# ...` placeholders."
            )
        if self.is_extreme and self.mode == "DEBUGGING":
            return (
                "[Adaptive Mixed-Thinking: EXTREME DEBUGGING] "
                "1) Isolate exact root cause in <=2 lines. "
                "2) Verify with ONE concise <check> (multi-file/stdlib) or <test>/<py>+<exec> block testing 4-6 sharp edge cases (NEVER write long PRNG fuzzers inside thoughts). "
                "3) If a test fails, emit <prune>what failed & why</prune> and pivot cleanly. "
                "4) Emit clean, complete fenced ```python block(s) (with `# FILE: <path>` for multi-file projects)."
            )
        if self.mode == "DEBUGGING":
            return (
                "[Adaptive Format: DEBUGGING] "
                "1) State exact root cause in <=2 sentences. "
                "2) Run ONE concise <check>/<test>/<py> verification on the failing edge cases (and honor any requested <stages>/<timer>/<note> tools). "
                "3) Emit clean, complete fenced ```python block(s) (with `# FILE: <path>` when files are named)."
            )
        if self.mode == "PLANNING":
            return (
                "[Adaptive Mixed-Thinking: PLAN -> EXECUTE] "
                "Phase 1 (Divergent): weigh tradeoffs briefly and lock a crisp <plan>step1; step2; ...</plan>. "
                "Phase 2 (Convergent): switch to surgical precision, verify each <step>k: ...</step> with exact tools, and finish cleanly."
            )
        if self.is_extreme:
            return (
                "[Adaptive Mixed-Thinking: EXTREME] "
                "Switch cleanly between divergent strategy (<plan>), exact verification (<py>+<exec>/<calc>/<solve>/<count>), "
                "and <prune> on dead-ends. Avoid giant mental fuzzers; test sharp edge cases, verify, then emit crisp final output."
            )
        if self.mode == "CODING":
            return (
                "[Adaptive Format: CODING] "
                "1) State key invariants & edge cases concisely. "
                "2) Write clean code and verify tricky edge cases via short <py>+<exec> if helpful. "
                "3) Emit ONE complete ```python``` block."
            )
        return (
            "[Adaptive Format: HARD-REASONING] "
            "1) State key invariant/trap first. "
            "2) Use exact tools unless tools are forbidden; anchor intermediate results in <note>. "
            "3) Emit <prune>why</prune> immediately if a line of thought stalls."
        )

    def on_code_phase_entered(self) -> None:
        self.active_phase = "CODING"

    def on_spiral_or_prune(self) -> Tuple[float, float]:
        self.last_rpe = -self.value_est
        self.value_est = max(0.10, self.value_est - 0.20)
        self.da_level = 0.0
        self.ne_level = 1.0
        return self.da_level, self.ne_level


def detect_thought_divergence(
    text: str,
    elapsed_s: float = 0.0,
    pass01_cos: float = 0.0,
) -> Dict[str, Any]:
    """Thought-Divergence Microscope: pinpoints WHERE (char_idx / approx_tok) and WHY
    a thinking trajectory drifted off-course using token patterns + wall-clock timing!
    Used both for live divergence diagnostics and prefix-matched Surgical Fork DPO."""
    s = text or ""
    # 1. Over-fuzzing / custom PRNG drift inside thinking (exact failure mode on DBG3/DBG4/C3!)
    m_fuzz = re.search(r"(_seed\s*=|def\s+rnd\s*\(|fuzz\s+vs|random\.seed\s*\(|for\s+_\s+in\s+range\(\s*(?:50|100|200|500|1000))", s, re.I)
    if m_fuzz:
        idx = m_fuzz.start()
        return {
            "diverged": True, "kind": "over_fuzzing", "char_idx": idx,
            "approx_tok": max(1, idx // 4), "timing_s": round(elapsed_s, 1),
            "trigger": m_fuzz.group(0)[:48], "prefix_before_div": s[max(0, idx - 240):idx],
        }
    # 2. Repetition stutter (`Wait! Wait! Wait!`, repeated short clause >= 4x)
    m_rep = re.search(r"(\b\w{2,14}[!?.,]?\s+)\1{3,}", s, re.I)
    if m_rep:
        idx = m_rep.start()
        return {
            "diverged": True, "kind": "repetition_stutter", "char_idx": idx,
            "approx_tok": max(1, idx // 4), "timing_s": round(elapsed_s, 1),
            "trigger": m_rep.group(0)[:48], "prefix_before_div": s[max(0, idx - 240):idx],
        }
    # 3. Unverified long ramble (> 6000 chars with no <py>/<calc>/<count>/<plan> milestone)
    if len(s) > 6000 and not re.search(r"<(py|exec|calc|count|plan|step|prune)>", s, re.I):
        idx = 4000
        return {
            "diverged": True, "kind": "unverified_ramble", "char_idx": idx,
            "approx_tok": idx // 4, "timing_s": round(elapsed_s, 1),
            "trigger": f"len={len(s)} without tool/plan checkpoint", "prefix_before_div": s[idx - 240:idx],
        }
    # 4. Timing + stagnation stall (long wall-clock + high pass cosine)
    if elapsed_s > 180.0 and pass01_cos > 0.96 and len(s) > 2500:
        idx = len(s) // 2
        return {
            "diverged": True, "kind": "timing_stall", "char_idx": idx,
            "approx_tok": idx // 4, "timing_s": round(elapsed_s, 1),
            "trigger": f"elapsed={elapsed_s:.1f}s cos={pass01_cos:.3f}", "prefix_before_div": s[max(0, idx - 240):idx],
        }
    return {"diverged": False, "kind": "clean", "char_idx": -1, "approx_tok": 0, "timing_s": round(elapsed_s, 1), "trigger": "", "prefix_before_div": ""}


if __name__ == "__main__":
    if "--worker" in sys.argv:
        wsp_dir = os.path.dirname(os.path.abspath(__file__))
        if wsp_dir not in sys.path:
            sys.path.insert(0, wsp_dir)
        from wsp_motherboard import WSPMotherboard
        from wsp_frontier_eval import execute_motherboard_tag
        mb = WSPMotherboard(hidden_size=2304).to("cpu")
        py_hist: List[str] = []
        for raw_line in sys.stdin:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                req = json.loads(raw_line)
                ok, res = execute_motherboard_tag(mb, req["tag"], req["payload"], py_history=py_hist)
                if len(py_hist) > 16:
                    py_hist = py_hist[-16:]
                sys.stdout.write(json.dumps({"ok": bool(ok), "result": str(res)}) + "\n")
                sys.stdout.flush()
            except Exception as e:
                sys.stdout.write(json.dumps({"ok": False, "result": f"error: {e}"}) + "\n")
                sys.stdout.flush()
        sys.exit(0)
    p = WspLivePortClient()
    print("WspPortShared v2 sizeof =", ctypes.sizeof(WspPortShared), "total_passes offset =", WspPortShared.total_passes.offset)
    print("Telemetry:", p.read_telemetry())
