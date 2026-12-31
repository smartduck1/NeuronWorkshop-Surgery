"""Maintain a finite set of notes in recurrent key and value tensors."""

from __future__ import annotations

import hashlib


import re


from typing import Any, Dict, List, Optional, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F

NOTE_TAG_RE = re.compile("<note>(.*?)</note>", re.IGNORECASE | re.DOTALL)


def _deterministic_unit_vec(text: str, dim: int, device: torch.device) -> torch.Tensor:
    """Hash a symbolic key/tag into a deterministic unit vector in R^{dim} (zero tokenizer dep)."""
    digest = hashlib.sha256(text.strip().lower().encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(dim, generator=g, dtype=torch.float64)
    v = v / (v.norm() + 1e-12)
    return v.to(device=device)


def diagnose_tool_error(tag: str, args: str, raw_err: str) -> str:
    """Turn a raw tool exception into a fundamental-level semantic explanation so the model
    understands WHY the call failed and WHICH tool/format fits the problem instead of looping.
    """
    t = tag.lower().strip()
    a = args.strip()
    e = raw_err.strip()
    e_low = e.lower()
    if t == "calc":
        if any(
            (w in e_low for w in ("unknown", "ident", "symbol", "parse", "name", "var"))
        ) or re.search("\\b(?!(?:sin|cos|tan|sqrt|log|ln|exp|abs|pi|e)\\b)[a-zA-Z]\\w*\\b", a):
            return "calc only evaluates pure numeric expressions (no unknown variables). If solving for unknown variables, use <solve>eq1; eq2 | var</solve> instead."
        return f"calc syntax error ({e}). Use standard numeric arithmetic like <calc>(12 + 5) * 3</calc>."
    if t == "solve":
        has_var = bool(
            re.search(
                "\\b(?!(?:sin|cos|tan|sqrt|log|ln|exp|pi|e)\\b)[a-zA-Z]\\w*\\b", a.split("|")[0]
            )
        )
        if not has_var:
            return "solve requires unknown variable(s) and equations (e.g. <solve>2*x + 3 = 11 | x</solve>). For pure numbers with no unknowns, switch to <calc>...</calc>."
        if "no real solution" in e_low:
            return "solve found no real solution for these equations. Re-check the signs/coefficients from the problem statement before retrying, or verify if complex/integer domain is needed."
        return f"solve format issue ({e}). Format: <solve>eq1; eq2 | var1, var2</solve>."
    if t == "3d":
        return f"3d navigation error ({e}). Valid commands separated by ';' are: forward N, backward N, left N, right N, yaw_left DEG, yaw_right DEG, turn_around 180."
    if t == "swap":
        return (
            f"swap tracker error ({e}). Format: <swap>Alice=red, Bob=blue; swap Alice Bob</swap>."
        )
    if t == "date":
        return f"date error ({e}). Format: <date>YYYY-MM-DD + N</date> or <date>YYYY-MM-DD - N</date> (ISO 4-digit year, 2-digit month, 2-digit day)."
    if t == "frac":
        return f"frac error ({e}). Format: <frac>a/b + c/d</frac> (supported ops: +, -, *, /)."
    if t == "modexp":
        return f"modexp error ({e}). Format: <modexp>base, exp, mod</modexp> with 3 integers."
    if t == "gcd":
        return f"gcd error ({e}). Format: <gcd>a, b</gcd> with 2 integers."
    if t == "linalg":
        return f"linalg error ({e}). Format: <linalg>[[a11,a12],[a21,a22]] | [b1,b2]</linalg>."
    if t == "bayes":
        return f"bayes error ({e}). Format: <bayes>prior | p_e_given_h | p_e_given_not_h</bayes>."
    if t == "bool":
        return f"bool error ({e}). Use only True, False, and, or, not, parentheses."
    if t == "sim":
        return f"sim error ({e}). Format: <sim>projectile v0=20, angle=45, g=9.81</sim> or <sim>collide m1=2, v1=6, m2=4, v2=0, e=1.0</sim> or spring/incline/orbit. For combinatorics, enumeration, or logic ordering, use <py>...</py> instead."
    if t == "py":
        return f"py error ({e}). Write clean short Python using math/cmath/itertools/sympy and print(...) the answer."
    return f"{t} error ({e}). Check inputs and choose the matching tool or reason directly."


class RollingScratchpadWeights(nn.Module):
    """Adjustable Plastic Rolling Thought-Note Scratchpad in Weight Space.

    Stores up to `n_slots` rolling thought notes inside live plastic weight matrices:
      - `K_notes [n_slots, d_key]`   : normalized associative lookup keys
      - `W_notes [n_slots, d_note]`  : latent note payload vectors (Delta-Rule updated!)
      - `salience [n_slots]`         : live importance/recency weight in [0, 2]
      - `pinned [n_slots]`           : 1.0 = exempt from rolling decay/eviction

    Adjustable Runtime Control Knobs (modifiable via `configure(...)` or trainable!):
      - `write_strength`      : Delta-Rule update step size in [0.0, 2.0]
      - `decay_rate`          : per-step exponential forgetting factor in (0.0, 1.0]
      - `eviction_threshold`  : notes with salience < threshold are zeroed & evicted
      - `read_temperature`    : softmax sharpness for associative note retrieval
      - `novelty_threshold`   : minimum latent surprise before auto-writing an in-loop thought
      - `residual_scale`      : orthogonal nullspace injection gain into host `h`
    """

    NOTE_DIM = 32

    def __init__(
        self,
        hidden_size: int = 2304,
        n_slots: int = 16,
        d_key: int = 32,
        d_note: int = 64,
        write_strength: float = 1.0,
        decay_rate: float = 0.9,
        eviction_threshold: float = 0.15,
        read_temperature: float = 0.25,
        novelty_threshold: float = 0.35,
        residual_scale: float = 0.001,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_slots = int(n_slots)
        self.d_key = int(d_key)
        self.d_note = int(d_note)
        self.register_buffer("K_notes", torch.zeros(n_slots, d_key, dtype=torch.float64))
        self.register_buffer("W_notes", torch.zeros(n_slots, d_note, dtype=torch.float64))
        self.register_buffer("salience", torch.zeros(n_slots, dtype=torch.float64))
        self.register_buffer("pinned", torch.zeros(n_slots, dtype=torch.float64))
        self.register_buffer("age_steps", torch.zeros(n_slots, dtype=torch.float64))
        self.write_strength = nn.Parameter(torch.tensor(float(write_strength), dtype=torch.float32))
        self.decay_rate = nn.Parameter(torch.tensor(float(decay_rate), dtype=torch.float32))
        self.eviction_threshold = nn.Parameter(
            torch.tensor(float(eviction_threshold), dtype=torch.float32)
        )
        self.read_temperature = nn.Parameter(
            torch.tensor(float(read_temperature), dtype=torch.float32)
        )
        self.novelty_threshold = nn.Parameter(
            torch.tensor(float(novelty_threshold), dtype=torch.float32)
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale), dtype=torch.float32))
        g = torch.Generator().manual_seed(20261215)
        q_note, _ = torch.linalg.qr(
            torch.randn(hidden_size, self.NOTE_DIM, generator=g), mode="reduced"
        )
        self.register_buffer("Q_note", q_note.float().contiguous())
        g2 = torch.Generator().manual_seed(20261216)
        p_in, _ = torch.linalg.qr(torch.randn(d_note, self.NOTE_DIM, generator=g2), mode="reduced")
        self.register_buffer("P_note_in", p_in.float().contiguous())
        self._slot_keys: List[Optional[str]] = [None] * n_slots
        self._slot_texts: List[Optional[str]] = [None] * n_slots
        self._key_to_slot: Dict[str, int] = {}
        self.write_count: int = 0
        self.eviction_count: int = 0
        self._tool_attempts: Dict[Tuple[str, str], int] = {}
        self._tool_error_counts: Dict[str, int] = {}

    @torch.no_grad()
    def configure(
        self,
        write_strength: Optional[float] = None,
        decay_rate: Optional[float] = None,
        eviction_threshold: Optional[float] = None,
        read_temperature: Optional[float] = None,
        novelty_threshold: Optional[float] = None,
        residual_scale: Optional[float] = None,
    ) -> Dict[str, float]:
        """Adjust live scratchpad weight knobs on the fly (e.g. slower decay on Olympiad math,
        faster rolling decay on long continuous chat, stronger write on tool error recovery!).
        """
        if write_strength is not None:
            self.write_strength.fill_(max(0.0, min(2.0, float(write_strength))))
        if decay_rate is not None:
            self.decay_rate.fill_(max(0.05, min(1.0, float(decay_rate))))
        if eviction_threshold is not None:
            self.eviction_threshold.fill_(max(0.0, min(0.95, float(eviction_threshold))))
        if read_temperature is not None:
            self.read_temperature.fill_(max(0.02, min(5.0, float(read_temperature))))
        if novelty_threshold is not None:
            self.novelty_threshold.fill_(max(0.0, min(2.0, float(novelty_threshold))))
        if residual_scale is not None:
            self.residual_scale.fill_(max(0.0, min(0.5, float(residual_scale))))
        return self.get_knobs()

    def get_knobs(self) -> Dict[str, float]:
        return {
            "write_strength": round(float(self.write_strength.item()), 4),
            "decay_rate": round(float(self.decay_rate.item()), 4),
            "eviction_threshold": round(float(self.eviction_threshold.item()), 4),
            "read_temperature": round(float(self.read_temperature.item()), 4),
            "novelty_threshold": round(float(self.novelty_threshold.item()), 4),
            "residual_scale": round(float(self.residual_scale.item()), 5),
        }

    @torch.no_grad()
    def reset(self) -> None:
        """Clear all rolling thought notes & tool-attempt trackers (fresh problem/session)."""
        self.K_notes.zero_()
        self.W_notes.zero_()
        self.salience.zero_()
        self.pinned.zero_()
        self.age_steps.zero_()
        self._slot_keys = [None] * self.n_slots
        self._slot_texts = [None] * self.n_slots
        self._key_to_slot.clear()
        self.write_count = 0
        self.eviction_count = 0
        self._tool_attempts.clear()
        self._tool_error_counts.clear()

    def _allocate_slot(self, key_norm: Optional[str] = None) -> int:
        """Reuse existing slot if `key_norm` matches, else fill empty slot, else evict lowest-salience unpinned slot."""
        if key_norm is not None and key_norm in self._key_to_slot:
            return self._key_to_slot[key_norm]
        for i in range(self.n_slots):
            if float(self.salience[i].item()) <= 0.0:
                return i
        best_i = -1
        best_s = float("inf")
        for i in range(self.n_slots):
            if float(self.pinned[i].item()) < 0.5:
                s = float(self.salience[i].item())
                if s < best_s:
                    best_s = s
                    best_i = i
        if best_i == -1:
            best_i = int(torch.argmax(self.age_steps).item())
        old_k = self._slot_keys[best_i]
        if old_k is not None:
            self._key_to_slot.pop(old_k, None)
        self.eviction_count += 1
        return best_i

    @torch.no_grad()
    def decay_and_evict(self, steps: float = 1.0) -> List[str]:
        """Apply adjustable exponential rolling decay to all unpinned thought notes and evict
        any slot whose salience falls below `eviction_threshold`. Returns evicted note keys.
        """
        lam = float(self.decay_rate.clamp(0.05, 1.0).item()) ** max(0.0, float(steps))
        thresh = float(self.eviction_threshold.clamp(0.0, 0.95).item())
        evicted: List[str] = []
        for i in range(self.n_slots):
            s = float(self.salience[i].item())
            if s <= 0.0:
                continue
            self.age_steps[i] += float(steps)
            if float(self.pinned[i].item()) >= 0.5:
                continue
            new_s = s * lam
            if new_s < thresh:
                old_k = self._slot_keys[i] or f"latent_{i}"
                evicted.append(old_k)
                self.K_notes[i].zero_()
                self.W_notes[i].zero_()
                self.salience[i] = 0.0
                self.age_steps[i] = 0.0
                if self._slot_keys[i] is not None:
                    self._key_to_slot.pop(self._slot_keys[i], None)
                self._slot_keys[i] = None
                self._slot_texts[i] = None
                self.eviction_count += 1
            else:
                self.salience[i] = new_s
                self.W_notes[i].mul_(lam)
        return evicted

    @torch.no_grad()
    def write_note(
        self,
        key: str,
        text: str,
        salience: float = 1.0,
        pinned: bool = False,
        decay_existing: bool = True,
        latent_vec: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Write or Delta-Rule-update a rolling thought note into the plastic weight bank."""
        if decay_existing:
            self.decay_and_evict(steps=1.0)
        key_norm = key.strip().lower()
        if key_norm.startswith("pin"):
            pinned = True
        slot = self._allocate_slot(key_norm)
        dev = self.W_notes.device
        k_vec = _deterministic_unit_vec(key_norm, self.d_key, dev)
        v_vec = (
            latent_vec.detach().to(device=dev, dtype=torch.float64)
            if latent_vec is not None
            else _deterministic_unit_vec(f"{key_norm}:{text}", self.d_note, dev)
        )
        ws = float(self.write_strength.clamp(0.0, 2.0).item())
        old_w = self.W_notes[slot]
        surprise = float((v_vec - old_w).norm().item())
        self.K_notes[slot] = k_vec
        self.W_notes[slot] = old_w + ws * (v_vec - old_w)
        self.salience[slot] = min(2.0, max(float(salience), float(self.salience[slot].item())))
        self.pinned[slot] = 1.0 if pinned else 0.0
        self.age_steps[slot] = 0.0
        self._slot_keys[slot] = key_norm
        self._slot_texts[slot] = text.strip()
        self._key_to_slot[key_norm] = slot
        self.write_count += 1
        return {
            "slot": slot,
            "key": key_norm,
            "text": text.strip(),
            "salience": round(float(self.salience[slot].item()), 3),
            "pinned": bool(pinned),
            "surprise": round(surprise, 4),
        }

    @torch.no_grad()
    def parse_and_store_note_tags(self, text: str) -> List[Dict[str, Any]]:
        """Extract any `<note>key: content</note>` (or `<note>content</note>`) tags from model text
        and store them into the rolling plastic scratchpad weights!
        """
        stored: List[Dict[str, Any]] = []
        for m in NOTE_TAG_RE.finditer(text):
            body = m.group(1).strip()
            if not body:
                continue
            pinned = False
            if ":" in body:
                k, val = body.split(":", 1)
                k = k.strip()
                val = val.strip()
                if k.lower().startswith("pin"):
                    pinned = True
            elif "=" in body:
                k, val = body.split("=", 1)
                k, val = (k.strip(), val.strip())
            else:
                k = f"thought_{self.write_count + 1}"
                val = body
            stored.append(self.write_note(k, val, salience=1.0, pinned=pinned, decay_existing=True))
        return stored

    @torch.no_grad()
    def read_latent(self, query_key: torch.Tensor) -> torch.Tensor:
        """Associative attention readout over active rolling plastic scratchpad slots."""
        active = self.salience > 0.0
        if not bool(active.any().item()):
            return torch.zeros(self.d_note, dtype=torch.float64, device=self.W_notes.device)
        q = F.normalize(query_key.to(device=self.K_notes.device, dtype=torch.float64), dim=-1)
        temp = float(self.read_temperature.clamp(0.02, 5.0).item())
        logits = torch.mv(self.K_notes, q) / temp
        logits = torch.where(
            active,
            logits + torch.log(self.salience.clamp_min(1e-06)),
            torch.tensor(-1000000000.0, dtype=torch.float64, device=logits.device),
        )
        attn = torch.softmax(logits, dim=0)
        return torch.mv(self.W_notes.T, attn)

    @torch.no_grad()
    def step_in_loop_latent(self, h_last: torch.Tensor, pass_idx: int) -> torch.Tensor:
        """Fires MID-LOOP (e.g. `layers[11]` on Pass 0, 1, 2):
        1. Projects `h_last` into orthogonal nullspace `Q_note` (32-D).
        2. Reads matching active rolling thought notes via `K_notes`/`W_notes`.
        3. Computes latent novelty/surprise; if novel enough, auto-writes a rolling latent thought note
           with `decay_rate` rolling off older notes!
        4. Returns orthogonal residual delta `Q_note @ read_out * residual_scale` (EXACT `0.0` when empty!).
        """
        dev = h_last.device
        dtype = h_last.dtype
        scale = float(self.residual_scale.clamp(0.0, 0.5).item())
        if scale == 0.0:
            return torch.zeros_like(h_last)
        q_basis = self.Q_note.to(device=dev, dtype=torch.float32)
        p_in = self.P_note_in.to(device=dev, dtype=torch.float32)
        h0 = h_last[0].float()
        z_key = torch.mv(q_basis.T, h0)
        z_val = torch.mv(p_in, z_key)
        read_vec = self.read_latent(z_key)
        has_notes = bool((self.salience > 0.0).any().item())
        pred_norm = float((z_val.double() - read_vec.to(dev)).norm().item()) / (
            float(z_val.norm().item()) + 1e-06
        )
        nov_thresh = float(self.novelty_threshold.clamp(0.0, 2.0).item())
        if pred_norm >= nov_thresh:
            self.write_note(
                key=f"loop_p{pass_idx}",
                text=f"latent_pass_{pass_idx}_surp_{pred_norm:.2f}",
                salience=0.85,
                pinned=False,
                decay_existing=pass_idx > 0,
                latent_vec=z_val.double(),
            )
        if not has_notes:
            return torch.zeros_like(h_last)
        note_32 = torch.tanh(torch.mv(p_in.T, read_vec.to(device=dev, dtype=torch.float32)) * 0.1)
        delta_vec = torch.mv(q_basis, note_32) * scale
        return delta_vec.to(dtype=dtype).unsqueeze(0).expand_as(h_last)

    @torch.no_grad()
    def record_tool_outcome(self, tag: str, args: str, ok: bool, result: str) -> Dict[str, Any]:
        """Track tool attempts inside the rolling scratchpad to break execution attempt loops
        and inject fundamental semantic diagnostics on failure!
        """
        t = tag.lower().strip()
        sig = (t, re.sub("\\s+", " ", args.strip().lower()))
        self._tool_attempts[sig] = self._tool_attempts.get(sig, 0) + 1
        attempt_n = self._tool_attempts[sig]
        if ok:
            self.write_note(
                key=f"res_{t}",
                text=f"<{t}> => {result[:90]}",
                salience=1.2,
                pinned=False,
                decay_existing=False,
            )
            return {"loop_detected": False, "attempt": attempt_n, "diagnostic": None}
        self._tool_error_counts[t] = self._tool_error_counts.get(t, 0) + 1
        diag = diagnose_tool_error(t, args, result)
        loop_detected = attempt_n >= 2 or self._tool_error_counts[t] >= 2
        if loop_detected:
            diag = f"STOP repeating <{t}> (failed {self._tool_error_counts[t]}x). {diag} Switch to a different tool or finish solving step-by-step directly."
        self.write_note(
            key=f"fix_{t}", text=diag[:140], salience=1.5, pinned=True, decay_existing=False
        )
        return {"loop_detected": loop_detected, "attempt": attempt_n, "diagnostic": diag}

    def active_notes(self, top_k: int = 6, include_latent: bool = False) -> List[Dict[str, Any]]:
        """Return the top-k highest-salience active rolling thought notes."""
        rows = []
        for i in range(self.n_slots):
            s = float(self.salience[i].item())
            if s <= 0.0:
                continue
            k = self._slot_keys[i] or f"slot_{i}"
            txt = self._slot_texts[i] or ""
            if not include_latent and k.startswith("loop_p"):
                continue
            rows.append(
                {
                    "slot": i,
                    "key": k,
                    "text": txt,
                    "salience": round(s, 3),
                    "pinned": bool(self.pinned[i].item() >= 0.5),
                    "age": round(float(self.age_steps[i].item()), 1),
                }
            )
        rows.sort(key=lambda r: (r["pinned"], r["salience"]), reverse=True)
        return rows[:top_k]

    def format_rolling_notes_block(self, top_k: int = 4) -> str:
        """Compact rolling thought-note summary (constant bounded length -> zero KV bloat!)."""
        notes = self.active_notes(top_k=top_k, include_latent=False)
        if not notes:
            return ""
        parts = [f"{n['key']}={n['text']}" for n in notes]
        return "[NOTES: " + " | ".join(parts) + "]"

    def active_memory_bytes(self) -> int:
        return (self.K_notes.numel() + self.W_notes.numel() + self.salience.numel() * 3) * 4
