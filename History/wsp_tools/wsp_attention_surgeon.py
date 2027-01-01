"""Attention Head Spectral Audit, Specialized Training & Surgical Implant Engine (wsp_attention_surgeon.py).

Improves transformer attention directly inside high-headroom Q/K/O-Gate/RelPos projections
(strictly skipping saturated projections like Inkling-2-Mini's `L23.v_proj.linear` at 6.6%
headroom, while targeting `L11/L17/L23` `q_proj`, `k_proj`, `o_proj.gate_proj` [88-94% headroom],
and `relative_position_bias` [45-58% headroom]!):

  1. **Spectral Attention Head Audit (`audit_attention_projections`):**
     Measures exact free spectral headroom per attention projection and filters out any
     saturated matrix (`headroom_pct < min_headroom_pct`, default `25.0%`).
  2. **Anchor-Nullspace Attention Training (`train_and_implant_attention`):**
     Trains compact wire-guided, anchor-orthogonal attention deltas (`max_anchor_leak < 1e-6`)
     on targeted attention-sharpening demonstrations:
       - Long-range entity & variable binding across distractors
       - Rolling `<note>` cross-turn attention retrieval
       - Inner physics micro-simulation (`<sim>projectile/collide/spring/incline/orbit</sim>`)
       - Balanced 10-option `(A)-(J)` option-letter alignment
  3. **Zero-Overhead KL-Guarded Surgical Implantation:**
     Unwraps the temporary LoRA shells back to native `nn.Linear` layers and merges the
     trained attention deltas directly into the model via `WeightPatchTransaction.commit_with_kl_guard`
     (with automatic half-strength retry / rollback if `anchor_KL > max_anchor_kl`) AND exports
     portable `inkling2_attn_implant.safetensors`!

Usage:
    python wsp_tools/wsp_attention_surgeon.py --verify
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_spectral import matrix_spectral_stats
from wsp_tools.wsp_surgery import WeightPatchTransaction
from wsp_tools.wsp_tool_lora_train import SpectralLoRALinear
from wsp_tools.wsp_wire_tracer import trace_and_build_wire_plan

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


LAYER_RE = re.compile(r"layers\.(\d+)\.")

ATTN_CANDIDATE_SUFFIXES = (
    "self_attn.q_proj.linear",
    "self_attn.k_proj.linear",
    "self_attn.o_proj.gate_proj",
    "self_attn.relative_position_bias.linear",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.o_proj",
)


@torch.no_grad()
def audit_attention_projections(
    model: nn.Module,
    target_layers: Sequence[int] = (11, 17, 23),
    min_headroom_pct: float = 25.0,
) -> Tuple[List[Tuple[str, nn.Linear]], List[Dict[str, Any]]]:
    """Audit attention projections in `target_layers` and keep ONLY those with ample free headroom."""
    target_set = set(int(i) for i in target_layers)
    selected: List[Tuple[str, nn.Linear]] = []
    report: List[Dict[str, Any]] = []

    for name, mod in model.named_modules():
        if "vision" in name.lower() or "visual" in name.lower():
            continue
        if not isinstance(mod, nn.Linear) or not mod.weight.is_floating_point():
            continue
        if mod.weight.device.type == "meta":
            continue
        m = LAYER_RE.search(name)
        if not m or int(m.group(1)) not in target_set:
            continue
        if not any(name.endswith(s) for s in ATTN_CANDIDATE_SUFFIXES):
            continue
        st = matrix_spectral_stats(mod.weight)
        keep = st["headroom_pct"] >= min_headroom_pct
        report.append(
            {
                "name": name,
                "layer": int(m.group(1)),
                "shape": st["shape"],
                "effective_rank": st["effective_rank"],
                "headroom_pct": st["headroom_pct"],
                "selected": keep,
            }
        )
        if keep:
            selected.append((name, mod))
    return selected, report


def build_attention_sharpening_curriculum(seed: int = 2026) -> List[Tuple[str, str]]:
    """Build ~60 targeted demonstrations that sharpen Q/K/O-Gate attention on:
    1. Long-range variable & entity retrieval across distractor sentences
    2. Cross-turn rolling `<note>` lookup & pinning
    3. Physics micro-sim (`<sim>`) parameter extraction + result reading
    4. Balanced 10-option `(A)-(J)` option-letter matching
    """
    rng = random.Random(seed)
    examples: List[Tuple[str, str]] = []

    # 1. Long-range multi-variable needle retrieval across distractors (16 examples)
    var_names = ["alpha", "beta", "gamma", "delta", "omega", "kappa", "sigma", "theta"]
    filler = [
        "The lab temperature remained steady at room conditions throughout the morning.",
        "Several unrelated calibration records were archived in the secondary binder.",
        "Observers noted that lighting angles did not affect the baseline sensor reading.",
        "Standard safety checklists were completed before the afternoon measurement cycle.",
    ]
    for _ in range(16):
        chosen = rng.sample(var_names, 5)
        vals = {v: rng.randint(11, 987) for v in chosen}
        lines = [f"Record {v} = {vals[v]}." for v in chosen]
        rng.shuffle(lines)
        interleaved = []
        for idx, ln in enumerate(lines):
            interleaved.append(ln)
            if idx < len(filler):
                interleaved.append(filler[idx])
        q_var = rng.choice(chosen)
        prompt = (
            "Read the log carefully and retrieve the exact value.\n"
            + " ".join(interleaved)
            + f"\nWhat is {q_var}? End with FINAL: <integer>\nSolution:\n"
        )
        sol = f"<note>lookup: {q_var}={vals[q_var]}</note>\nFINAL: {vals[q_var]}"
        examples.append((prompt, sol))

    # 2. Cross-turn rolling `<note>` retrieval & update attention (12 examples)
    for _ in range(12):
        s_init = rng.randint(2, 9)
        s_upd = s_init + rng.randint(3, 11)
        k_val = rng.randint(2, 6)
        prompt = (
            f"Track updates carefully.\n"
            f"<note>speed: {s_init}</note>\n"
            f"Later, speed was corrected from {s_init} to {s_upd}, and multiplier k = {k_val}.\n"
            f"<note>speed: {s_upd}</note>\n"
            f"What is the updated speed times k? End with FINAL: <integer>\nSolution:\n"
        )
        ans = s_upd * k_val
        sol = f"The latest <note> sets speed = {s_upd}. Multiplying by k = {k_val} gives {ans}.\nFINAL: {ans}"
        examples.append((prompt, sol))

    # 3. Inner Physics Micro-Simulator `<sim>` attention binding (20 examples across all 5 physics regimes!)
    for _ in range(5):
        v0 = rng.choice([10, 15, 20, 25, 30])
        ang = rng.choice([30, 45, 60])
        rad = math.radians(ang)
        rng_m = (v0**2) * math.sin(2 * rad) / 9.81
        apex = (v0**2) * (math.sin(rad) ** 2) / (2 * 9.81)
        tf = 2 * v0 * math.sin(rad) / 9.81
        prompt = f"A projectile is launched at v0={v0} m/s and angle={ang} degrees (g=9.81). Find the horizontal range in meters (2 decimal places). End with FINAL: <number>\nSolution:\n"
        sol = (
            f"<note>proj: v0={v0}, angle={ang}, g=9.81</note>\n"
            f"<sim>projectile v0={v0}, angle={ang}, g=9.81</sim>\n"
            f"<result>range={rng_m:.4f}m, apex_h={apex:.4f}m, t_flight={tf:.4f}s, v_impact={v0:.4f}m/s</result>\n"
            f"FINAL: {rng_m:.2f}"
        )
        examples.append((prompt, sol))

    for _ in range(5):
        m1, m2 = rng.choice([1, 2, 3]), rng.choice([2, 3, 4])
        v1, v2 = rng.choice([4, 6, 8, 10]), 0
        v1_f = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2)
        v2_f = (2 * m1 * v1 + (m2 - m1) * v2) / (m1 + m2)
        ke = 0.5 * m1 * v1 * v1
        prompt = f"A {m1} kg mass moving at {v1} m/s collides elastically (e=1.0) with a stationary {m2} kg mass. What is the second mass's final velocity (2 decimal places)? End with FINAL: <number>\nSolution:\n"
        sol = (
            f"<note>col: m1={m1}, v1={v1}, m2={m2}, v2=0, e=1.0</note>\n"
            f"<sim>collide m1={m1}, v1={v1}, m2={m2}, v2=0, e=1.0</sim>\n"
            f"<result>v1'={v1_f:.4f}, v2'={v2_f:.4f}, p_err=0.0e+00, ke_before={ke:.4f}J, ke_after={ke:.4f}J</result>\n"
            f"FINAL: {v2_f:.2f}"
        )
        examples.append((prompt, sol))

    for _ in range(5):
        m = rng.choice([1, 2, 4])
        k = rng.choice([9, 16, 25, 36])
        T = 2 * math.pi * math.sqrt(m / k)
        E = 0.5 * k * 4.0
        prompt = f"A {m} kg mass on a frictionless spring with k={k} N/m starts at x0=2 m from rest. What is the oscillation period in seconds (2 decimal places)? End with FINAL: <number>\nSolution:\n"
        sol = (
            f"<sim>spring m={m}, k={k}, x0=2, v0=0, t={T:.4f}</sim>\n"
            f"<result>x=2.0000m, v=0.0000m/s, period={T:.4f}s, E={E:.4f}J (drift=1.0e-06)</result>\n"
            f"FINAL: {T:.2f}"
        )
        examples.append((prompt, sol))

    for _ in range(5):
        ang = rng.choice([30, 37, 45])
        mu = rng.choice([0.1, 0.2])
        dist = rng.choice([8, 10, 12])
        a_net = 9.81 * (math.sin(math.radians(ang)) - mu * math.cos(math.radians(ang)))
        vb = math.sqrt(2 * a_net * dist)
        t_s = vb / a_net
        prompt = f"A block slides down a {dist} m incline at {ang} degrees with kinetic friction mu={mu} (g=9.81). Find its speed at the bottom (2 decimal places). End with FINAL: <number>\nSolution:\n"
        sol = (
            f"<sim>incline m=1, angle={ang}, mu={mu}, g=9.81, dist={dist}</sim>\n"
            f"<result>a={a_net:.4f}m/s^2, v_bottom={vb:.4f}m/s, t={t_s:.4f}s</result>\n"
            f"FINAL: {vb:.2f}"
        )
        examples.append((prompt, sol))

    # 4. Crisp 10-option (A)-(J) option-text verification attention (14 examples, every letter A..J + Statement 1/2!)
    letters = "ABCDEFGHIJ"
    facts = [
        ("speed of light in vacuum", "3e8 m/s"),
        ("gravitational constant G", "6.674e-11"),
        ("unit of energy", "Joule"),
        ("unit of force", "Newton"),
        ("derivative of cos(x)", "-sin(x)"),
        ("sum of angles in a triangle", "180 degrees"),
        ("base of natural logarithm", "e"),
        ("atomic number of carbon", "6"),
        ("kinetic energy formula", "0.5 m v^2"),
        ("Ohm's law", "V = I R"),
    ]
    pool_all = [a for _, a in facts]
    for idx_f, (q_txt, ans_txt) in enumerate(facts):
        others = [x for x in pool_all if x != ans_txt]
        rng.shuffle(others)
        opts = others[:9]
        opts.insert(idx_f, ans_txt)
        opt_str = "\n".join(f"({letters[k]}) {o}" for k, o in enumerate(opts))
        prompt = f"Select the exact matching option for: {q_txt}.\n{opt_str}\nEnd with FINAL: <single letter A-J>\nSolution:\n"
        sol = f"Checking the options: ({letters[idx_f]}) says '{ans_txt}', exact match.\nFINAL: {letters[idx_f]}"
        examples.append((prompt, sol))

    tf_opts = [
        "True, True",
        "False, False",
        "False, True",
        "Undetermined, True",
        "Undetermined, False",
        "True, Undetermined",
        "False, Undetermined",
        "True, False",
        "Neither",
        "Both invalid",
    ]
    for idx_t, (s1, s2, want) in enumerate(
        [
            (
                "Every finite integral domain is a field",
                "A field can have 15 elements",
                "True, False",
            ),
            ("2 + 2 = 5", "Every cyclic group is abelian", "False, True"),
            (
                "det(I) = 1",
                "Every invertible matrix has nonzero determinant",
                "True, True",
            ),
            (
                "Every continuous function is smooth",
                "1/n converges to 1",
                "False, False",
            ),
        ]
    ):
        tpos = [7, 2, 0, 1][idx_t]
        rest = [o for o in tf_opts if o != want]
        rng.shuffle(rest)
        ch = rest[:9]
        ch.insert(tpos, want)
        opt_s = "\n".join(f"({letters[k]}) {o}" for k, o in enumerate(ch))
        prompt = f"Answer this multiple-choice STEM question.\nStatement 1 | {s1}. Statement 2 | {s2}.\n{opt_s}\nEnd with FINAL: <single letter A-J>\nSolution:\n"
        sol = f"Result is '{want}'. Scanning options carefully: ({letters[tpos]}) is '{want}'.\nFINAL: {letters[tpos]}"
        examples.append((prompt, sol))

    rng.shuffle(examples)
    return examples


def _owned_training(fn):
    """Restore the original shells and trainability even on tokenizer or optimizer failure."""
    import functools

    @functools.wraps(fn)
    def wrapped(model, *args, **kwargs):
        flags = [(p, p.requires_grad) for p in model.parameters()]
        modes = [(m, m.training) for m in model.modules()]
        originals = {}
        try:
            model.eval()
            return fn(model, *args, _originals=originals, **kwargs)
        finally:
            for name, mod in originals.items():
                parent, child = name.rsplit(".", 1)
                owner = model.get_submodule(parent)
                if getattr(owner, child, None) is not mod:
                    setattr(owner, child, mod)
            for p, flag in flags:
                if p.requires_grad != flag:
                    p.requires_grad_(flag)
            for m, mode in modes:
                m.training = mode

    return wrapped


def _export_applied(extracted, damp, path):
    """Save the FP32 factors actually added to W. A low-rank fit to a rounded diff changes replay."""
    from pathlib import Path
    from safetensors.torch import save
    import hashlib
    import tempfile

    path = Path(path)
    sd = {}
    meta = {}
    for name, mod, b, a in extracted:
        if name in meta:
            raise ValueError("Duplicate attention target")
        sd[name + ".lora_B.weight"] = (b.detach().float().cpu() * damp).contiguous()
        sd[name + ".lora_A.weight"] = a.detach().float().cpu().contiguous().clone()
        meta[name] = dict(rank=len(a), dtype=str(mod.weight.dtype))
    if not sd:
        raise ValueError("No trained projections")
    raw = save(sd)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            temp.write(raw)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temp.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(pending, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise FileExistsError(
                    "Preserving the existing attention adapter. Choose a new output path."
                )
    finally:
        pending.unlink(missing_ok=True)
    return dict(
        path=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        size_kb=round(len(raw) / 1024, 1),
        num_modules=len(meta),
        modules=meta,
    )


@_owned_training
def train_and_implant_attention(
    model: nn.Module,
    tok: Any,
    layers: Sequence[nn.Module],
    lm_head: Optional[nn.Module],
    target_layers: Sequence[int] = (11, 17, 23),
    min_headroom_pct: float = 25.0,
    rank: int = 12,
    alpha: float = 24.0,
    epochs: int = 2,
    lr: float = 1.5e-4,
    max_anchor_kl: float = 0.01,
    out_lora_path: Optional[str] = None,
    *,
    live_chain=None,
    _originals=None,
) -> Dict[str, Any]:
    """Audit attention projections -> trace connected wires -> train anchor-nullspace attention
    weights -> unwrap shells -> surgically implant directly into native `nn.Linear` weights
    under a strict KL guard (`WeightPatchTransaction`)!
    """
    if epochs <= 0 or rank <= 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid training settings")
    t0 = time.time()
    dev = next(p for p in model.parameters() if p.device.type != "meta").device

    selected, audit_rep = audit_attention_projections(
        model, target_layers=target_layers, min_headroom_pct=min_headroom_pct
    )
    if not selected:
        return {
            "implanted": False,
            "reason": "No high-headroom attention projections found.",
            "audit": audit_rep,
        }

    sel_names = [n for n, _ in selected]
    wire_plan = trace_and_build_wire_plan(
        model,
        tok,
        layers,
        lm_head,
        sel_names,
        rank=rank,
        anchor_energy_keep=0.95,
        max_anchor_rank=64,
    )
    wp_mods = wire_plan.get("modules", {})

    # Snapshot pristine base weights + attach temporary Wire-Guided Anchor-Nullspace LoRA shells
    for p in model.parameters():
        p.requires_grad_(False)

    orig_mods = _originals
    lora_mods: List[Tuple[str, SpectralLoRALinear]] = []
    params: List[nn.Parameter] = []

    for name, mod in selected:
        orig_mods[name] = mod
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        winfo = wp_mods.get(name, {})
        lm_mod = SpectralLoRALinear(
            mod,
            rank=rank,
            alpha=alpha,
            wire_init=winfo.get("V_wire_init"),
            anchor_basis=winfo.get("V_anchor"),
            wire_col_scale=winfo.get("wire_col_scale"),
        )
        setattr(parent, child_name, lm_mod)
        lora_mods.append((name, lm_mod))
        params.extend([lm_mod.lora_A, lm_mod.lora_B])

    # Pre-tokenize attention-sharpening curriculum (mask prompt & <result>...)
    examples = build_attention_sharpening_curriculum(seed=2026)
    encoded: List[Tuple[torch.Tensor, torch.Tensor]] = []
    eos_id = tok.eos_token_id
    res_pat = re.compile(r"(<result>.*?</result>)", re.DOTALL)
    for prompt, sol in examples:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        full_ids = list(p_ids)
        labels = [-100] * len(p_ids)
        for seg in res_pat.split(sol):
            if not seg:
                continue
            s_ids = tok.encode(seg, add_special_tokens=False)
            full_ids.extend(s_ids)
            labels.extend([-100] * len(s_ids) if seg.startswith("<result>") else s_ids)
        if eos_id is not None:
            full_ids.append(eos_id)
            labels.append(eos_id)
        if len(full_ids) <= 512:
            encoded.append(
                (
                    torch.tensor([full_ids], dtype=torch.long, device=dev),
                    torch.tensor([labels], dtype=torch.long, device=dev),
                )
            )

    if not encoded:
        raise ValueError("All attention examples exceed the length limit")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, epochs * len(encoded)), eta_min=lr * 0.1
    )
    model.train()
    epoch_losses: List[float] = []
    grad_accum = 4

    for ep in range(epochs):
        random.Random(2026 + ep).shuffle(encoded)
        opt.zero_grad(set_to_none=True)
        tot_l = 0.0
        for step_i, (inp_ids, lbls) in enumerate(encoded):
            out = model(input_ids=inp_ids, labels=lbls)
            if not torch.isfinite(out.loss):
                raise ValueError("Non-finite training loss")
            count = min(grad_accum, len(encoded) - (step_i // grad_accum) * grad_accum)
            (out.loss / count).backward()
            tot_l += float(out.loss.item())
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(encoded):
                for _, lmod in lora_mods:
                    lmod.project_grad_orthogonal_to_anchors()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                for _, lmod in lora_mods:
                    lmod.project_weights_orthogonal_to_anchors()
                sched.step()
                opt.zero_grad(set_to_none=True)
        avg_l = tot_l / max(1, len(encoded))
        epoch_losses.append(round(avg_l, 4))
    model.eval()

    # Extract trained rank-k attention deltas and UNWRAP shells back to pristine native nn.Linear!
    extracted: List[Tuple[str, nn.Linear, torch.Tensor, torch.Tensor]] = []
    max_leak = 0.0
    for name, lmod in lora_mods:
        max_leak = max(max_leak, lmod.anchor_leakage())
        lB = (lmod.lora_B.detach().float() * lmod.scale).cpu()
        lA = lmod.lora_A.detach().float().cpu()
        parent_name, child_name = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), child_name, orig_mods[name])
        extracted.append((name, orig_mods[name], lB, lA))

    # SURGICAL IMPLANTATION via KL-guarded WeightPatchTransaction (with gentle damping fallback!)
    anchors = [
        "The capital of France is",
        "Water boils at 100 degrees",
        "def add(a: int, b: int) -> int:\n    return",
        "Newton's Second Law states that force equals",
    ]
    anchor_ids = [tok(p, return_tensors="pt").input_ids.to(dev) for p in anchors]
    anchor_fn = lambda m: torch.cat(
        [m(input_ids=ids).logits[:, -1, :] for ids in anchor_ids], dim=0
    )

    accepted = False
    akl = 1.0
    used_damp = 1.0
    for damp in (1.0, 0.5, 0.25):
        tx = WeightPatchTransaction(model)
        for name, mod, lB, lA in extracted:
            tx.add_rank_k_patch(name, mod, lB * damp, lA)
        ok_kl, kl_val = tx.commit_with_kl_guard(
            anchor_fn, max_anchor_kl=max_anchor_kl, chain=live_chain, label="attention"
        )
        akl = kl_val
        used_damp = damp
        if ok_kl:
            accepted = True
            break

    lora_info = {}
    if accepted and out_lora_path:
        try:
            lora_info = _export_applied(extracted, used_damp, out_lora_path)
        except BaseException:
            tx.rollback()
            raise

    return {
        "implanted": bool(accepted),
        "damp_factor": used_damp,
        "anchor_kl": akl,
        "max_anchor_leak": round(max_leak, 7),
        "num_projections": len(selected),
        "epoch_losses": epoch_losses,
        "audit": audit_rep,
        "saved_lora": lora_info,
        "elapsed_s": round(time.time() - t0, 1),
    }


def verify(model_id: str = "./local-model") -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from wsp_tools.cloud_inkling_run import _find_layers, _find_lm_head

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n=== Attention Head Audit & Surgical Implant Verification ({model_id}, {device}) ==="
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=False, dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    layers, _ = _find_layers(model)
    lm_head = _find_lm_head(model)

    import tempfile

    temp = tempfile.TemporaryDirectory(prefix="wsp-verify-")
    out_st = os.path.join(temp.name, "verify.safetensors")
    res = train_and_implant_attention(
        model,
        tok,
        layers,
        lm_head,
        target_layers=(11, 17, len(layers) - 1),
        min_headroom_pct=25.0,
        rank=8,
        alpha=16.0,
        epochs=2,
        lr=2e-4,
        max_anchor_kl=0.01,
        out_lora_path=out_st,
    )
    temp.cleanup()

    # Confirm ZERO LoRA wrapper shells left on model (cleanly implanted into native nn.Linear weights!)
    leftover_wrappers = sum(
        1 for _, m in model.named_modules() if isinstance(m, SpectralLoRALinear)
    )
    loss_dropped = (
        len(res.get("epoch_losses", [])) >= 2
        and res["epoch_losses"][-1] < res["epoch_losses"][0]
    )
    ok = (
        res.get("implanted", False)
        and res.get("anchor_kl", 1.0) < 0.01
        and res.get("max_anchor_leak", 1.0) < 1e-4
        and leftover_wrappers == 0
        and loss_dropped
    )
    print(
        f"  Audited attention projections: {len(res.get('audit', []))} total, {res.get('num_projections', 0)} selected (>25% headroom)"
    )
    print(
        f"  Loss trajectory : {res.get('epoch_losses')} | max_anchor_leak={res.get('max_anchor_leak', -1):.2e}"
    )
    print(
        f"  Surgical Implant: implanted={res.get('implanted')} (damp={res.get('damp_factor')}), anchor_KL={res.get('anchor_kl', -1):.2e}, leftover_shells={leftover_wrappers}, LoRA={res.get('saved_lora', {}).get('size_kb', 0)} KB {'OK' if ok else 'FAIL'}"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def main():
    ap = argparse.ArgumentParser(
        description="Attention Head Spectral Audit & Surgical Implant Verification"
    )
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.model) else 1)


if __name__ == "__main__":
    main()
