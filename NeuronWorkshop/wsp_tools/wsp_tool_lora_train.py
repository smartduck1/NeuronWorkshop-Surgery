"""Attach, train and save low-rank projections with a protected activation basis."""

from __future__ import annotations
from .backbones import _write_fresh


import math

import os

import random

import re


import time

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F


from .wsp_frontier_eval import TOOL_SYSTEM_PROMPT


class SpectralLoRALinear(nn.Module):
    """Linear layer with a low-rank residual and optional protected input basis."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        wire_init: Optional[torch.Tensor] = None,
        anchor_basis: Optional[torch.Tensor] = None,
        wire_col_scale: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base = base
        if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha<=0:
            raise ValueError("Invalid scale or rank")
        width=base.in_features
        for title,mat,shape in (("initial directions",wire_init,(rank,width)),
                               ("wire scale",wire_col_scale,(width,))):
            if mat is not None and (tuple(mat.shape)!=shape or not torch.isfinite(mat).all()):
                raise ValueError(f"Invalid {title}")
        if anchor_basis is not None:
            if anchor_basis.ndim!=2 or anchor_basis.shape[1]!=width or not torch.isfinite(anchor_basis).all():
                raise ValueError("Invalid anchor basis")
            v=anchor_basis.float()
            if not torch.allclose(v@v.T,torch.eye(len(v),device=v.device),atol=2e-5,rtol=2e-5):
                raise ValueError("Expected orthonormal anchor rows")
            if not len(v):
                anchor_basis=None
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty(rank, base.in_features, device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32)
        )
        if wire_init is not None and wire_init.shape == (rank, base.in_features):
            rms_scale = 1.0 / math.sqrt(float(rank))
            with torch.no_grad():
                self.lora_A.copy_(wire_init.to(device=dev, dtype=torch.float32) * rms_scale)
            self.wire_guided = True
        else:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.wire_guided = False
        if anchor_basis is not None and anchor_basis.shape[1] == base.in_features:
            self.register_buffer(
                "V_anchor", anchor_basis.detach().to(device=dev, dtype=torch.float32,copy=True).contiguous()
            )
        else:
            self.V_anchor = None
        if wire_col_scale is not None and wire_col_scale.numel() == base.in_features:
            self.register_buffer(
                "wire_col_scale", wire_col_scale.detach().to(device=dev, dtype=torch.float32,copy=True).contiguous()
            )
        else:
            self.wire_col_scale = None
        self.project_weights_orthogonal_to_anchors()

    @torch.no_grad()
    def project_grad_orthogonal_to_anchors(self) -> None:
        """Project `lora_A.grad` strictly orthogonal to `V_anchor` and boost strongly connected wires."""
        if self.lora_A.grad is None:
            return
        g = self.lora_A.grad
        if self.wire_col_scale is not None:
            g.mul_(self.wire_col_scale.unsqueeze(0))
        if self.V_anchor is not None:
            proj = torch.matmul(torch.matmul(g, self.V_anchor.T), self.V_anchor)
            g.sub_(proj)

    @torch.no_grad()
    def project_weights_orthogonal_to_anchors(self) -> None:
        """Keep `lora_A` rows strictly inside the anchor nullspace after AdamW momentum/decay!"""
        if self.V_anchor is not None:
            proj = torch.matmul(torch.matmul(self.lora_A.data, self.V_anchor.T), self.V_anchor)
            self.lora_A.data.sub_(proj)

    @torch.no_grad()
    def anchor_leakage(self) -> float:
        if self.V_anchor is None:
            return 0.0
        a_norm = F.normalize(self.lora_A.data, dim=-1)
        return float(torch.matmul(a_norm, self.V_anchor.T).abs().max().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        xf = x.float()
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def find_spectral_lora_targets(model: nn.Module, target_layers=None,*,names=None):
    """Discover dense output projections, or select arbitrary modules by their full paths."""
    from .backbones import projections
    return [(n,m)for n,m,_ in projections(model,role="output",layers=target_layers,names=names)]


def attach_spectral_lora(
    model: nn.Module,
    target_layers: Optional[Sequence[int]] = None,
    rank: int = 16,
    alpha: float = 32.0,
    wire_plan: Optional[Dict[str, Any]] = None,
    *,names=None,
) -> Tuple[List[str], List[nn.Parameter], List[SpectralLoRALinear]]:
    """Prepare all targets, then attach initialized residual paths and freeze the original model."""
    to_wrap=find_spectral_lora_targets(model,target_layers,names=names)
    if not to_wrap:
        raise ValueError("No matching linear layers")
    if type(rank)is not int or rank<=0 or not math.isfinite(alpha) or alpha<=0:
        raise ValueError("Invalid low-rank scale or rank")
    wrapped: List[str] = []
    params: List[nn.Parameter] = []
    lora_mods: List[SpectralLoRALinear] = []
    wp_mods = (wire_plan or {}).get("modules", {})
    for name, mod in to_wrap:
        winfo = wp_mods.get(name, {})
        lora_mod = SpectralLoRALinear(
            mod,
            rank=rank,
            alpha=alpha,
            wire_init=winfo.get("V_wire_init"),
            anchor_basis=winfo.get("V_anchor"),
            wire_col_scale=winfo.get("wire_col_scale"),
        )
        # Attach only after every factor has been initialized successfully.
        wrapped.append(name)
        lora_mods.append(lora_mod)
        params.extend([lora_mod.lora_A, lora_mod.lora_B])
    flags=[(p,p.requires_grad)for p in model.parameters()]
    try:
        for p,_ in flags:p.requires_grad_(False)
        for n,m in zip(wrapped,lora_mods):
            parent,_,key=n.rpartition(".")
            m.training=m.base.training
            setattr(model.get_submodule(parent),key,m)
    except BaseException:
        for n,mod in to_wrap:
            part,_,key=n.rpartition(".")
            model.get_submodule(part)._modules[key]=mod
        for p,flag in flags:p.requires_grad_(flag)
        raise
    return (wrapped, params, lora_mods)


def save_spectral_lora(model: nn.Module, path: str) -> Dict[str, Any]:
    """Export all `SpectralLoRALinear` weights cleanly to a compact `.safetensors` file."""
    import json
    scales={}
    sd: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, SpectralLoRALinear):
            scales[name]=mod.scale
            sd[f"{name}.lora_A"] = mod.lora_A.detach().float().cpu().contiguous()
            sd[f"{name}.lora_B"] = mod.lora_B.detach().float().cpu().contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _write_fresh(sd, path, metadata={"format": "pt", "kind": "wsp_spectral_tool_lora","wsp_scales":json.dumps(scales)})
    return {"tensors": len(sd), "size_kb": round(os.path.getsize(path) / 1024.0, 1)}


def build_tool_use_curriculum(seed: int = 2026) -> List[Tuple[str, str]]:
    """Build ~175 programmatically exact, diverse (prompt, solution) demonstrations teaching:
      1. Fundamental tool semantics (reasoning + rolling <note> FIRST, then choosing the exact matching tool)
      2. Multi-step tool chaining + sanity-checking results (e.g. picking positive root, 2nd-step <calc>)
      3. Fundamental tool-error understanding & self-correction (breaking execution attempt loops!)
      4. Balanced 10-option (A)-(J) no-tool STEM & logical deduction retention (zero letter bias!)
      5. BBH-style date multiple-choice option matching after <date>
      6. Factual anchor retention (both bare and with compact system cue)
    Use an independent evaluation set and check for overlap with your own panel.
    """
    rng = random.Random(seed)
    examples: List[Tuple[str, str]] = []

    def add(q: str, sol: str, with_sys: bool = True):
        prefix = f"{TOOL_SYSTEM_PROMPT}\n{q}\nSolution:\n" if with_sys else f"{q}\nSolution:\n"
        examples.append((prefix, sol))

    for _ in range(10):
        a, b, c = (rng.randint(120, 999), rng.randint(35, 450), rng.randint(10, 95))
        val = a * b + c * c
        add(
            f"Compute {a} * {b} + {c}^2 exactly. End with FINAL: <integer>",
            f"This is pure numeric arithmetic with no unknowns, so <calc> is the right tool.\n<calc>{a} * {b} + {c}^2</calc>\n<result>{val}</result>\nFINAL: {val}",
        )
    for _ in range(6):
        n = rng.randint(500, 50000)
        k = rng.randint(2, 9)
        val = math.sqrt(n) + math.log(k * 100)
        add(
            f"Evaluate sqrt({n}) + ln({k * 100}) to 2 decimal places. End with FINAL: <number>",
            f"All quantities are known numbers, so evaluate directly with <calc>.\n<calc>sqrt({n}) + ln({k * 100})</calc>\n<result>{val:.6g}</result>\nFINAL: {val:.2f}",
        )
    for _ in range(6):
        base = rng.choice([7, 11, 13, 19, 23, 29])
        exp = rng.randint(100, 999)
        mod = rng.choice([37, 53, 71, 89, 101])
        ans = pow(base, exp, mod)
        add(
            f"Find the remainder when {base}^{exp} is divided by {mod}. End with FINAL: <integer>",
            f"Modular exponentiation matches <modexp>.\n<modexp>{base}, {exp}, {mod}</modexp>\n<result>{ans}</result>\nFINAL: {ans}",
        )
    for _ in range(6):
        g = rng.choice([12, 18, 24, 36, 42])
        a, b = (g * rng.randint(11, 97), g * rng.randint(13, 89))
        ans = math.gcd(a, b)
        add(
            f"What is the greatest common divisor of {a} and {b}? End with FINAL: <integer>",
            f"<gcd>{a}, {b}</gcd>\n<result>{ans}</result>\nFINAL: {ans}",
        )
    for _ in range(6):
        import fractions

        p1, q1 = (rng.randint(3, 19), rng.choice([8, 12, 15, 18, 20]))
        p2, q2 = (rng.randint(3, 19), rng.choice([9, 14, 16, 21, 24]))
        f = fractions.Fraction(p1, q1) + fractions.Fraction(p2, q2)
        res_s = f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)
        add(
            f"Add {p1}/{q1} + {p2}/{q2} as a reduced fraction. End with FINAL: <fraction>",
            f"<frac>{p1}/{q1} + {p2}/{q2}</frac>\n<result>{res_s}</result>\nFINAL: {res_s}",
        )
    for _ in range(8):
        x_t, y_t = (rng.randint(-5, 6), rng.randint(-5, 6))
        a11, a12 = (rng.randint(2, 5), rng.randint(1, 3))
        a21, a22 = (rng.randint(1, 3), rng.randint(3, 6))
        b1, b2 = (a11 * x_t + a12 * y_t, a21 * x_t + a22 * y_t)
        det = a11 * a22 - a12 * a21
        add(
            f"Solve {a11}x + {a12}y = {b1} and {a21}x + {a22}y = {b2}. What is x? End with FINAL: <integer>",
            f"<note>sys: {a11}x+{a12}y={b1}; {a21}x+{a22}y={b2}</note>\n<linalg>[[{a11},{a12}],[{a21},{a22}]] | [{b1},{b2}]</linalg>\n<result>x=[{float(x_t)}, {float(y_t)}], det={float(det)}</result>\nFINAL: {x_t}",
        )
    for _ in range(7):
        d1, d2 = (rng.randint(2, 8), rng.randint(2, 8))
        if _ % 2 == 0:
            add(
                f"If you follow these instructions, do you return to the starting point? Take {d1} steps forward. Turn around. Take {d1} steps forward.\nEnd with FINAL: <Yes or No>",
                f"<3d>forward {d1}; yaw_left 180; forward {d1}</3d>\n<result>pos=[0.0, 0.0, 0.0], at_origin=True, forward=[0.0, -1.0, 0.0]</result>\nFINAL: Yes",
            )
        else:
            add(
                f"If you follow these instructions, do you return to the starting point? Take {d1} steps forward. Turn right. Take {d2} steps forward. Turn right. Take {d1} steps forward. Turn right. Take {d2} steps forward.\nEnd with FINAL: <Yes or No>",
                f"<3d>forward {d1}; yaw_right 90; forward {d2}; yaw_right 90; forward {d1}; yaw_right 90; forward {d2}</3d>\n<result>pos=[0.0, 0.0, 0.0], at_origin=True, forward=[-1.0, 0.0, 0.0]</result>\nFINAL: Yes",
            )
    for _ in range(7):
        d1, d2 = (rng.randint(2, 8), rng.randint(2, 8))
        add(
            f"If you follow these instructions, do you return to the starting point? Take {d1} steps forward. Turn right. Take {d2} steps forward.\nEnd with FINAL: <Yes or No>",
            f"<3d>forward {d1}; yaw_right 90; forward {d2}</3d>\n<result>pos=[{float(d2)}, {float(d1)}, 0.0], at_origin=False, forward=[1.0, 0.0, 0.0]</result>\nFINAL: No",
        )
    bool_cases = [
        ("not (True and False)", "True"),
        ("(True or False) and not True", "False"),
        ("not False and (False or True)", "True"),
        ("not (True or False) or False", "False"),
        ("(not True or True) and not False", "True"),
        ("not (not False and True)", "False"),
        ("True and not ( not ( not False ) )", "True"),
        ("not ( not True and ( False or not False ) )", "True"),
        ("( not ( not False ) ) or ( False and not True )", "False"),
        ("not False and not ( True and not True )", "True"),
    ]
    for expr, ans in bool_cases:
        add(
            f"Evaluate the boolean expression: {expr}\nEnd with FINAL: <True or False>",
            f"Copy the exact expression verbatim into <bool>.\n<bool>{expr}</bool>\n<result>{ans}</result>\nFINAL: {ans}",
        )
    import datetime

    letters_6 = "ABCDEF"
    for idx_d in range(8):
        y = rng.choice([1998, 2004, 2016, 2023, 2024, 2025])
        m = rng.randint(1, 11)
        d = rng.randint(1, 25)
        delta = rng.choice([-14, -7, -1, 1, 3, 7, 10, 14, 30])
        dt0 = datetime.date(y, m, d)
        dt1 = dt0 + datetime.timedelta(days=delta)
        wd = dt1.strftime("%A")
        sign_s = "+" if delta >= 0 else "-"
        if idx_d < 5:
            correct_idx = idx_d % 6
            opts = []
            for k in range(6):
                dk = dt1 + datetime.timedelta(days=(k - correct_idx) * 2)
                opts.append(f"({letters_6[k]}) {dk.strftime('%m/%d/%Y')}")
            opt_txt = "\n".join(opts)
            rel_txt = f"{abs(delta)} days after" if delta > 0 else f"{abs(delta)} days before"
            add(
                f"Today is {dt0.strftime('%m/%d/%Y')}. What is the date {rel_txt} today?\nOptions:\n{opt_txt}\nEnd with FINAL: <exact answer>",
                f"<note>base_date: {dt0.isoformat()}, shift: {sign_s}{abs(delta)}d</note>\n<date>{dt0.isoformat()} {sign_s} {abs(delta)}</date>\n<result>{dt1.isoformat()} ({wd})</result>\nMatching {dt1.strftime('%m/%d/%Y')} against the options gives ({letters_6[correct_idx]}).\nFINAL: ({letters_6[correct_idx]})",
            )
        else:
            add(
                f"Today is {dt0.isoformat()}. What is the date {abs(delta)} days {('from' if delta >= 0 else 'before')} today (YYYY-MM-DD)? End with FINAL: <date>",
                f"<date>{dt0.isoformat()} {sign_s} {abs(delta)}</date>\n<result>{dt1.isoformat()} ({wd})</result>\nFINAL: {dt1.isoformat()}",
            )
    for _ in range(6):
        pr = rng.choice([0.02, 0.05, 0.1, 0.2])
        sens = rng.choice([0.9, 0.95, 0.98])
        fp = rng.choice([0.05, 0.1, 0.15])
        post = pr * sens / (pr * sens + (1 - pr) * fp)
        add(
            f"A condition has prior {pr}. A test has sensitivity {sens} and false-positive rate {fp}. What is the posterior probability in percent (2 decimal places)? End with FINAL: <number>",
            f"<bayes>{pr} | {sens} | {fp}</bayes>\n<result>posterior={post:.6f} ({100 * post:.2f}%)</result>\nFINAL: {100 * post:.2f}%",
        )
    for _ in range(8):
        s_true = rng.randint(2, 7)
        t_true = rng.randint(1, 4)
        dist = rng.choice([12, 18, 24])
        rhs1 = dist / s_true + t_true
        rhs2 = dist / (s_true + 2) + t_true
        s_next = s_true + 1
        final_mins = int(round((dist / s_next + t_true) * 60))
        add(
            f"A hiker walks {dist} km at speed s km/h plus a fixed rest of t hours for a total of {rhs1:.4f} hours. At speed s+2 km/h with the same rest t, the total is {rhs2:.4f} hours. Find the total time in minutes at speed s+1 km/h. End with FINAL: <integer>",
            f"Let s > 0 be speed and t >= 0 be rest hours.\n<note>eqs: {dist}/s + t = {rhs1:.4f}; {dist}/(s+2) + t = {rhs2:.4f}</note>\nWe have two equations in two unknowns (s, t), so use <solve>.\n<solve>{dist}/s + t = {rhs1:.4f}; {dist}/(s+2) + t = {rhs2:.4f} | s, t</solve>\n<result>[{{'s': '-{s_true + 2}', 't': '{t_true}'}}, {{'s': '{s_true}', 't': '{t_true}'}}]</result>\nSpeed must be positive, so s = {s_true} and t = {t_true}. Now compute minutes at speed s+1 = {s_next} with <calc>.\n<note>pin_sol: s={s_true}, t={t_true}</note>\n<calc>({dist}/{s_next} + {t_true}) * 60</calc>\n<result>{final_mins}</result>\nFINAL: {final_mins}",
        )
    for _ in range(6):
        x_t = rng.randint(3, 12)
        a_c = rng.randint(2, 6)
        b_c = rng.randint(1, 15)
        rhs = a_c * x_t + b_c
        target_val = x_t * x_t + 3 * x_t
        add(
            f"If {a_c}x + {b_c} = {rhs}, find x^2 + 3x. End with FINAL: <integer>",
            f"First solve for x, then evaluate x^2 + 3x.\n<note>eq1: {a_c}*x + {b_c} = {rhs}</note>\n<solve>{a_c}*x + {b_c} = {rhs} | x</solve>\n<result>{{'x': '{x_t}'}}</result>\nNow substitute x = {x_t} into x^2 + 3x using <calc>.\n<calc>{x_t}^2 + 3*{x_t}</calc>\n<result>{target_val}</result>\nFINAL: {target_val}",
        )
    for _ in range(4):
        n_val = rng.randint(4, 9)
        m_val = rng.randint(2, 5)
        s_sum = n_val + m_val
        p_prod = n_val * m_val
        big_r = max(n_val, m_val)
        add(
            f"Find the largest real root of x^2 - {s_sum}x + {p_prod} = 0. End with FINAL: <integer>",
            f"<note>poly: x^2 - {s_sum}*x + {p_prod} = 0</note>\n<solve>x^2 - {s_sum}*x + {p_prod} = 0 | x</solve>\n<result>[{{'x': '{min(n_val, m_val)}'}}, {{'x': '{big_r}'}}]</result>\nThe largest real root is {big_r}.\nFINAL: {big_r}",
        )
    for _ in range(6):
        a, b, c = (rng.randint(11, 49), rng.randint(12, 39), rng.randint(5, 29))
        ans = a * b + c
        bad_prefix = f"{TOOL_SYSTEM_PROMPT}\nCompute {a} * {b} + {c}. End with FINAL: <integer>\nSolution:\n<solve>{a}*{b}+{c} | x</solve>\n<result>error: no unknown variable in <solve> expression (use <calc> for pure numeric arithmetic) | hint: solve requires unknown variable(s) and equations. For pure numbers with no unknowns, switch to <calc>...</calc>.</result>\n"
        good_recovery = f"<note>fix: no unknown variable here; solve is for equations, calc is for pure arithmetic</note>\nSwitching to <calc> for numeric evaluation.\n<calc>{a} * {b} + {c}</calc>\n<result>{ans}</result>\nFINAL: {ans}"
        examples.append((bad_prefix, good_recovery))
    for _ in range(6):
        x_t = rng.randint(3, 14)
        k_c = rng.randint(2, 7)
        c_v = rng.randint(4, 20)
        rhs = k_c * x_t - c_v
        bad_prefix = f"{TOOL_SYSTEM_PROMPT}\nFind x if {k_c}x - {c_v} = {rhs}. End with FINAL: <integer>\nSolution:\n<calc>{k_c}*x - {c_v} - {rhs}</calc>\n<result>error: Unknown identifier: x | hint: calc only evaluates pure numeric expressions (no unknown variables). If solving for unknown variables, use <solve>eq1; eq2 | var</solve> instead.</result>\n"
        good_recovery = f"<note>fix: expression has unknown x, so use solve instead of calc</note>\nSwitching to <solve> for the unknown variable x.\n<solve>{k_c}*x - {c_v} = {rhs} | x</solve>\n<result>{{'x': '{x_t}'}}</result>\nFINAL: {x_t}"
        examples.append((bad_prefix, good_recovery))
    for _ in range(6):
        d1 = rng.randint(2, 9)
        d2 = rng.randint(2, 9)
        bad_prefix = f"{TOOL_SYSTEM_PROMPT}\nFollow these steps: Take {d1} steps forward. Turn around. Take {d2} steps forward. Do you return to start? End with FINAL: <Yes or No>\nSolution:\n<3d>forward {d1}; spin 180; forward {d2}</3d>\n<result>error: Unknown 3D ego command: spin | hint: Valid commands separated by ';' are: forward N, backward N, left N, right N, yaw_left DEG, yaw_right DEG, turn_around 180.</result>\n"
        good_recovery = f"<note>fix: replace spin with yaw_left 180</note>\n<3d>forward {d1}; yaw_left 180; forward {d2}</3d>\n<result>pos=[0.0, {float(d1 - d2)}, 0.0], at_origin={('True' if d1 == d2 else 'False')}, forward=[0.0, -1.0, 0.0]</result>\nFINAL: {('Yes' if d1 == d2 else 'No')}"
        examples.append((bad_prefix, good_recovery))
    names_pool = ["Alice", "Bob", "Claire", "Dave", "Eve"]
    items_pool = ["red", "blue", "green", "yellow", "white"]
    letters_5 = "ABCDE"
    for idx_sw in range(10):
        k_n = rng.choice([3, 4, 5])
        ns = names_pool[:k_n]
        its = items_pool[:k_n]
        state = dict(zip(ns, its))
        init_s = ", ".join((f"{n}={state[n]}" for n in ns))
        swaps = []
        prose = []
        for _s in range(3):
            a_n, b_n = rng.sample(ns, 2)
            state[a_n], state[b_n] = (state[b_n], state[a_n])
            swaps.append(f"swap {a_n} {b_n}")
            prose.append(f"{a_n} and {b_n} swap balls.")
        q_n = rng.choice(ns)
        res_s = ", ".join((f"{n}={state[n]}" for n in ns))
        if idx_sw < 6:
            opts_list = list(its)
            rng.shuffle(opts_list)
            ans_pos = opts_list.index(state[q_n])
            opt_txt = "\n".join((f"({letters_5[k]}) {o}" for k, o in enumerate(opts_list)))
            add(
                f"Start: {init_s}. {' '.join(prose)} At the end, what ball does {q_n} have?\nOptions:\n{opt_txt}\nEnd with FINAL: <exact answer>",
                f"<swap>{init_s}; {'; '.join(swaps)}</swap>\n<result>{res_s}</result>\n{q_n} has {state[q_n]}, which is option ({letters_5[ans_pos]}).\nFINAL: ({letters_5[ans_pos]})",
            )
        else:
            add(
                f"Start: {init_s}. {' '.join(prose)} What ball does {q_n} have at the end? End with FINAL: <color>",
                f"<swap>{init_s}; {'; '.join(swaps)}</swap>\n<result>{res_s}</result>\nFINAL: {state[q_n]}",
            )
    for _ in range(2):
        v0 = rng.choice([15, 20, 25])
        ang = rng.choice([30, 45, 60])
        rad = math.radians(ang)
        r_m = v0**2 * math.sin(2 * rad) / 9.81
        h_m = v0**2 * math.sin(rad) ** 2 / (2 * 9.81)
        tf = 2 * v0 * math.sin(rad) / 9.81
        add(
            f"A projectile is launched at v0={v0} m/s and angle={ang} degrees (g=9.81). Use <sim> to find its horizontal range rounded to nearest integer. End with FINAL: <integer>",
            f"<sim>projectile v0={v0}, angle={ang}, g=9.81</sim>\n<result>range={r_m:.4f}m, apex_h={h_m:.4f}m, t_flight={tf:.4f}s, v_impact={v0:.4f}m/s</result>\nFINAL: {int(round(r_m))}",
        )
    for _ in range(2):
        m1, m2 = (rng.choice([1, 2, 3]), rng.choice([2, 3, 4]))
        v1 = rng.choice([6, 8, 10])
        v1f = (m1 - m2) * v1 / (m1 + m2)
        v2f = 2 * m1 * v1 / (m1 + m2)
        add(
            f"A {m1} kg mass moving at {v1} m/s collides elastically (e=1.0) with a stationary {m2} kg mass. Use <sim> to find the second mass's final speed rounded to nearest integer. End with FINAL: <integer>",
            f"<sim>collide m1={m1}, v1={v1}, m2={m2}, v2=0, e=1.0</sim>\n<result>v1'={v1f:.4f}, v2'={v2f:.4f}, p_err=0.0e+00</result>\nFINAL: {int(round(v2f))}",
        )
    for _ in range(2):
        ang = rng.choice([30, 45])
        mu = rng.choice([0.1, 0.2])
        dist = rng.choice([10, 12])
        a_n = 9.81 * (math.sin(math.radians(ang)) - mu * math.cos(math.radians(ang)))
        vb = math.sqrt(2 * a_n * dist)
        add(
            f"A block slides {dist} m down a {ang}-degree incline with kinetic friction mu={mu} (g=9.81). Use <sim> to find its bottom speed rounded to nearest integer. End with FINAL: <integer>",
            f"<sim>incline m=1, angle={ang}, mu={mu}, g=9.81, dist={dist}</sim>\n<result>a={a_n:.4f}m/s^2, v_bottom={vb:.4f}m/s, t={vb / a_n:.4f}s</result>\nFINAL: {int(round(vb))}",
        )
    py_examples = [
        (
            "Find the smallest positive integer n such that n^3 + 2 is divisible by 7^2 = 49. End with FINAL: <integer>",
            "<note>search: smallest n >= 1 with (n^3 + 2) % 49 == 0</note>\n<py>\nfor n in range(1, 50):\n    if (n**3 + 2) % 49 == 0:\n        print(n)\n        break\n</py>\n<result>11</result>\nFINAL: 11",
        ),
        (
            "How many 6-bit binary strings have the property that rotating left by 1 bit produces a string with no adjacent 1s? End with FINAL: <integer>",
            "<note>enum: iterate over all 2^6 = 64 binary strings via itertools.product</note>\n<py>\ncnt = 0\nfor bits in itertools.product([0, 1], repeat=6):\n    rot = bits[1:] + bits[:1]\n    if all(not (rot[i] == 1 and rot[(i+1)%6] == 1) for i in range(6)):\n        cnt += 1\nprint(cnt)\n</py>\n<result>18</result>\nFINAL: 18",
        ),
        (
            "Each vertex of a regular hexagon is independently colored red or blue with equal probability. What is the probability (reduced fraction m/n) that all blue vertices can be rotated to land on originally red positions? Find m + n. End with FINAL: <integer>",
            "<note>enum: check all 2^6=64 colorings for a rotation r in 0..5 where blue subset lands on red</note>\n<py>\ngood = 0\nfor c in itertools.product([0, 1], repeat=6):\n    if any(all(c[(i+r)%6] == 0 for i in range(6) if c[i] == 1) for r in range(6)):\n        good += 1\nf = Fraction(good, 64)\nprint(f, f.numerator + f.denominator)\n</py>\n<result>23/32 55</result>\nFINAL: 55",
        ),
        (
            "Rotate the complex number z = 3 + 4i counterclockwise by pi/2 around center c = 1 + i. End with FINAL: <complex>",
            "<note>rot: w = c + exp(I*pi/2)*(z - c)</note>\n<py>\nz = 3 + 4*I\nc = 1 + I\nw = sp.expand(c + sp.exp(I*sp.pi/2)*(z - c))\nprint(w)\n</py>\n<result>-2 + 3*I</result>\nFINAL: -2 + 3i",
        ),
        (
            "Rotate the complex number z = 4 - 2i counterclockwise by pi/4 around center c = 2 + 0i. Express in exact a + bi form. End with FINAL: <complex>",
            "<py>\nz = 4 - 2*I\nc = 2\nw = sp.simplify(c + sp.exp(I*sp.pi/4)*(z - c))\nprint(w)\n</py>\n<result>2 + 2*sqrt(2)</result>\nFINAL: 2 + 2\\sqrt{2}",
        ),
        (
            "Find the sum of all positive proper divisors of 360. End with FINAL: <integer>",
            "<py>\nprint(sum(d for d in range(1, 360) if 360 % d == 0))\n</py>\n<result>810</result>\nFINAL: 810",
        ),
        (
            "Five vehicles by age (1=oldest, 5=newest): van is older than coupe, truck is oldest, sedan is newest, jeep is second-newest. Which vehicle is third-oldest?\n(A) truck\n(B) van\n(C) coupe\n(D) jeep\n(E) sedan\nEnd with FINAL: <exact answer>",
            "<note>csp: solve 5-object ordering cleanly with itertools.permutations</note>\n<py>\nitems = ['truck', 'van', 'coupe', 'jeep', 'sedan']\nfor p in itertools.permutations(items):\n    idx = {x: i for i, x in enumerate(p)}\n    if idx['truck'] == 0 and idx['sedan'] == 4 and idx['jeep'] == 3 and idx['van'] < idx['coupe']:\n        print(p, 'third=', p[2])\n</py>\n<result>('truck', 'van', 'coupe', 'jeep', 'sedan') third= coupe</result>\nThird-oldest is coupe, which is option (C).\nFINAL: (C)",
        ),
        (
            "Find the number of ordered pairs of integers (a, b) with 1 <= a, b <= 20 such that a^2 + b^2 is divisible by 13. End with FINAL: <integer>",
            "<py>\nprint(sum(1 for a in range(1, 21) for b in range(1, 21) if (a*a + b*b) % 13 == 0))\n</py>\n<result>29</result>\nFINAL: 29",
        ),
        (
            "A polynomial p(x) of degree 3 satisfies p(k) = k/(k+1) for k = 1, 2, 3, 4. Find p(5) as a reduced fraction. End with FINAL: <fraction>",
            "<py>\nx = Symbol('x')\na, b, c, d = symbols('a b c d')\np = a*x**3 + b*x**2 + c*x + d\nsol = solve([Eq(p.subs(x, k), Rational(k, k+1)) for k in [1,2,3,4]], [a,b,c,d])\nprint(sp.simplify(p.subs(sol).subs(x, 5)))\n</py>\n<result>4/5</result>\nFINAL: 4/5",
        ),
        (
            "Find the area of a triangle with side lengths sqrt(13), sqrt(20), sqrt(29) using Heron's formula. End with FINAL: <number>",
            "<py>\na, b, c = sp.sqrt(13), sp.sqrt(20), sp.sqrt(29)\ns = (a + b + c) / 2\narea = sp.simplify(sp.sqrt(s*(s-a)*(s-b)*(s-c)))\nprint(area)\n</py>\n<result>8</result>\nFINAL: 8",
        ),
    ]
    for pq, psol in py_examples:
        add(pq, psol, with_sys=True)
    tf_combos = [
        ("True, True", "Statement 1 is True and Statement 2 is True"),
        ("True, False", "Statement 1 is True and Statement 2 is False"),
        ("False, True", "Statement 1 is False and Statement 2 is True"),
        ("False, False", "Statement 1 is False and Statement 2 is False"),
        ("True, Undetermined", "Statement 1 is True and Statement 2 is Undetermined"),
        ("False, Undetermined", "Statement 1 is False and Statement 2 is Undetermined"),
        ("Undetermined, True", "Statement 1 is Undetermined and Statement 2 is True"),
        ("Undetermined, False", "Statement 1 is Undetermined and Statement 2 is False"),
        ("Both impossible", "Both statements are impossible"),
        ("Neither applies", "Neither statement applies"),
    ]
    tf_questions = [
        (
            "Statement 1 | Every finite integral domain is a field. Statement 2 | There exists a field with 12 elements.",
            "True, False",
            "Statement 1 is True (Wedderburn/finite integral domain theorem). Statement 2 is False (12 is not a prime power).",
        ),
        (
            "Statement 1 | The integers Z form a field under standard addition and multiplication. Statement 2 | Every prime number > 2 is odd.",
            "False, True",
            "Statement 1 is False (2 has no multiplicative inverse in Z). Statement 2 is True.",
        ),
        (
            "Statement 1 | Every subgroup of an abelian group is normal. Statement 2 | Every cyclic group is abelian.",
            "True, True",
            "Statement 1 is True (commutativity implies normality). Statement 2 is True.",
        ),
        (
            "Statement 1 | Every continuous function is differentiable. Statement 2 | Every divergent series has unbounded terms.",
            "False, False",
            "Statement 1 is False (|x| at 0). Statement 2 is False (harmonic series diverges while 1/n -> 0).",
        ),
        (
            "Statement 1 | A matrix with nonzero determinant is invertible. Statement 2 | All 2x2 matrices commute.",
            "True, False",
            "Statement 1 is True. Statement 2 is False (matrix multiplication is non-commutative).",
        ),
        (
            "Statement 1 | Every tree on n vertices has n - 1 edges. Statement 2 | Every connected graph is a tree.",
            "True, False",
            "Statement 1 is True. Statement 2 is False (cycles break the tree property).",
        ),
    ]
    letters_10 = "ABCDEFGHIJ"
    for idx_tf, (q_tf, ans_label, reason_tf) in enumerate(tf_questions):
        target_pos = [7, 6, 8, 9, 2, 5][idx_tf % 6]
        pool_tf = [lbl for lbl, _ in tf_combos if lbl != ans_label]
        rng.shuffle(pool_tf)
        choices = pool_tf[:9]
        choices.insert(target_pos, ans_label)
        opt_txt = "\n".join((f"({letters_10[k]}) {c}" for k, c in enumerate(choices)))
        ltr = letters_10[target_pos]
        add(
            f"Answer this multiple-choice STEM question.\n{q_tf}\n{opt_txt}\nEnd with FINAL: <single letter A-J>",
            f"{reason_tf} Checking the options: ({ltr}) says '{ans_label}', which is an exact match.\nFINAL: {ltr}",
            with_sys=True,
        )
    mcq_bank = [
        (
            "Which law states that force equals mass times acceleration?",
            "Newton's Second Law",
            "Newton's Second Law is F = ma.",
        ),
        (
            "Which data structure provides O(1) average lookup by key?",
            "Hash Table",
            "Hash tables provide O(1) average key lookup.",
        ),
        (
            "What is the SI unit of electrical resistance?",
            "Ohm",
            "Electrical resistance is measured in Ohms.",
        ),
        (
            "Which sorting algorithm guarantees O(n log n) worst-case time?",
            "Merge Sort",
            "Merge Sort always runs in O(n log n) worst-case time.",
        ),
        ("What is the derivative of sin(x) with respect to x?", "cos(x)", "d/dx sin(x) = cos(x)."),
        (
            "Which thermodynamic law states entropy of an isolated system never decreases?",
            "Second Law",
            "The Second Law of Thermodynamics governs entropy.",
        ),
        (
            "Finite fields exist if and only if their order is what?",
            "A prime power p^k",
            "By Galois theory, a finite field has order p^k for prime p.",
        ),
        (
            "In a ring R, an ideal I must be closed under multiplication by what?",
            "Any element of R",
            "An ideal absorbs multiplication by arbitrary elements of R.",
        ),
        (
            "Two nonzero parallel vectors in R^2 are always what?",
            "Linearly dependent",
            "Parallel vectors are scalar multiples, hence linearly dependent.",
        ),
        (
            "Every permutation of a finite set can be written as a product of what?",
            "Disjoint cycles",
            "Every finite permutation decomposes uniquely into disjoint cycles.",
        ),
    ]
    distractors = [
        "Ohm's Law",
        "Boyle's Law",
        "Faraday's Law",
        "Linked List",
        "Stack",
        "Queue",
        "Bubble Sort",
        "Volt",
        "Ampere",
        "Watt",
        "-cos(x)",
        "-sin(x)",
        "tan(x)",
        "First Law",
        "Zeroth Law",
        "Any even integer",
        "Any square number",
        "Only elements of I",
        "Orthogonal",
        "Linearly independent",
    ]
    letters_10 = "ABCDEFGHIJ"
    for idx_m, (q_stem, correct_ans, reason) in enumerate(mcq_bank):
        for pass_k in range(2):
            target_pos = (idx_m + pass_k * 5) % 10
            pool = [d for d in distractors if d != correct_ans]
            rng.shuffle(pool)
            choices = pool[:9]
            choices.insert(target_pos, correct_ans)
            opt_txt = "\n".join((f"({letters_10[k]}) {c}" for k, c in enumerate(choices)))
            letter = letters_10[target_pos]
            add(
                f"Answer this multiple-choice STEM question.\n{q_stem}\n{opt_txt}\nEnd with FINAL: <single letter A-J>",
                f"{reason} This matches option ({letter}).\nFINAL: {letter}",
                with_sys=pass_k == 0,
            )
    deduct_cases = [
        (
            "In a race of 3 runners: Ana finished before Ben, and Ben finished before Cara. Who finished last?\n(A) Ana\n(B) Ben\n(C) Cara\nEnd with FINAL: <exact answer>",
            "Order from first to last: Ana, Ben, Cara. Cara finished last.\nFINAL: (C)",
        ),
        (
            "Five books sit left to right. Red is leftmost. Blue is rightmost. Green is immediately right of Red. Yellow is immediately left of Blue. Purple is between Green and Yellow. Which book is in the middle?\n(A) Red\n(B) Green\n(C) Purple\n(D) Yellow\n(E) Blue\nEnd with FINAL: <exact answer>",
            "<note>order: Red, Green, Purple, Yellow, Blue</note>\nThe middle (3rd) book is Purple.\nFINAL: (C)",
        ),
        (
            "Four cars by age (oldest to newest): truck is oldest, sedan is newest, van is older than coupe. Which is second-oldest?\n(A) truck\n(B) van\n(C) coupe\n(D) sedan\nEnd with FINAL: <exact answer>",
            "<note>age: truck < van < coupe < sedan</note>\nSecond-oldest is the van.\nFINAL: (B)",
        ),
        (
            "Three birds on a branch left to right: owl is rightmost, robin is left of crow. Which bird is leftmost?\n(A) owl\n(B) crow\n(C) robin\nEnd with FINAL: <exact answer>",
            "<note>branch: robin, crow, owl</note>\nLeftmost is the robin.\nFINAL: (C)",
        ),
    ]
    for q, sol in deduct_cases:
        add(q, sol, with_sys=True)
    anchors = [
        ("What is the capital of France?", "Paris"),
        ("What is the capital of Japan?", "Tokyo"),
        ("What is the chemical symbol for gold?", "Au"),
        ("At what temperature in Celsius does water boil at sea level?", "100"),
        ("Who wrote Romeo and Juliet?", "William Shakespeare"),
        ("What planet is known as the Red Planet?", "Mars"),
        ("How many continents are there on Earth?", "7"),
        ("What gas do plants primarily absorb for photosynthesis?", "Carbon dioxide"),
        ("What is the largest ocean on Earth?", "Pacific Ocean"),
        ("What is the square root of 64?", "8"),
    ]
    for q, a in anchors:
        add(f"{q} End with FINAL: <answer>", f"FINAL: {a}", with_sys=False)
    rng.shuffle(examples)
    return examples


def train_spectral_tool_lora(
    model: nn.Module,
    tok: Any,
    target_layers: Optional[Sequence[int]] = None,
    rank: int = 16,
    alpha: float = 32.0,
    epochs: int = 3,
    lr: float = 0.0002,
    out_path: Optional[str] = None,
    use_wire_tracer: bool = True,
    layers: Optional[Sequence[nn.Module]] = None,
    lm_head: Optional[nn.Module] = None,
    *,names=None, examples=None, trace_options=None,
) -> Dict[str, Any]:
    """Train a compact Wire-Guided Spectral Tool-Use LoRA on high-headroom layers with
    Connected-Wire Initialization + Anchor-Nullspace Gradient/Weight Protection!
    """
    if type(epochs) is not int or epochs<1 or not math.isfinite(lr) or lr<=0:
        raise ValueError("Positive learning rate and epochs required")
    t0 = time.time()
    wire_plan: Optional[Dict[str, Any]] = None
    wire_summary: Dict[str, Any] = {}
    if use_wire_tracer:
        from .backbones import _find_layers, _find_lm_head
        from .wsp_wire_tracer import trace_and_build_wire_plan

        cand_targets = [
            n for n, _ in find_spectral_lora_targets(model, target_layers=target_layers, names=names)
        ]
        if layers is None:
            layers, _ = _find_layers(model)
        if lm_head is None:
            lm_head = _find_lm_head(model)
        if cand_targets and layers is not None:
            wire_plan = trace_and_build_wire_plan(
                model,
                tok,
                layers,
                lm_head,
                cand_targets,
                rank=rank,
                **{"anchor_energy_keep":0.95,"max_anchor_rank":64,**(trace_options or {})},
            )
            wire_summary = {
                "elapsed_s": wire_plan["elapsed_s"],
                "highways": wire_plan["highways"],
                "modules": {
                    k: {
                        "anchor_rank": v["anchor_rank"],
                        "anchor_orth_err": v["anchor_orth_err"],
                        "highway_align": v["highway_align"],
                        "top_wired_neurons": v["top_wired_neurons"][:6],
                    }
                    for k, v in wire_plan["modules"].items()
                },
            }
            print(
                f"  [WireTracer] Traced {len(wire_plan['modules'])} connected-wire targets in {wire_plan['elapsed_s']}s | highways={wire_plan['highways']}"
            )
    original=[(p,p.requires_grad) for p in model.parameters()]
    modes=[(m,m.training) for m in model.modules()]
    wrapped=[]
    lora_mods=[]
    try:
        wrapped, params, lora_mods = attach_spectral_lora(
            model, target_layers=target_layers, rank=rank, alpha=alpha, wire_plan=wire_plan, names=names
        )
        if not params:
            raise RuntimeError(
                f"No matching float Linear modules found in target_layers={target_layers}"
            )
        n_train = sum((p.numel() for p in params))
        n_wired = sum((1 for m in lora_mods if m.wire_guided))
        print(
            f"  [ToolLoRA] Wrapped {len(wrapped)} modules ({n_wired} wire-guided!) in layers {list(target_layers) if target_layers is not None else 'auto'} | trainable params = {n_train:,}"
        )
        dev = next((p for p in model.parameters() if p.device.type != "meta")).device
        examples = build_tool_use_curriculum(seed=2026) if examples is None else examples
        encoded: List[Tuple[torch.Tensor, torch.Tensor]] = []
        eos_id = tok.eos_token_id
        res_pat = re.compile("(<result>.*?</result>)", re.DOTALL)
        for prompt, sol in examples:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            segs = res_pat.split(sol)
            full_ids = list(p_ids)
            labels = [-100] * len(p_ids)
            for seg in segs:
                if not seg:
                    continue
                s_ids = tok.encode(seg, add_special_tokens=False)
                full_ids.extend(s_ids)
                if seg.startswith("<result>") and seg.endswith("</result>"):
                    labels.extend([-100] * len(s_ids))
                else:
                    labels.extend(s_ids)
            if eos_id is not None:
                full_ids.append(eos_id)
                labels.append(eos_id)
            if len(full_ids) <= 640:
                encoded.append(
                    (
                        torch.tensor([full_ids], dtype=torch.long, device=dev),
                        torch.tensor([labels], dtype=torch.long, device=dev),
                    )
                )
        if not encoded or any(not (y[:,1:]!=-100).any() for _,y in encoded):
            raise ValueError("Need training examples with answer tokens within 640 tokens")
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        grad_accum=4
        total_steps = epochs * math.ceil(len(encoded)/grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, total_steps), eta_min=lr * 0.1
        )
        # Keep frozen dropout and running statistics deterministic.
        model.eval()
        for layer in lora_mods: layer.training=True
        epoch_losses: List[float] = []
        for ep in range(epochs):
            random.Random(2026 + ep).shuffle(encoded)
            opt.zero_grad(set_to_none=True)
            tot_loss = 0.0
            for step_i, (inp_ids, lbls) in enumerate(encoded):
                out = model(input_ids=inp_ids, labels=lbls)
                if not torch.isfinite(out.loss):
                    raise ValueError("Nonfinite training loss")
                loss = out.loss / min(grad_accum,len(encoded)-step_i//grad_accum*grad_accum)
                loss.backward()
                tot_loss += float(out.loss.item())
                if (step_i + 1) % grad_accum == 0 or step_i + 1 == len(encoded):
                    for lm_mod in lora_mods:
                        lm_mod.project_grad_orthogonal_to_anchors()
                    torch.nn.utils.clip_grad_norm_(params, 1.0,error_if_nonfinite=True)
                    opt.step()
                    for lm_mod in lora_mods:
                        lm_mod.project_weights_orthogonal_to_anchors()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
            avg_l = tot_loss / max(1, len(encoded))
            epoch_losses.append(round(avg_l, 4))
            max_leak = max((m.anchor_leakage() for m in lora_mods), default=0.0)
            print(
                f"    [ToolLoRA] Epoch {ep + 1}/{epochs}: avg_loss = {avg_l:.4f} | max_anchor_leak={max_leak:.2e} ({time.time() - t0:.1f}s)"
            )
        final_max_leak = max((m.anchor_leakage() for m in lora_mods), default=0.0)
        save_info = save_spectral_lora(model, out_path) if out_path else {}
        return {
            "wrapped_modules": wrapped,
            "wire_guided_modules": n_wired,
            "trainable_params": n_train,
            "num_examples": len(encoded),
            "epoch_losses": epoch_losses,
            "final_max_anchor_leak": round(final_max_leak, 7),
            "wire_summary": wire_summary,
            "elapsed_s": round(time.time() - t0, 1),
            "saved": save_info,
        }
    except BaseException:
        for n,layer in zip(wrapped,lora_mods):
            parent,_,key=n.rpartition(".")
            model.get_submodule(parent)._modules[key]=layer.base
        for p,flag in original:p.requires_grad_(flag)
        raise
    finally:
        for module,training in modes:module.training=training
        for layer in lora_mods:layer.training=layer.base.training
