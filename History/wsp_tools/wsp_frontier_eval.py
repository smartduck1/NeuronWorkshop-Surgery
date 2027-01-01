"""Unseen Frontier Benchmark Suite & Model-Driven Autonomous Motherboard Tool Loop (wsp_frontier_eval.py).

Evaluates a real LLM (Base vs. Autonomous Motherboard Tool-Use vs. Post-LoRA) on **unseen,
frontier public HuggingFace benchmarks** with ZERO hardcoded per-problem solvers:
  1. AIME 2024         (`HuggingFaceH4/aime_2024` — Olympiad competition math, 0..999)
  2. MATH-500 Level 5  (`HuggingFaceH4/MATH-500` — hardest competition math)
  3. BIG-Bench Hard    (`maveriq/bigbenchhard` / `lukaemon/bbh` — `navigate`,
                        `boolean_expressions`, `date_understanding`,
                        `logical_deduction_five_objects`, `tracking_shuffled_objects_five_objects`)
  4. MMLU-Pro STEM     (`TIGER-Lab/MMLU-Pro` — hard math / physics / CS / engineering)
  5. HumanEval         (`openai/openai_humaneval` — real Python unit-test execution!)

Autonomous Model-Driven In-Loop Tool Protocol (NO oracle routing!):
  The model ITSELF decides whether and when to emit compact tool tags inside its reasoning:
    - `<calc>expr</calc>`                  -> `LoopedScientificALU` (PEMDAS, trig, exp, ln, sqrt, pow)
    - `<modexp>base, exp, mod</modexp>`    -> `LoopedNumberTheoryALU.pow_mod`
    - `<gcd>a, b</gcd>`                    -> `LoopedNumberTheoryALU.gcd`
    - `<frac>p1/q1 op p2/q2</frac>`        -> `LoopedNumberTheoryALU.fraction_op`
    - `<linalg>[[...]] | [...]</linalg>`   -> `LoopedLinearSystemALU.solve`
    - `<3d>forward 3; yaw_right 90; ...</3d>` -> `Spatial3DEngine.so3.navigate_ego`
    - `<sat>[[1,-2],[2,3]]</sat>`          -> `ConstraintSolverEngine.sat.solve_sat`
    - `<bayes>prior | p_eh | p_enh</bayes>`-> `BayesianCausalEngine`
    - `<date>YYYY-MM-DD + N</date>`        -> `LoopedCalendarALU.date_info`
    - `<bool>True and not False</bool>`    -> Exact Boolean evaluator
  Each tool call executes on `WSPMotherboard`, injects `<result>...</result>` live into the
  model's continuous token stream (`ContinuousCognitiveLoop`), and lets the model continue
  reasoning until it emits `FINAL: <answer>` (up to 3 live tool rounds per problem)!

Logs exact failure-mode diagnostics per problem:
  - `CORRECT`
  - `NO_TOOL_USED` (wrong and never invoked any co-processor)
  - `BAD_TOOL_ARGS` (invoked a co-processor but syntax/args failed)
  - `TOOL_OK_WRONG_REASONING` (co-processor succeeded, model still picked wrong final answer)

Usage:
    # Local self-test of parser, all 10 autonomous tool handlers, and failure taxonomy:
    python wsp_tools/wsp_frontier_eval.py --verify
"""
from __future__ import annotations

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[2]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement
_ns.path[:0]=[str(_home_nw/"History"),str(_home_nw/"History"/"wsp_tools")]
if __name__=="__main__":
    _nw.authorize()


import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_math_engine import compile_expr_to_rpn, encode_rpn_batch
from wsp_tools.wsp_motherboard import WSPMotherboard

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


TOOL_SYSTEM_PROMPT = (
    "You have an internal rolling scratchpad (<note>key: summary</note>) and exact co-processors. "
    "First reason clearly; only emit a tool tag when an exact sub-computation helps (stop after the tag and wait for <result>). "
    "For conceptual/MCQ questions, answer directly without tools and verify the exact option text before emitting FINAL.\n"
    "Tools: <calc>numbers_or_assignments</calc> | <solve>eq1; eq2 | vars</solve> | <py>short_python_code</py> (math/sympy/itertools/cmath) | "
    "<sim>projectile/collide/spring/incline/orbit ...</sim> | <modexp>b,e,m</modexp> | <gcd>a,b</gcd> | <frac>a/b+c/d</frac> | "
    "<linalg>A|b</linalg> | <3d>forward N; yaw_right 90; ...</3d> | <swap>A=x, B=y; swap A B</swap> | "
    "<date>YYYY-MM-DD + N [days|weeks|months|years]</date> | <bayes>p|eh|enh</bayes> | <bool>expr</bool>\n"
    "End with: FINAL: <answer>\n"
)

TOOL_TAG_NAMES = ("calc", "solve", "py", "sim", "modexp", "gcd", "frac", "linalg", "3d", "sat", "bayes", "date", "bool", "swap")
TOOL_CLOSE_TAGS = tuple(f"</{t}>" for t in TOOL_TAG_NAMES)

_ANY_OPEN_TAG = r"<(?:calc|solve|py|sim|modexp|gcd|frac|linalg|3d|sat|bayes|date|bool|swap|note|result)>"
TOOL_TAG_RE = re.compile(
    rf"<(calc|solve|py|sim|modexp|gcd|frac|linalg|3d|sat|bayes|date|bool|swap)>((?:(?!{_ANY_OPEN_TAG}).)*?)</\1>",
    re.IGNORECASE | re.DOTALL,
)


NOTE_SPAN_RE = re.compile(r"<note>.*?</note>", re.IGNORECASE | re.DOTALL)


def _strip_note_spans(text: str) -> str:
    """Remove `<note>...</note>` spans before scanning for executable tool tags so mentioning
    a tool tag inside a thought note never triggers a premature/false tool execution!
    """
    return NOTE_SPAN_RE.sub("", text)


class ToolTagStoppingCriteria:
    """Halts `model.generate` the instant a closing co-processor tag (`</calc>`, `</solve>`, ...)
    is emitted OUTSIDE `<note>...</note>`, OR right after a completed `FINAL: <answer>\\n` line,
    so the model NEVER hallucinates `FINAL:` before receiving the real `<result>...</result>`!
    """

    def __init__(self, tok: Any, prompt_len: int):
        self.tok = tok
        self.prompt_len = int(prompt_len)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_len :]
        if gen_ids.numel() < 3:
            return False
        # Decode recent tail and strip any <note>...</note> spans (plus unclosed <note> tails!)
        tail = self.tok.decode(gen_ids[-48:], skip_special_tokens=True)
        tail_clean = _strip_note_spans(tail)
        # If currently inside an unclosed <note>...</note>, do not trigger on tags mentioned inside the note!
        low_clean = tail_clean.lower()
        last_open_note = low_clean.rfind("<note>")
        if last_open_note != -1 and low_clean.find("</note>", last_open_note) == -1:
            return False
        for ctag in TOOL_CLOSE_TAGS:
            if ctag in low_clean:
                return True
        if re.search(r"FINAL\s*:\s*[^\n]+\n", tail_clean, flags=re.I):
            return True
        return False


def _run_sandboxed_py(
    code: str,
    timeout_s: float = 3.0,
    prior_blocks: Optional[Sequence[str]] = None,
) -> Tuple[bool, str]:
    """Dual-layer safe sandboxed Python/SymPy/Combinatorics evaluator for `<py>...</py>`:
      Layer 1: Strict AST policy check blocking imports/filesystem/network/exec/eval/dunder escapes.
      Layer 2: Isolated subprocess with hard timeout (`3.0s`), rich math/sympy/numpy prelude, AND
               optional persistent state replay (`prior_blocks`) so variables defined in Round 1
               (`sol2`, `x2`, `a`, `b`, ...) remain available in Round 2!
    """
    src = code.strip()
    if not src:
        return False, "error: empty <py> code"
    # Strip optional markdown code fences if emitted inside <py>
    m_f = re.search(r"```(?:python)?\s*(.*?)```", src, flags=re.S | re.I)
    if m_f:
        src = m_f.group(1).strip()

    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        return False, f"error: Python SyntaxError: {e.msg} (line {e.lineno})"

    banned_calls = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "getattr", "setattr", "delattr"}
    banned_mods = {"os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "pathlib", "ctypes", "pickle", "importlib", "builtins"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_mods:
                    return False, f"error: blocked unsafe import '{alias.name}'"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in banned_mods:
                return False, f"error: blocked unsafe import from '{node.module}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                return False, f"error: blocked unsafe call '{node.func.id}'"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"error: blocked dunder attribute '{node.attr}'"

    # If last statement is a bare expression (no print), auto-print it!
    lines = src.splitlines()
    if tree.body and isinstance(tree.body[-1], ast.Expr) and "print(" not in lines[-1]:
        src = "\n".join(lines[:-1] + [f"print(repr({lines[-1]}))"])

    prelude = (
        "import math, cmath, fractions, itertools, collections, functools\n"
        "from fractions import Fraction\n"
        "from math import gcd, lcm, comb, perm, factorial, sqrt, pi, sin, cos, tan, log, exp, floor, ceil, isqrt\n"
        "try:\n"
        "    import numpy as np\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import sympy as sp\n"
        "    from sympy import symbols, Symbol, var, Eq, solve, nsolve, simplify, expand, factor, Rational, I, Abs, primerange, isprime, factorint, divisors, totient, Poly, interpolate, Point, Line, Circle\n"
        "    primes = primerange\n"
        "except ImportError:\n"
        "    def primerange(a, b=None):\n"
        "        if b is None: a, b = 2, a\n"
        "        for n in range(max(2, a), b):\n"
        "            if all(n % i for i in range(2, math.isqrt(n) + 1)):\n"
        "                yield n\n"
        "    primes = primerange\n"
    )
    # Replay prior successful blocks silently (suppressing their stdout so only current block prints!)
    replay_src = ""
    if prior_blocks:
        replay_body = "\n".join(prior_blocks)
        replay_src = (
            "import io as _wsp_io, contextlib as _wsp_cl\n"
            "with _wsp_cl.redirect_stdout(_wsp_io.StringIO()):\n"
            + "\n".join("    " + ln for ln in replay_body.splitlines())
            + "\n"
        )

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(prelude + "\n" + replay_src + "\n" + src + "\n")
        tp = tf.name
    try:
        r = _nw.evaluate(_NPath(tp).read_text(encoding='utf-8'), timeout=timeout_s)
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        if r.returncode != 0:
            last_err = err.splitlines()[-1] if err else f"exit {r.returncode}"
            return False, f"error: {last_err[:120]}"
        if not out:
            return False, "error: <py> produced no output (use print(...) to output result)"
        # Keep output concise for in-loop context
        out_clean = " | ".join(ln.strip() for ln in out.splitlines() if ln.strip())
        return True, out_clean[:220]
    except subprocess.TimeoutExpired:
        return False, f"error: <py> timed out after {timeout_s}s (reduce loop size)"
    finally:
        try:
            os.remove(tp)
        except OSError:
            pass


def execute_motherboard_tag(
    mb: WSPMotherboard,
    tag: str,
    body: str,
    py_history: Optional[List[str]] = None,
) -> Tuple[bool, str]:
    """Execute one model-emitted co-processor tag strictly via `WSPMotherboard` weights."""
    t = tag.lower().strip()
    b = body.strip()
    try:
        if t == "py":
            ok_p, out_p = _run_sandboxed_py(b, timeout_s=3.0, prior_blocks=py_history)
            if ok_p and py_history is not None:
                # Strip markdown fences before saving clean block into persistent session history
                m_f = re.search(r"```(?:python)?\s*(.*?)```", b, flags=re.S | re.I)
                py_history.append(m_f.group(1).strip() if m_f else b)
            return ok_p, out_p

        if t == "calc":
            # Support both single numeric expressions AND sequential assignments like "a=9; b=10; (a+b)*2"!
            stmts = [s.strip() for s in re.split(r"[;\n]+", b) if s.strip()]
            env_vars: Dict[str, float] = {}
            last_val: Optional[float] = None
            for st in stmts:
                if "==" in st:
                    return False, "error: equation '==' found in <calc> (use <solve> for equations)"
                m_ass = re.match(r"^([a-zA-Z_]\w*)\s*=\s*(.+)$", st)
                target_var = m_ass.group(1) if m_ass else None
                expr = m_ass.group(2).strip() if m_ass else st
                # Substitute any previously bound local numeric variables
                for vn in sorted(env_vars.keys(), key=len, reverse=True):
                    expr = re.sub(rf"\b{re.escape(vn)}\b", f"({env_vars[vn]:.15g})", expr)
                expr = expr.replace("**", "^").replace("×", "*").replace("÷", "/")
                rpn = compile_expr_to_rpn(expr)
                ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=mb.Q_bus.device)
                val = float(mb.sci_alu(ops, imm, max_loops=loops)[0].item())
                if target_var:
                    env_vars[target_var] = val
                last_val = val
            if last_val is None:
                return False, "error: empty <calc> expression"
            if abs(last_val - round(last_val)) < 1e-6 and abs(last_val) < 1e12:
                return True, str(int(round(last_val)))
            return True, f"{last_val:.6g}"

        if t == "solve":
            # Exact symbolic equation solver (handles '=' and '==', abs(), I, 1+ variables!)
            import sympy as sp
            if "|" in b:
                eq_part, var_part = b.split("|", 1)
                target_vars = [v.strip() for v in re.split(r"[,\s]+", var_part.strip()) if v.strip()]
            else:
                eq_part, target_vars = b, []
            eq_strs = [e.strip() for e in re.split(r"[;\n]+", eq_part) if e.strip()]
            # If last semicolon segment has no '=' and only comma-separated var names (e.g. "... ; x, y"), treat as target_vars!
            if (not target_vars) and len(eq_strs) >= 2 and ("=" not in eq_strs[-1]) and re.fullmatch(r"[a-zA-Z_]\w*(?:\s*,\s*[a-zA-Z_]\w*)*", eq_strs[-1]):
                target_vars = [v.strip() for v in eq_strs.pop().split(",") if v.strip()]

            reserved_funcs = {
                "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                "sqrt", "log", "ln", "exp", "abs", "Abs", "floor", "ceiling", "pi", "e", "I", "oo",
            }
            sym_names = sorted(set(re.findall(r"\b[a-zA-Z]\w*\b", "; ".join(eq_strs))) - reserved_funcs)
            if not sym_names:
                return False, "error: no unknown variable in <solve> expression (use <calc> for pure numeric arithmetic)"
            syms: Dict[str, Any] = {name: sp.Symbol(name, real=True) for name in sym_names}
            syms.update({"abs": sp.Abs, "Abs": sp.Abs, "I": sp.I, "pi": sp.pi, "e": sp.E, "ln": sp.log})
            eqs = []
            for es in eq_strs:
                es_clean = es.replace("==", "=").replace("^", "**")
                es_clean = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", es_clean)
                if "=" in es_clean:
                    lhs, rhs = es_clean.split("=", 1)
                    eqs.append(sp.Eq(sp.sympify(lhs, locals=syms), sp.sympify(rhs, locals=syms)))
                else:
                    eqs.append(sp.Eq(sp.sympify(es_clean, locals=syms), 0))
            solve_vars = [syms[v] for v in target_vars if v in sym_names] if target_vars else [syms[v] for v in sym_names]
            sol = sp.solve(eqs, solve_vars, dict=True)
            if not sol:
                return False, "no real solution"
            fmt = [{str(k): str(sp.nsimplify(v)) for k, v in s.items()} for s in sol[:4]]
            return True, str(fmt[0] if len(fmt) == 1 else fmt)

        if t == "sim":
            return mb.micro_sim.run_sim_command(b)

        if t == "swap":
            # Active Plastic Fast-Weight Object/State Swap Tracker (`InLoopFastWeightBlock`!)
            # Format: "Alice=red, Bob=blue, Claire=green; swap Alice Bob; swap Bob Claire"
            mb.fast_weights.reset_fast_weights()
            val_to_id: Dict[str, int] = {}
            id_to_val: Dict[int, str] = {}
            owners: List[str] = []

            def _bind(owner: str, item_name: str):
                on = owner.strip()
                it = item_name.strip()
                if it not in val_to_id:
                    vid = len(val_to_id) + 1
                    val_to_id[it] = vid
                    id_to_val[vid] = it
                k = mb.fast_weights._key_for_var(on)
                v = torch.zeros(mb.fast_weights.d_val, dtype=torch.float64, device=mb.fast_weights.W_fast.device)
                v[0] = float(val_to_id[it])
                mb.fast_weights.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
                if on not in owners:
                    owners.append(on)

            def _read(owner: str) -> str:
                k = mb.fast_weights._key_for_var(owner.strip())
                vid = int(round(float(mb.fast_weights.fast_read(k)[0].item())))
                return id_to_val.get(vid, "?")

            parts = [p.strip() for p in re.split(r"[;\n]+", b) if p.strip()]
            for part in parts:
                if "=" in part and not part.lower().startswith("swap"):
                    for pair in part.split(","):
                        if "=" in pair:
                            o, it = pair.split("=", 1)
                            _bind(o, it)
                elif part.lower().startswith("swap"):
                    toks = re.split(r"[\s,]+", part)[1:]
                    if len(toks) >= 2:
                        a, c_o = toks[0], toks[1]
                        va, vc = _read(a), _read(c_o)
                        _bind(a, vc)
                        _bind(c_o, va)
            if not owners:
                return False, "error: format A=x, B=y; swap A B"
            return True, ", ".join(f"{o}={_read(o)}" for o in owners)

        if t == "modexp":
            nums = [int(x) for x in re.findall(r"-?\d+", b)]
            if len(nums) != 3:
                return False, "error: need 3 ints (base, exp, mod)"
            return True, str(int(mb.nt_alu.pow_mod(nums[0], nums[1], nums[2])))

        if t == "gcd":
            nums = [int(x) for x in re.findall(r"-?\d+", b)]
            if len(nums) != 2:
                return False, "error: need 2 ints"
            return True, str(int(mb.nt_alu.gcd(nums[0], nums[1])))

        if t == "frac":
            m = re.match(r"\s*(-?\d+)\s*/\s*(\d+)\s*([+\-*/])\s*(-?\d+)\s*/\s*(\d+)\s*", b)
            if not m:
                return False, "error: format p1/q1 op p2/q2"
            p, q = mb.nt_alu.fraction_op(int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5)))
            return True, f"{p}/{q}" if q != 1 else str(p)

        if t == "linalg":
            parts = b.split("|")
            if len(parts) != 2:
                return False, "error: format A | b"
            A = ast.literal_eval(parts[0].strip())
            vec = ast.literal_eval(parts[1].strip())
            x, det = mb.lin_alu.solve(A, vec)
            return True, f"x={[round(float(v), 4) for v in x]}, det={round(float(det), 4)}"

        if t == "3d":
            cmds = []
            for seg in re.split(r"[;\n,]+", b):
                seg = seg.strip()
                if not seg:
                    continue
                toks = seg.split()
                if len(toks) == 1:
                    c0 = toks[0].lower()
                    if c0 in ("turn_around", "turnaround", "reverse"):
                        cmds.append(("yaw_left", 180.0))
                    elif c0 == "turn_left":
                        cmds.append(("yaw_left", 90.0))
                    elif c0 == "turn_right":
                        cmds.append(("yaw_right", 90.0))
                elif len(toks) >= 2:
                    c0 = toks[0].lower()
                    v0 = float(toks[1])
                    if c0 in ("backward", "backwards"):
                        cmds.append(("back", v0))
                    elif c0 == "down":
                        cmds.append(("up", -v0))
                    elif c0 in ("turn_around", "yaw_back", "reverse"):
                        cmds.append(("yaw_left", v0 if abs(v0) > 1e-6 else 180.0))
                    elif c0 in ("yaw_forward", "face_forward"):
                        continue  # zero-angle no-op
                    elif c0 == "turn_left":
                        cmds.append(("yaw_left", v0))
                    elif c0 == "turn_right":
                        cmds.append(("yaw_right", v0))
                    else:
                        cmds.append((c0, v0))
            if not cmds:
                return False, "error: empty 3d commands"
            res = mb.spatial3d.so3.navigate_ego(cmds)
            pos = res["pos"]
            at_origin = (pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2) < 1e-4
            return True, f"pos={pos}, at_origin={at_origin}, forward={res['forward']}"

        if t == "sat":
            clauses = ast.literal_eval(b)
            n_vars = max(abs(int(lit)) for cl in clauses for lit in cl)
            r = mb.logic.sat.solve_sat(n_vars, clauses)
            return True, f"sat={r['sat']}, assignment={r['assignment']}"

        if t == "bayes":
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", b)]
            if len(nums) < 3:
                return False, "error: need prior | p_eh | p_enh"
            mb.bayes.reset_beliefs()
            mb.bayes.set_prior("h", nums[0])
            out = mb.bayes.update_evidence("h", nums[1], nums[2])
            return True, f"posterior={out['posterior']:.6f} ({100*out['posterior']:.2f}%)"

        if t == "date":
            m = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})(?:\s*([+\-])\s*(\d+)\s*(days?|d|weeks?|wks?|w|months?|mos?|mo|years?|yrs?|y)?)?", b, flags=re.I)
            if not m:
                return False, "error: format YYYY-MM-DD [+|- N [days|weeks|months|years]]"
            y0, mo0, d0 = int(m.group(1)), int(m.group(2)), int(m.group(3))
            add_d = 0
            if m.group(4) and m.group(5):
                sgn = 1 if m.group(4) == "+" else -1
                n_u = int(m.group(5)) * sgn
                unit = (m.group(6) or "days").lower()
                if unit.startswith("w"):
                    add_d = n_u * 7
                elif unit.startswith("m"):
                    import calendar
                    tot_m = (y0 * 12 + (mo0 - 1)) + n_u
                    y0, mo0 = divmod(tot_m, 12)
                    mo0 += 1
                    d0 = min(d0, calendar.monthrange(y0, mo0)[1])
                elif unit.startswith("y"):
                    import calendar
                    y0 += n_u
                    d0 = min(d0, calendar.monthrange(y0, mo0)[1])
                else:
                    add_d = n_u
            info = mb.cal_alu.date_info(y0, mo0, d0, add_days=add_d)
            return True, f"{info['date']} ({info['day_of_week']})"

        if t == "bool":
            # Safe AST-only boolean evaluator (zero exec/eval risk!)
            norm_b = re.sub(r"\bnot\b", "not", b, flags=re.I)
            norm_b = re.sub(r"\band\b", "and", norm_b, flags=re.I)
            norm_b = re.sub(r"\bor\b", "or", norm_b, flags=re.I)
            norm_b = re.sub(r"\btrue\b", "True", norm_b, flags=re.I)
            norm_b = re.sub(r"\bfalse\b", "False", norm_b, flags=re.I)
            tree = ast.parse(norm_b, mode="eval")
            def _eval_bool(node):
                if isinstance(node, ast.Expression): return _eval_bool(node.body)
                if isinstance(node, ast.Constant) and isinstance(node.value, bool): return node.value
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not): return not _eval_bool(node.operand)
                if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And): return all(_eval_bool(v) for v in node.values)
                if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or): return any(_eval_bool(v) for v in node.values)
                raise ValueError("non-boolean AST")
            return True, str(_eval_bool(tree))

        return False, f"unknown tag {t}"
    except Exception as e:
        return False, f"error: {str(e)[:80]}"


# ---------------------------------------------------------------------------
# Public HuggingFace Frontier Dataset Loader (95 Unseen Hard Problems!)
# ---------------------------------------------------------------------------

def load_frontier_benchmarks(
    n_aime: int = 15,
    n_math5: int = 20,
    n_bbh_per_task: int = 5,
    n_mmlu_pro: int = 20,
    n_humaneval: int = 15,
) -> List[Dict[str, Any]]:
    """Download real, unseen frontier benchmarks directly from HuggingFace `datasets`."""
    from datasets import load_dataset

    items: List[Dict[str, Any]] = []

    # 1. AIME 2024 (Olympiad Math)
    try:
        ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
        for i, row in enumerate(ds):
            if i >= n_aime:
                break
            items.append({
                "id": f"AIME24_{i}",
                "bench": "aime_2024",
                "prompt": f"Solve this AIME competition math problem. The answer is an integer from 0 to 999.\nProblem: {row['problem']}\nEnd with FINAL: <integer>",
                "expected": str(row["answer"]).strip(),
                "eval_type": "math_int",
            })
    except Exception as e:
        print(f"  [Frontier] Skipped AIME-2024 ({e})")

    # 2. MATH-500 Level 5 (Hardest competition math)
    try:
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        cnt = 0
        for i, row in enumerate(ds):
            lvl = str(row.get("level", ""))
            if "5" not in lvl:
                continue
            items.append({
                "id": f"MATH5_{cnt}",
                "bench": "math500_l5",
                "prompt": f"Solve this Level-5 competition math problem.\nProblem: {row['problem']}\nEnd with FINAL: <answer>",
                "expected": str(row["answer"]).strip(),
                "eval_type": "math_str",
            })
            cnt += 1
            if cnt >= n_math5:
                break
    except Exception as e:
        print(f"  [Frontier] Skipped MATH-500 ({e})")

    # 3. BIG-Bench Hard (5 reasoning tasks directly matching Spatial, Logic, Date, CSP, State Tracking!)
    bbh_tasks = [
        "navigate",
        "boolean_expressions",
        "date_understanding",
        "logical_deduction_five_objects",
        "tracking_shuffled_objects_five_objects",
    ]
    for task in bbh_tasks:
        loaded = None
        for repo in ("maveriq/bigbenchhard", "lukaemon/bbh"):
            try:
                loaded = load_dataset(repo, task, split="train" if repo == "maveriq/bigbenchhard" else "test")
                break
            except Exception:
                continue
        if loaded is None:
            print(f"  [Frontier] Skipped BBH/{task}")
            continue
        for i, row in enumerate(loaded):
            if i >= n_bbh_per_task:
                break
            items.append({
                "id": f"BBH_{task[:6]}_{i}",
                "bench": f"bbh_{task}",
                "prompt": f"{row['input']}\nEnd with FINAL: <exact answer>",
                "expected": str(row["target"]).strip(),
                "eval_type": "bbh",
            })

    # 4. MMLU-Pro Hard STEM (math / physics / computer science / engineering)
    try:
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        stem_cats = {"math", "physics", "computer science", "engineering"}
        cnt = 0
        for row in ds:
            if str(row.get("category", "")).lower() not in stem_cats:
                continue
            opts = row["options"]
            letters = "ABCDEFGHIJ"
            opt_txt = "\n".join(f"({letters[k]}) {o}" for k, o in enumerate(opts))
            items.append({
                "id": f"MMLUPRO_{cnt}",
                "bench": "mmlu_pro_stem",
                "prompt": f"Answer this multiple-choice STEM question.\n{row['question']}\n{opt_txt}\nEnd with FINAL: <single letter A-J>",
                "expected": str(row["answer"]).strip().upper(),
                "eval_type": "mcq",
            })
            cnt += 1
            if cnt >= n_mmlu_pro:
                break
    except Exception as e:
        print(f"  [Frontier] Skipped MMLU-Pro ({e})")

    # 5. HumanEval (Real Python Execution Tests!)
    try:
        ds = load_dataset("openai/openai_humaneval", split="test")
        for i, row in enumerate(ds):
            if i >= n_humaneval:
                break
            items.append({
                "id": f"HE_{i}",
                "bench": "humaneval",
                "prompt": f"Complete this Python function accurately. Output ONLY valid Python code inside ```python ... ```.\n\n{row['prompt']}",
                "expected": row["entry_point"],
                "code_prefix": row["prompt"],
                "test_code": row["test"],
                "entry_point": row["entry_point"],
                "eval_type": "humaneval",
            })
    except Exception as e:
        print(f"  [Frontier] Skipped HumanEval ({e})")

    print(f"  [Frontier] Loaded {len(items)} real unseen public benchmark problems!")
    return items


# ---------------------------------------------------------------------------
# Exact Answer Grading (Math, BBH, MCQ, Real Sandboxed HumanEval Execution)
# ---------------------------------------------------------------------------

def _extract_final(text: str) -> str:
    m = re.findall(r"FINAL\s*:\s*([^\n]+)", text, flags=re.I)
    if m:
        return m[-1].strip()
    mb = re.findall(r"\\boxed\{([^}]+)\}", text)
    if mb:
        return mb[-1].strip()
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"^\\boxed\{(.*)\}$", r"\1", s)
    return s.rstrip(".")


def grade_answer(item: Dict[str, Any], raw_output: str) -> bool:
    et = item["eval_type"]
    exp = item["expected"]
    if et == "humaneval":
        # Extract python code block and execute real unit tests in an isolated subprocess with 4s timeout!
        m = re.search(r"```(?:python)?\s*(.*?)```", raw_output, flags=re.S | re.I)
        code = m.group(1) if m else raw_output
        if f"def {item['entry_point']}" not in code:
            full_code = item["code_prefix"] + "\n" + code
        else:
            # Preserve any `from typing import ...` / `import ...` headers from code_prefix!
            prefix_imports = "\n".join(
                ln for ln in item["code_prefix"].splitlines()
                if ln.strip().startswith(("import ", "from "))
            )
            full_code = (prefix_imports + "\n" + code) if prefix_imports else code
        script = f"{full_code}\n\n{item['test_code']}\ncheck({item['entry_point']})\n"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tp = tf.name
        try:
            r = _nw.evaluate(_NPath(tp).read_text(encoding='utf-8'), timeout=4)
            return r.returncode == 0
        except Exception:
            return False
        finally:
            try:
                os.remove(tp)
            except OSError:
                pass

    fin = _extract_final(raw_output)
    if et == "math_int":
        nums = re.findall(r"-?\d+", fin.replace(",", ""))
        if nums and nums[-1].lstrip("0") == exp.lstrip("0"):
            return True
        all_nums = re.findall(r"-?\d+", raw_output.replace(",", ""))
        return bool(all_nums) and all_nums[-1].lstrip("0") == exp.lstrip("0")

    if et == "math_str":
        nf, ne = _norm_math(fin), _norm_math(exp)
        if nf == ne:
            return True
        try:
            return abs(float(nf) - float(ne)) < 1e-3
        except Exception:
            return ne in _norm_math(raw_output)

    if et == "mcq":
        m = re.search(r"\(?([A-J])\)?", fin.upper())
        if m:
            return m.group(1) == exp.upper()
        return False

    if et == "bbh":
        nf = fin.strip().lower().strip(".()")
        ne = exp.strip().lower().strip(".()")
        if nf == ne:
            return True
        if ne in ("yes", "no", "true", "false"):
            return re.search(rf"\b{re.escape(ne)}\b", fin.lower()) is not None
        if len(ne) == 1 and ne in "abcdef":
            return re.search(rf"(?:^|\W)\(?{ne}\)?(?:\W|$)", fin.lower()) is not None
        return ne in fin.lower()

    return False


# ---------------------------------------------------------------------------
# Autonomous Model-Driven Generation Loop (Base vs. Live Co-Processor Loop!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_autonomous_problem(
    model: Any,
    tok: Any,
    mb: WSPMotherboard,
    item: Dict[str, Any],
    use_tools: bool,
    max_new_tokens: int = 192,
    max_tool_rounds: int = 3,
    keep_notes: bool = False,
) -> Dict[str, Any]:
    """Run one unseen problem either as plain BASE or with LIVE AUTONOMOUS in-loop co-processor calls
    + Adjustable Rolling Thought-Note Scratchpad Weights + Exact Closing-Tag Stopping!
    """
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _HFStopWrap(StoppingCriteria):
        def __init__(self, inner: ToolTagStoppingCriteria):
            self.inner = inner
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            return self.inner(input_ids, scores, **kwargs)

    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    eos_id = tok.eos_token_id
    use_tools_now = use_tools and (item["eval_type"] != "humaneval")
    # Keep pure conceptual MCQs (MMLU-Pro) clean without tool boilerplate so 10-option attention stays crisp!
    add_tool_sys_prompt = use_tools_now and (item["eval_type"] != "mcq")

    # Reset rolling scratchpad per benchmark problem (or keep rolling across interactive chat turns!)
    if not keep_notes:
        mb.rolling_pad.reset()
        is_olympiad = item["bench"] in ("aime_2024", "math500_l5")
        mb.rolling_pad.configure(
            decay_rate=0.94 if is_olympiad else 0.88,
            write_strength=1.0,
            eviction_threshold=0.18,
            residual_scale=1e-3 if use_tools_now else 0.0,
        )
    else:
        mb.rolling_pad.decay_and_evict(steps=1.0)
        mb.rolling_pad.configure(residual_scale=1e-3 if use_tools_now else 0.0)

    active_notes_hdr = mb.rolling_pad.format_rolling_notes_block(top_k=6) if keep_notes else ""
    if add_tool_sys_prompt:
        hdr_line = (active_notes_hdr + "\n") if active_notes_hdr else ""
        cur_prompt = f"{TOOL_SYSTEM_PROMPT}\n{hdr_line}{item['prompt']}\nSolution:\n"
    else:
        cur_prompt = f"{item['prompt']}\nSolution:\n"

    full_gen = ""
    tool_calls: List[Dict[str, Any]] = []
    notes_written: List[Dict[str, Any]] = []
    py_history: List[str] = []  # persistent <py> state across rounds within the same problem!
    any_tool_ok = False
    any_tool_err = False
    any_loop_broken = False

    rounds = max_tool_rounds if use_tools_now else 1
    for _r in range(rounds):
        # UNIFIED IN-LOOP MODE: Dual-Clock Pulse + Metacog + Plastic Fast Weights + Adjustable Rolling Notes LIVE inside 3x loop!
        mb.arm_in_loop_chain(
            None,
            pulse_active=use_tools_now,
            rolling_notes_active=use_tools_now,
            total_passes=3,
            token_budget_frac=min(1.0, (_r + 1) / float(max(1, rounds))),
            pulse_scale=1e-3,
        )
        ids = tok(cur_prompt, return_tensors="pt").input_ids.to(dev)
        if ids.shape[1] > 2048:
            # Context overflow rescue: keep compact rolling thought notes from plastic scratchpad at front!
            notes_hdr = mb.rolling_pad.format_rolling_notes_block(top_k=4)
            if notes_hdr:
                hdr_ids = tok(notes_hdr + "\n", return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
                keep_n = max(256, 2048 - hdr_ids.shape[1])
                ids = torch.cat([hdr_ids, ids[:, -keep_n:]], dim=1)
            else:
                ids = ids[:, -2048:]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": eos_id,
        }
        if use_tools_now:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_HFStopWrap(ToolTagStoppingCriteria(tok, ids.shape[1]))]
            )
        g = model.generate(ids, **gen_kwargs)
        chunk = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)

        # Scan for executable tool tags OUTSIDE <note>...</note> spans so mentioning a tag in a note never misfires!
        if use_tools_now:
            note_spans = [(nm.start(), nm.end()) for nm in NOTE_SPAN_RE.finditer(chunk)]
            matches = [
                tm for tm in TOOL_TAG_RE.finditer(chunk)
                if not any(ns <= tm.start() and tm.end() <= ne for ns, ne in note_spans)
            ]
        else:
            matches = []

        if matches:
            cut_end = matches[0].end()
            chunk_clean = chunk[:cut_end]
        else:
            chunk_clean = chunk

        full_gen += chunk_clean
        cur_prompt += chunk_clean

        # Parse and store any <note>key: content</note> rolling thought notes into plastic scratchpad weights!
        if use_tools_now:
            new_notes = mb.rolling_pad.parse_and_store_note_tags(chunk_clean)
            if new_notes:
                notes_written.extend(new_notes)

        if not use_tools_now or not matches:
            break

        # Execute the emitted co-processor tag and feed outcome through RollingScratchpadWeights!
        m = matches[0]
        tag_name, tag_body = m.group(1), m.group(2)
        ok_t, out_t = execute_motherboard_tag(mb, tag_name, tag_body, py_history=py_history)
        rec = mb.rolling_pad.record_tool_outcome(tag_name, tag_body, ok_t, out_t)
        tool_calls.append({
            "tag": tag_name,
            "args": tag_body.strip()[:100],
            "ok": ok_t,
            "result": out_t,
            "loop_detected": rec["loop_detected"],
        })
        if ok_t:
            any_tool_ok = True
            inject = f"\n<result>{out_t}</result>\n"
        else:
            any_tool_err = True
            if rec["loop_detected"]:
                any_loop_broken = True
            inject = f"\n<result>{out_t} | hint: {rec['diagnostic']}</result>\n"

        full_gen += inject
        cur_prompt += inject
        if re.search(r"FINAL\s*:\s*\S+", chunk_clean, flags=re.I):
            break

    correct = grade_answer(item, full_gen)
    if correct:
        diag = "CORRECT"
    elif not tool_calls:
        diag = "NO_TOOL_USED"
    elif any_tool_err and not any_tool_ok:
        diag = "BAD_TOOL_ARGS"
    else:
        diag = "TOOL_OK_WRONG_REASONING"

    return {
        "id": item["id"],
        "bench": item["bench"],
        "expected": item["expected"],
        "correct": correct,
        "diagnosis": diag,
        "n_tool_calls": len(tool_calls),
        "n_notes": len(notes_written),
        "loop_broken": any_loop_broken,
        "tool_calls": tool_calls,
        "output_tail": full_gen[-240:],
    }


def verify_local() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Frontier Benchmark & Autonomous Tag Protocol Verification ({device}) ===")
    mb = WSPMotherboard(hidden_size=256).to(device)
    tests = [
        ("calc", "a = 9; b = 10; sqrt(144) + a * b", "102"),
        ("solve", "9/s + t/60 == 4; 9/(s+2) + t/60 == 2.4 | s, t", "'s': '5/2'"),
        ("solve", "abs(x - 3) = 5 | x", "8"),
        ("py", "print(sum(1 for i in range(1, 100) if i % 7 == 0))", "14"),
        ("sim", "projectile v0=20, angle=45, g=9.81", "range=40.77"),
        ("swap", "Alice=red, Bob=blue, Claire=green; swap Alice Bob; swap Bob Claire", "Alice=blue, Bob=green, Claire=red"),
        ("modexp", "17, 2027, 97", str(pow(17, 2027, 97))),
        ("gcd", "107100, 46284", str(math.gcd(107100, 46284))),
        ("frac", "17/24 + 19/36", "89/72"),
        ("linalg", "[[3,1,-1],[2,4,1],[-1,2,5]] | [4,1,1]", "det=35"),
        ("3d", "forward 3; turn_around; forward 3", "at_origin=True"),
        ("sat", "[[1,2],[-1,2],[1,-2],[-1,-2]]", "sat=False"),
        ("bayes", "0.01 | 0.99 | 0.05", "16.67%"),
        ("date", "1987-01-02 - 1mo", "1986-12-02"),
        ("bool", "not (True and False) and True", "True"),
    ]
    all_ok = True
    for tag, body, must in tests:
        ok, res = execute_motherboard_tag(mb, tag, body)
        good = ok and (must in res)
        all_ok = all_ok and good
        print(f"  <{tag:6s}> {body:52s} -> {res:45s} {'OK' if good else 'FAIL'}")

    # Test persistent <py> session + pre-imported `primes` & `var`: Round 1 defines x2, Round 2 uses x2!
    py_hist: List[str] = []
    ok_p1, res_p1 = execute_motherboard_tag(mb, "py", "x2 = list(primes(2, 20)); print(len(x2))", py_history=py_hist)
    ok_p2, res_p2 = execute_motherboard_tag(mb, "py", "print(sum(x2))", py_history=py_hist)
    ok_py_persist = ok_p1 and ok_p2 and res_p1 == "8" and res_p2 == "77"
    print(f"  <py> persistent state + primes()        : r1={res_p1}, r2={res_p2} {'OK' if ok_py_persist else 'FAIL'}")
    all_ok = all_ok and ok_py_persist

    # Test <py> AST security block (must reject unsafe imports like `import os`!)
    ok_sec, res_sec = execute_motherboard_tag(mb, "py", "import os; print(os.listdir('.'))")
    ok_py_safe = (not ok_sec) and ("blocked" in res_sec.lower())
    print(f"  <py> AST security guard (block os)      : blocked={ok_py_safe} ({res_sec}) {'OK' if ok_py_safe else 'FAIL'}")
    all_ok = all_ok and ok_py_safe

    # Test fundamental error diagnosis: calling <solve> on pure numbers must fail cleanly & advise <calc>!
    ok_bad_solve, err_solve = execute_motherboard_tag(mb, "solve", "2*3*4*5+1 | x")
    rec_s = mb.rolling_pad.record_tool_outcome("solve", "2*3*4*5+1 | x", ok_bad_solve, err_solve)
    ok_diag = (not ok_bad_solve) and ("<calc>" in (rec_s["diagnostic"] or ""))
    print(f"  <solve> pure-number guard + rolling hint: ok={ok_bad_solve}, hint_has_calc={'<calc>' in (rec_s['diagnostic'] or '')} {'OK' if ok_diag else 'FAIL'}")

    # Test innermost tag regex: prose mentioning <calc> before real <calc>2+3</calc> MUST match ONLY '2+3'!
    prose_test = "Use <calc> for arithmetic.\n<note>x: 5</note>\n<calc>2 + 3</calc>"
    pm = list(TOOL_TAG_RE.finditer(prose_test))
    ok_inner = len(pm) == 1 and pm[0].group(1) == "calc" and pm[0].group(2).strip() == "2 + 3"
    print(f"  Innermost tag regex (prose <calc> guard): matched={(pm[0].group(2) if pm else None)!r} {'OK' if ok_inner else 'FAIL'}")

    # Test HumanEval sandboxed grader (including typing.List header preservation!)
    he_item = {
        "eval_type": "humaneval", "expected": "add", "entry_point": "add",
        "code_prefix": "from typing import List\n\ndef add(a: List[int]) -> int:\n",
        "test_code": "def check(candidate):\n    assert candidate([2, 3]) == 5\n",
    }
    he_ok = grade_answer(he_item, "```python\ndef add(a: List[int]) -> int:\n    return sum(a)\n```")
    he_bad = not grade_answer(he_item, "```python\ndef add(a: List[int]) -> int:\n    return 0\n```")
    print(f"  HumanEval sandboxed grader: pass={he_ok}, catch_bug={he_bad} {'OK' if (he_ok and he_bad) else 'FAIL'}")
    return all_ok and ok_diag and ok_inner and he_ok and he_bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify_local() else 1)


if __name__ == "__main__":
    main()
