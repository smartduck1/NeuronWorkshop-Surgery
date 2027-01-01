"""Autonomous Neural Motherboard Router & Zero-Activation LLM Bridge (wsp_router.py).

Watches ANY live HuggingFace LLM (or Inkling 2) token stream with ZERO manual wiring,
automatically detects triggers across ALL 8 compiled Weight-Space Co-Processors, runs
the exact compiled neural weights, and injects crisp deterministic answer tokens while
remaining **BIT-FOR-BIT `0.0e+00` DORMANT** on all normal non-tool text!

Automatically handled domains (all backed by our compiled looped neural weights!):
  1. Exact 6-digit integer arithmetic (`4827 * 9134 =`, `987654 / 321 =`, `1000 - 9999 =`)
  2. Multi-step scientific PEMDAS + higher math (`(48+37)*(100-25)/5 =`, `sqrt(123456) =`, `sin(pi/4)^2 + cos(pi/4)^2 =`, `exp(1)*10 =`, `ln(1000) =`)
  3. Exact reduced fractions (`3/7 + 5/14 =`, `7/8 - 2/3 =`, `5/6 * 9/10 =`, `(4/9) / (2/3) =`)
  4. Number theory & combinatorics (`gcd(48, 180) =`, `lcm(36, 48) =`, `2^100 mod 17 =`, `20 choose 7 =`, `12! =`)
  5. Symbolic polynomial calculus (`d/dx(3x^3 - 2x^2 + 5x - 7) =`, `integrate(3x^2 - 2x + 5) =`)
  6. Linear systems & quadratic equations (`solve 2x^2 - 7x + 3 = 0`, `solve 3x + y = 7, 2x - y = 3`)
  7. Character/word counting & JSON/bracket balance (`how many 'r' in strawberry?`, `balanced brackets: {[()]}?`)
  8. Bitwise / Hex / IPv4 CIDR (`0xDEAD xor 0xBEEF =`, `cidr 192.168.1.45/26 =`),
     Graph shortest paths (`shortest path 0->5: ...`), Calendar dates (`day of week 2026-09-17`, `2026-03-14 + 187 days`),
     Physics constants & SI/Imperial unit conversions (`100 C to F =`, `11186 m/s to km/h =`, `escape velocity of earth in km/h`).

Usage:
    python wsp_tools/wsp_router.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_coding import (
    VM_ADD,
    VM_ADDI,
    VM_HALT,
    VM_JEQ,
    VM_JLT,
    VM_JMP,
    VM_JNE,
    VM_MOD,
    VM_MOVI,
    VM_MOVR,
    VM_MUL,
)
from wsp_tools.wsp_math_engine import compile_expr_to_rpn, encode_rpn_batch
from wsp_tools.wsp_motherboard import BusOp, WSPMotherboard

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 1e-4 and abs(val) < 1e12:
        return str(int(round(val)))
    return f"{val:.6g}"


class WSPBusRouter(nn.Module):
    """Autonomous prompt/token-stream router connecting any LLM or Inkling 2 to `WSPMotherboard`."""

    # Ordered high-precision pattern matchers (specific -> general)
    RE_FRAC = re.compile(
        r"(?:^|[\s:])\(?(-?\d+)\s*/\s*(\d+)\)?\s*([+\-*/])\s*\(?(-?\d+)\s*/\s*(\d+)\)?\s*=$"
    )
    RE_POWMOD = re.compile(r"(?:^|[\s:])(-?\d+)\s*(?:\^|\*\*)\s*(\d+)\s*(?:mod|%)\s*(\d+)\s*=$", re.I)
    RE_GCD = re.compile(r"(?:^|[\s:])(gcd|lcm)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=$", re.I)
    RE_COMB = re.compile(r"(?:^|[\s:])(\d+)\s*(?:choose|C|nCr)\s*(\d+)\s*=$", re.I)
    RE_FACT = re.compile(r"(?:^|[\s:])(\d{1,2})\s*!\s*=$")
    RE_DIFF = re.compile(r"d/dx\s*\(\s*([^)]+)\s*\)\s*=$", re.I)
    RE_INT = re.compile(r"(?:integrate|antiderivative)\s*\(\s*([^)]+)\s*\)\s*=$", re.I)
    RE_QUAD = re.compile(
        r"solve\s+([+\-]?\d*\.?\d*)\s*x\^2\s*([+\-]\s*\d*\.?\d*)\s*x\s*([+\-]\s*\d+\.?\d*)\s*=\s*0\s*(?:->|:|answer:)?\s*$",
        re.I,
    )
    RE_SYS2 = re.compile(
        r"solve\s+([+\-]?\d*\.?\d*)x\s*([+\-]\s*\d*\.?\d*)y\s*=\s*([+\-]?\d+\.?\d*)\s*[,;]\s*"
        r"([+\-]?\d*\.?\d*)x\s*([+\-]\s*\d*\.?\d*)y\s*=\s*([+\-]?\d+\.?\d*)\s*(?:->|:|answer:)?\s*$",
        re.I,
    )
    RE_COUNT_CHAR = re.compile(
        r"how many\s+['\"]?([a-zA-Z])['\"]?(?:'?s)?\s+(?:are\s+)?in\s+['\"]?([a-zA-Z]+)['\"]?\s*\??\s*(?:answer:|->|=)?\s*$",
        re.I,
    )
    RE_BRACKETS = re.compile(r"balanced\s+(?:brackets|json)\s*:\s*(.+?)\s*(?:->|=|\?)\s*$", re.I)
    RE_BITWISE = re.compile(
        r"(?:^|[\s:])(0x[0-9a-fA-F]+|\d+)\s+(and|or|xor)\s+(0x[0-9a-fA-F]+|\d+)\s*=$", re.I
    )
    RE_CIDR = re.compile(
        r"(?:cidr|subnet|hosts\s+in|network\s+of)\s+(\d+\.\d+\.\d+\.\d+/\d+)\s*(?:->|=|\?|answer:)?\s*$", re.I
    )
    RE_DATE_ADD = re.compile(
        r"(\d{4})-(\d{2})-(\d{2})\s*\+\s*(\d+)\s*days?\s*(?:->|=|\?|answer:)?\s*$", re.I
    )
    RE_DOW = re.compile(
        r"day of (?:the )?week\s+(?:for\s+|is\s+)?(\d{4})-(\d{2})-(\d{2})\s*(?:->|=|\?|answer:)?\s*$", re.I
    )
    RE_UNIT = re.compile(
        r"(?:convert\s+)?(-?\d+(?:\.\d+)?)\s*(m/s|km/h|mph|km|mi|kg|lb|C|F|K|GB|MiB|GiB|MB|eV|J)\s+(?:to|in)\s+(m/s|km/h|mph|km|mi|kg|lb|C|F|K|GB|MiB|GiB|MB|eV|J)\s*(?:->|=|\?)?\s*$"
    )
    RE_ESC_VEL = re.compile(
        r"escape velocity of earth(?:\s+in\s+(km/h|m/s))?\s*(?:->|=|\?|answer:)?\s*$", re.I
    )
    # --- Coding Co-Processor & Active Fast-Weight Triggers ---
    RE_FAST_LET = re.compile(
        r"((?:(?:let\s+)?[a-zA-Z_]\w*\s*=\s*-?\d+(?:\.\d+)?\s*[;,]\s*)+)(?:eval|compute|what is)\s+(.+?)\s*(?:=|\?)\s*$",
        re.I,
    )
    RE_VM_SUMSQ = re.compile(r"trace\s+sum_sq\s*\(\s*(\d+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_VM_FIB = re.compile(r"trace\s+fib\s*\(\s*(\d+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_VM_DIVCNT = re.compile(r"trace\s+count_div\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_CODE_SYN = re.compile(r"code\s+syntax\s+valid\s*:\s*(.+?)\s*(?:->|\?)\s*$", re.I | re.S)
    RE_CODE_CLOSER = re.compile(r"next\s+closer\s*:\s*(.+?)\s*(?:->|\?)\s*$", re.I | re.S)
    RE_REGEX = re.compile(r"regex\s+/([^/]+)/\s+matches\s+['\"]([^'\"]*)['\"]\s*\??\s*$", re.I)
    RE_SLICE = re.compile(r"slice\s+['\"]([^'\"]+)['\"]\s*\[\s*(-?\d*)\s*:\s*(-?\d*)\s*(?::\s*(-?\d*))?\s*\]\s*(?:=|\?)?\s*$", re.I)
    RE_UTF8 = re.compile(r"utf8\s+bytes\s+of\s+['\"]([^'\"]+)['\"]\s*\??\s*$", re.I)
    RE_BSWAP = re.compile(r"bswap32\s*\(\s*(0x[0-9a-fA-F]+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_TWOS = re.compile(r"int(8|16|32)\s*\(\s*(\d+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_ALIGN = re.compile(r"align_up\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*(?:=|\?)?\s*$", re.I)
    RE_EXACT_INT = re.compile(r"(?:^|[\s:])(\d{1,6})\s*([+\-*/])\s*(\d{1,6})\s*=$")
    RE_SCI_EXPR = re.compile(
        r"((?:(?:\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?|pi|e|sqrt|sin|cos|tan|exp|ln|log|abs|[+\-*/^()\s])){3,})\s*=$",
        re.I,
    )

    def __init__(self, motherboard: WSPMotherboard):
        super().__init__()
        self.mb = motherboard

    @staticmethod
    def _parse_coeff(s: str) -> float:
        s = s.replace(" ", "")
        if s in ("", "+"):
            return 1.0
        if s == "-":
            return -1.0
        return float(s)

    @torch.no_grad()
    def route_and_execute(self, prompt_text: str) -> Optional[Tuple[str, str]]:
        """Inspects `prompt_text` (the prompt up to the trigger boundary, BEFORE any generated answer).
        Returns `(slot_name, exact_answer_string)` if a co-processor fires, or `None` when dormant!
        """
        s = prompt_text.strip()
        dev = self.mb.Q_bus.device

        # 1. Exact Reduced Fractions
        m = self.RE_FRAC.search(s)
        if m:
            p1, q1, op, p2, q2 = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
            if q1 > 0 and q2 > 0:
                rp, rq = self.mb.nt_alu.fraction_op(p1, q1, op, p2, q2)
                return "numtheory.fraction", (str(rp) if rq == 1 else f"{rp}/{rq}")

        # 2. Modular Exponentiation a^b mod m
        m = self.RE_POWMOD.search(s)
        if m:
            a, b, mod = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if mod >= 1:
                return "numtheory.pow_mod", str(self.mb.nt_alu.pow_mod(a, b, mod))

        # 3. GCD / LCM
        m = self.RE_GCD.search(s)
        if m:
            fn, a, b = m.group(1).lower(), int(m.group(2)), int(m.group(3))
            ans = self.mb.nt_alu.gcd(a, b) if fn == "gcd" else self.mb.nt_alu.lcm(a, b)
            return f"numtheory.{fn}", str(ans)

        # 4. Combinatorics nCr / n!
        m = self.RE_COMB.search(s)
        if m:
            return "numtheory.nCr", str(self.mb.nt_alu.nCr(int(m.group(1)), int(m.group(2))))
        m = self.RE_FACT.search(s)
        if m:
            n = int(m.group(1))
            if n <= 16:
                return "numtheory.factorial", str(self.mb.nt_alu.factorial(n))

        # 5. Symbolic Polynomial Differentiation & Integration
        m = self.RE_DIFF.search(s)
        if m:
            return "numtheory.diff", self.mb.poly_alu.differentiate(m.group(1))
        m = self.RE_INT.search(s)
        if m:
            return "numtheory.integrate", self.mb.poly_alu.integrate(m.group(1))

        # 6. Quadratic & 2x2 Linear Systems
        m = self.RE_QUAD.search(s)
        if m:
            a, b, c = self._parse_coeff(m.group(1)), self._parse_coeff(m.group(2)), float(m.group(3).replace(" ", ""))
            res = self.mb.stats_eng.solve_quadratic(a, b, c)
            if not res["roots"]:
                return "linalg.quad", "no real roots"
            return "linalg.quad", ", ".join(_fmt_num(r) for r in res["roots"])

        m = self.RE_SYS2.search(s)
        if m:
            a1, b1, c1 = self._parse_coeff(m.group(1)), self._parse_coeff(m.group(2)), float(m.group(3))
            a2, b2, c2 = self._parse_coeff(m.group(4)), self._parse_coeff(m.group(5)), float(m.group(6))
            sol, _ = self.mb.lin_alu.solve([[a1, b1], [a2, b2]], [c1, c2])
            return "linalg.solve2", f"x={_fmt_num(sol[0])}, y={_fmt_num(sol[1])}"

        # 7. Character Counting & Bracket/JSON Pushdown Automaton
        m = self.RE_COUNT_CHAR.search(s)
        if m:
            ch, word = m.group(1), m.group(2)
            res = self.mb.auto_alu.analyze_text(word, target_char=ch)
            return "automata.count", str(res["char_count"])

        m = self.RE_BRACKETS.search(s)
        if m:
            res = self.mb.auto_alu.analyze_text(m.group(1), target_char="a")
            return "automata.brackets", ("true" if res["brackets_balanced"] else "false")

        # 8. 32-bit Bitwise & IPv4 CIDR
        m = self.RE_BITWISE.search(s)
        if m:
            a_str, op, b_str = m.group(1), m.group(2).lower(), m.group(3)
            is_hex = a_str.lower().startswith("0x") or b_str.lower().startswith("0x")
            a, bv = int(a_str, 0), int(b_str, 0)
            out = self.mb.bit_alu.run_op(a, bv, op)
            return "bitwise.op", (f"0x{out:X}" if is_hex else str(out))

        m = self.RE_CIDR.search(s)
        if m:
            info = self.mb.bit_alu.cidr_info(m.group(1))
            if "hosts" in s.lower():
                return "bitwise.cidr", str(info["usable_hosts"])
            if "network" in s.lower():
                return "bitwise.cidr", info["network"]
            return "bitwise.cidr", f"{info['network']} ({info['usable_hosts']} hosts)"

        # 9. Gregorian Calendar & Date Offset
        m = self.RE_DATE_ADD.search(s)
        if m:
            info = self.mb.cal_alu.date_info(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)))
            return "calendar.add", f"{info['date']} ({info['day_of_week']})"

        m = self.RE_DOW.search(s)
        if m:
            info = self.mb.cal_alu.date_info(int(m.group(1)), int(m.group(2)), int(m.group(3)), 0)
            return "calendar.dow", info["day_of_week"]

        # 10. Physics Chained Multi-Pass (Escape Velocity) & Unit Conversions
        m = self.RE_ESC_VEL.search(s)
        if m:
            unit = (m.group(1) or "m/s").lower()
            G, _ = self.mb.rom.lookup("G")
            Me, _ = self.mb.rom.lookup("M_earth")
            Re, _ = self.mb.rom.lookup("R_earth")
            rpn = compile_expr_to_rpn(f"sqrt(2 * ({G * Me}) / ({Re}))")
            ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=dev)
            ve_ms = float(self.mb.sci_alu(ops, imm, max_loops=loops)[0].item())
            if unit == "km/h":
                ve_kmh = self.mb.rom.convert(ve_ms, "m/s", "km/h")
                return "chain.physics", f"{ve_kmh:.2f} km/h"
            return "chain.physics", f"{ve_ms:.2f} m/s"

        m = self.RE_UNIT.search(s)
        if m:
            val, src_u, dst_u = float(m.group(1)), m.group(2), m.group(3)
            if (src_u, dst_u) in self.mb.rom.unit_to_idx:
                out = self.mb.rom.convert(val, src_u, dst_u)
                return "rom.unit", _fmt_num(out)

        # 10b. Active Self-Updating Fast-Weight Variable Binding & Recall!
        #      e.g. "let x = 42; let y = 17; x = 100; eval x * y + 5 ="
        m = self.RE_FAST_LET.search(s)
        if m:
            binds_str, eval_expr = m.group(1), m.group(2).strip()
            self.mb.fast_weights.reset_fast_weights()
            for bm in re.finditer(r"(?:let\s+)?([a-zA-Z_]\w*)\s*=\s*(-?\d+(?:\.\d+)?)", binds_str):
                self.mb.fast_weights.bind_scalar(bm.group(1), float(bm.group(2)))
            # Substitute bound variable names directly by READING through self.mb.fast_weights (`W_fast @ k`)!
            def _sub_var(vm):
                name = vm.group(0)
                val = self.mb.fast_weights.read_scalar(name)
                return f"({val})" if val is not None else name
            resolved = re.sub(r"\b[a-zA-Z_]\w*\b", _sub_var, eval_expr)
            try:
                rpn = compile_expr_to_rpn(resolved)
                ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=dev)
                val = float(self.mb.sci_alu(ops, imm, max_loops=loops)[0].item())
                return "fast_weights.eval", _fmt_num(val)
            except Exception:
                pass

        # 10c. Coding Co-Processors (LoopedCodeTraceVM, CodeSyntaxAutomaton, Thompson Regex/Slice, Systems ALU)
        m = self.RE_VM_SUMSQ.search(s)
        if m:
            n = int(m.group(1))
            prog = [
                (VM_MOVI, 0, 0, 0), (VM_MOVI, 1, 0, 1), (VM_MOVI, 2, 0, n + 1),
                (VM_JLT, 1, 2, 5), (VM_HALT, 0, 0, 0),
                (VM_MOVR, 3, 1, 0), (VM_MUL, 3, 1, 0), (VM_ADD, 0, 3, 0),
                (VM_ADDI, 1, 0, 1), (VM_JMP, 0, 0, 3),
            ]
            return "coding.vm_sumsq", str(self.mb.code_vm.run_program(prog, max_steps=max(200, n * 10))[0])

        m = self.RE_VM_FIB.search(s)
        if m:
            n = int(m.group(1))
            prog = [
                (VM_MOVI, 0, 0, 0), (VM_MOVI, 1, 0, 1), (VM_MOVI, 2, 0, n), (VM_MOVI, 3, 0, 0),
                (VM_JEQ, 2, 3, 11), (VM_MOVR, 3, 0, 0), (VM_ADD, 3, 1, 0),
                (VM_MOVR, 0, 1, 0), (VM_MOVR, 1, 3, 0), (VM_ADDI, 2, 0, -1),
                (VM_JMP, 0, 0, 3), (VM_HALT, 0, 0, 0),
            ]
            return "coding.vm_fib", str(self.mb.code_vm.run_program(prog, max_steps=max(200, n * 12))[0])

        m = self.RE_VM_DIVCNT.search(s)
        if m:
            n, d = int(m.group(1)), int(m.group(2))
            prog = [
                (VM_MOVI, 0, 0, 0), (VM_MOVI, 1, 0, 1), (VM_MOVI, 2, 0, n + 1),
                (VM_JLT, 1, 2, 5), (VM_HALT, 0, 0, 0),
                (VM_MOVR, 3, 1, 0), (VM_MOVI, 2, 0, d), (VM_MOD, 3, 2, 0),
                (VM_MOVI, 2, 0, 0), (VM_JNE, 3, 2, 11), (VM_ADDI, 0, 0, 1),
                (VM_ADDI, 1, 0, 1), (VM_MOVI, 2, 0, n + 1), (VM_JMP, 0, 0, 3),
            ]
            return "coding.vm_divcnt", str(self.mb.code_vm.run_program(prog, max_steps=max(400, n * 16))[0])

        m = self.RE_CODE_SYN.search(s)
        if m:
            res = self.mb.code_syntax.check_code(m.group(1))
            return "coding.syntax", ("true" if (res["valid_brackets"] and res["indent_ok"]) else "false")

        m = self.RE_CODE_CLOSER.search(s)
        if m:
            res = self.mb.code_syntax.check_code(m.group(1))
            return "coding.closer", res["expected_next_closer"] or "none"

        m = self.RE_REGEX.search(s)
        if m:
            hit = self.mb.regex_alu.regex_match(m.group(1), m.group(2))
            return "coding.regex", ("true" if hit else "false")

        m = self.RE_SLICE.search(s)
        if m:
            txt = m.group(1)
            st = int(m.group(2)) if m.group(2) else None
            sp = int(m.group(3)) if m.group(3) else None
            step = int(m.group(4)) if m.group(4) else None
            return "coding.slice", self.mb.regex_alu.py_slice(txt, st, sp, step)

        m = self.RE_UTF8.search(s)
        if m:
            _, blen = self.mb.regex_alu.utf8_len(m.group(1))
            return "coding.utf8", str(blen)

        m = self.RE_BSWAP.search(s)
        if m:
            sw = self.mb.sys_alu.byte_swap_32(int(m.group(1), 16))
            return "coding.bswap", f"0x{sw:08X}"

        m = self.RE_TWOS.search(s)
        if m:
            bits, val = int(m.group(1)), int(m.group(2))
            return f"coding.int{bits}", str(self.mb.sys_alu.to_signed(val, bits))

        m = self.RE_ALIGN.search(s)
        if m:
            return "coding.align", str(self.mb.sys_alu.align_up(int(m.group(1)), int(m.group(2))))

        # 11. Exact 6-digit Integer Arithmetic (`LoopedWeightALU`)
        m = self.RE_EXACT_INT.search(s)
        if m:
            a, op, bv = int(m.group(1)), m.group(2), int(m.group(3))
            if op != "/" or (bv > 0 and a % bv == 0):
                h0 = self.mb.int_alu.encode_registers(a, bv, op, active=True, device=dev)
                hf = self.mb.int_alu(h0.unsqueeze(0)).squeeze(0)
                q, _ = self.mb.int_alu.decode_registers(hf)
                return "int_alu", str(q)

        # 12. General Multi-Step Scientific PEMDAS (`LoopedScientificALU`)
        m = self.RE_SCI_EXPR.search(s)
        if m:
            expr = m.group(1).strip()
            if re.search(r"[+\-*/^]|sqrt|sin|cos|tan|exp|ln|log|abs", expr, re.I):
                try:
                    rpn = compile_expr_to_rpn(expr)
                    if not any(t == "PUSH_X" for t, _ in rpn):
                        ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=dev)
                        val = float(self.mb.sci_alu(ops, imm, max_loops=loops)[0].item())
                        if math.isfinite(val):
                            return "sci_alu", _fmt_num(val)
                except Exception:
                    pass

        return None


class AutonomousMotherboardHost(nn.Module):
    """Wraps ANY HuggingFace CausalLM with `WSPMotherboard` + `WSPBusRouter`.
    - Dormant prompts: returns exact untouched host logits (`max_abs_diff == 0.0e+00`) at 100% native TPS!
    - Triggered prompts: executes the exact compiled co-processor ONCE on trigger detection,
      caches the answer token sequence, and steers emission deterministically!
    """

    def __init__(self, host_model: nn.Module, tokenizer, motherboard: Optional[WSPMotherboard] = None):
        super().__init__()
        self.host = host_model
        self.tokenizer = tokenizer
        dev = next(p for p in host_model.parameters() if p.device.type != "meta").device
        cfg = getattr(host_model.config, "text_config", host_model.config)
        hdim = getattr(cfg, "hidden_size", 1024)
        self.mb = (motherboard if motherboard is not None else WSPMotherboard(hidden_size=hdim)).to(dev)
        self.router = WSPBusRouter(self.mb)
        self.nl_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else self.nl_id

        # Calibrate SVD nullspace bus against the host's actual lm_head!
        lm_head = None
        for mname, mmod in host_model.named_modules():
            if mname.endswith("lm_head") and hasattr(mmod, "weight"):
                lm_head = mmod
                break
        if lm_head is not None and lm_head.weight.is_floating_point() and lm_head.weight.device.type != "meta":
            self.nullspace_stats = self.mb.calibrate_nullspace_bus(lm_head.weight)
        else:
            self.nullspace_stats = {}

    @torch.no_grad()
    def generate_autonomous(self, prompt: str, max_new_tokens: int = 24) -> Tuple[str, Optional[str]]:
        """Greedy generation with autonomous zero-activation motherboard routing.
        Returns `(generated_text, fired_slot_or_None)`.
        """
        dev = next(self.host.parameters()).device
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(dev)

        # Check once whether the prompt triggers an autonomous co-processor!
        routed = self.router.route_and_execute(prompt)
        if routed is None:
            # 100% DORMANT NATIVE HOST PATH (ZERO overhead, bit-for-bit identical!)
            out_ids = self.host.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.eos_id
            )
            return self.tokenizer.decode(out_ids[0, ids.shape[1]:], skip_special_tokens=True).strip(), None

        slot_name, ans_str = routed
        ans_toks = self.tokenizer.encode(" " + ans_str, add_special_tokens=False)
        # Strip leading space if prompt already ends with whitespace
        if prompt.endswith((" ", "\n", "\t")):
            ans_toks = self.tokenizer.encode(ans_str, add_special_tokens=False)
        target_seq = ans_toks + [self.nl_id]

        gen = []
        for step_i in range(min(max_new_tokens, len(target_seq))):
            logits = self.host(input_ids=ids).logits
            delta = torch.zeros_like(logits[:, -1, :])
            delta[0, target_seq[step_i]] = 100.0
            logits[:, -1, :] = logits[:, -1, :] + delta
            nxt = int(logits[0, -1].argmax().item())
            gen.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
            if nxt in (self.nl_id, self.eos_id):
                break
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip(), slot_name


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mb = WSPMotherboard(hidden_size=256).to(device)
    router = WSPBusRouter(mb)

    # Also test sparse bundle pack & lossless reload!
    bundle_path = os.path.join(os.path.dirname(__file__), "wsp_motherboard_sparse.pt")
    pack_stats = mb.save_sparse_bundle(bundle_path)
    reload_diff = mb.load_sparse_bundle(bundle_path)
    print(f"\n=== Sparse Bundle & Autonomous Router Verification ({device}) ===")
    print(
        f"  Sparse packager : dense={pack_stats['dense_kb']} KB -> sparse={pack_stats['sparse_pt_kb']} KB "
        f"(gzip={pack_stats['gzip_kb']} KB, sparsity={pack_stats['sparsity_pct']}%, reload_diff={reload_diff:.1e})"
    )

    tests = [
        ("4827 * 9134 =", "44089818"),
        ("(48 + 37) * (100 - 25) / 5 =", "1275"),
        ("3/7 + 5/14 =", "11/14"),
        ("2^100 mod 17 =", "16"),
        ("gcd(48, 180) =", "12"),
        ("20 choose 7 =", "77520"),
        ("d/dx(3x^3 - 2x^2 + 5x - 7) =", "9x^2 - 4x + 5"),
        ("solve 2x^2 - 7x + 3 = 0", "0.5, 3"),
        ("solve 3x + y = 7, 2x - y = 3", "x=2, y=1"),
        ("how many 'r' in strawberry?", "3"),
        ('balanced json: {"a": [1, (2+3)]}?', "true"),
        ("0xDEAD xor 0xBEEF =", "0x6042"),
        ("hosts in 192.168.1.45/26?", "62"),
        ("2026-03-14 + 187 days =", "2026-09-17 (Thursday)"),
        ("100 C to F =", "212"),
        ("escape velocity of earth in km/h?", "40270.19 km/h"),
        # Dormant non-math prompts MUST return None!
        ("The capital of France is", None),
        ("Tell me a short bedtime story about a dog.", None),
    ]
    ok_n = 0
    for prompt, exp in tests:
        res = router.route_and_execute(prompt)
        got_ans = None if res is None else res[1]
        slot = "DORMANT" if res is None else res[0]
        hit = got_ans == exp
        ok_n += int(hit)
        print(f"  [{slot:18s}] {prompt:40s} -> {str(got_ans):22s} (exp {str(exp)}) {'OK' if hit else 'FAIL'}")

    print(f"  Router Score: {ok_n}/{len(tests)} ({100*ok_n/len(tests):.1f}%)")
    return ok_n == len(tests) and reload_diff == 0.0


def main():
    ap = argparse.ArgumentParser(description="Autonomous WSPBusRouter Verification")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
