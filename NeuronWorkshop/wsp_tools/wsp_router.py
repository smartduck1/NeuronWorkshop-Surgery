"""Route typed requests across a library of experimental circuits."""

from __future__ import annotations

import math


import re


from typing import Optional, Tuple

import torch

import torch.nn as nn

from .wsp_coding import (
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

from .wsp_math_engine import compile_expr_to_rpn, encode_rpn_batch

from .wsp_motherboard import WSPMotherboard


def _fmt_num(val: float) -> str:
    if abs(val - round(val)) < 0.0001 and abs(val) < 1000000000000.0:
        return str(int(round(val)))
    return f"{val:.6g}"


class WSPBusRouter(nn.Module):
    """Autonomous prompt/token-stream router connecting any LLM or Inkling 2 to `WSPMotherboard`."""

    RE_FRAC = re.compile(
        "(?:^|[\\s:])\\(?(-?\\d+)\\s*/\\s*(\\d+)\\)?\\s*([+\\-*/])\\s*\\(?(-?\\d+)\\s*/\\s*(\\d+)\\)?\\s*=$"
    )
    RE_POWMOD = re.compile(
        "(?:^|[\\s:])(-?\\d+)\\s*(?:\\^|\\*\\*)\\s*(\\d+)\\s*(?:mod|%)\\s*(\\d+)\\s*=$", re.I
    )
    RE_GCD = re.compile("(?:^|[\\s:])(gcd|lcm)\\s*\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\)\\s*=$", re.I)
    RE_COMB = re.compile("(?:^|[\\s:])(\\d+)\\s*(?:choose|C|nCr)\\s*(\\d+)\\s*=$", re.I)
    RE_FACT = re.compile("(?:^|[\\s:])(\\d{1,2})\\s*!\\s*=$")
    RE_DIFF = re.compile("d/dx\\s*\\(\\s*([^)]+)\\s*\\)\\s*=$", re.I)
    RE_INT = re.compile("(?:integrate|antiderivative)\\s*\\(\\s*([^)]+)\\s*\\)\\s*=$", re.I)
    RE_QUAD = re.compile(
        "solve\\s+([+\\-]?\\d*\\.?\\d*)\\s*x\\^2\\s*([+\\-]\\s*\\d*\\.?\\d*)\\s*x\\s*([+\\-]\\s*\\d+\\.?\\d*)\\s*=\\s*0\\s*(?:->|:|answer:)?\\s*$",
        re.I,
    )
    RE_SYS2 = re.compile(
        "solve\\s+([+\\-]?\\d*\\.?\\d*)x\\s*([+\\-]\\s*\\d*\\.?\\d*)y\\s*=\\s*([+\\-]?\\d+\\.?\\d*)\\s*[,;]\\s*([+\\-]?\\d*\\.?\\d*)x\\s*([+\\-]\\s*\\d*\\.?\\d*)y\\s*=\\s*([+\\-]?\\d+\\.?\\d*)\\s*(?:->|:|answer:)?\\s*$",
        re.I,
    )
    RE_COUNT_CHAR = re.compile(
        "how many\\s+['\\\"]?([a-zA-Z])['\\\"]?(?:'?s)?\\s+(?:are\\s+)?in\\s+['\\\"]?([a-zA-Z]+)['\\\"]?\\s*\\??\\s*(?:answer:|->|=)?\\s*$",
        re.I,
    )
    RE_BRACKETS = re.compile(
        "balanced\\s+(?:brackets|json)\\s*:\\s*(.+?)\\s*(?:->|=|\\?)\\s*$", re.I
    )
    RE_BITWISE = re.compile(
        "(?:^|[\\s:])(0x[0-9a-fA-F]+|\\d+)\\s+(and|or|xor)\\s+(0x[0-9a-fA-F]+|\\d+)\\s*=$", re.I
    )
    RE_CIDR = re.compile(
        "(?:cidr|subnet|hosts\\s+in|network\\s+of)\\s+(\\d+\\.\\d+\\.\\d+\\.\\d+/\\d+)\\s*(?:->|=|\\?|answer:)?\\s*$",
        re.I,
    )
    RE_DATE_ADD = re.compile(
        "(\\d{4})-(\\d{2})-(\\d{2})\\s*\\+\\s*(\\d+)\\s*days?\\s*(?:->|=|\\?|answer:)?\\s*$", re.I
    )
    RE_DOW = re.compile(
        "day of (?:the )?week\\s+(?:for\\s+|is\\s+)?(\\d{4})-(\\d{2})-(\\d{2})\\s*(?:->|=|\\?|answer:)?\\s*$",
        re.I,
    )
    RE_UNIT = re.compile(
        "(?:convert\\s+)?(-?\\d+(?:\\.\\d+)?)\\s*(m/s|km/h|mph|km|mi|kg|lb|C|F|K|GB|MiB|GiB|MB|eV|J)\\s+(?:to|in)\\s+(m/s|km/h|mph|km|mi|kg|lb|C|F|K|GB|MiB|GiB|MB|eV|J)\\s*(?:->|=|\\?)?\\s*$"
    )
    RE_ESC_VEL = re.compile(
        "escape velocity of earth(?:\\s+in\\s+(km/h|m/s))?\\s*(?:->|=|\\?|answer:)?\\s*$", re.I
    )
    RE_FAST_LET = re.compile(
        "((?:(?:let\\s+)?[a-zA-Z_]\\w*\\s*=\\s*-?\\d+(?:\\.\\d+)?\\s*[;,]\\s*)+)(?:eval|compute|what is)\\s+(.+?)\\s*(?:=|\\?)\\s*$",
        re.I,
    )
    RE_VM_SUMSQ = re.compile("trace\\s+sum_sq\\s*\\(\\s*(\\d+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I)
    RE_VM_FIB = re.compile("trace\\s+fib\\s*\\(\\s*(\\d+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I)
    RE_VM_DIVCNT = re.compile(
        "trace\\s+count_div\\s*\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I
    )
    RE_CODE_SYN = re.compile(
        "code\\s+syntax\\s+valid\\s*:\\s*(.+?)\\s*(?:->|\\?)\\s*$", re.I | re.S
    )
    RE_CODE_CLOSER = re.compile("next\\s+closer\\s*:\\s*(.+?)\\s*(?:->|\\?)\\s*$", re.I | re.S)
    RE_REGEX = re.compile(
        "regex\\s+/([^/]+)/\\s+matches\\s+['\\\"]([^'\\\"]*)['\\\"]\\s*\\??\\s*$", re.I
    )
    RE_SLICE = re.compile(
        "slice\\s+['\\\"]([^'\\\"]+)['\\\"]\\s*\\[\\s*(-?\\d*)\\s*:\\s*(-?\\d*)\\s*(?::\\s*(-?\\d*))?\\s*\\]\\s*(?:=|\\?)?\\s*$",
        re.I,
    )
    RE_UTF8 = re.compile("utf8\\s+bytes\\s+of\\s+['\\\"]([^'\\\"]+)['\\\"]\\s*\\??\\s*$", re.I)
    RE_BSWAP = re.compile("bswap32\\s*\\(\\s*(0x[0-9a-fA-F]+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I)
    RE_TWOS = re.compile("int(8|16|32)\\s*\\(\\s*(\\d+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I)
    RE_ALIGN = re.compile(
        "align_up\\s*\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*\\)\\s*(?:=|\\?)?\\s*$", re.I
    )
    RE_EXACT_INT = re.compile("(?:^|[\\s:])(\\d{1,6})\\s*([+\\-*/])\\s*(\\d{1,6})\\s*=$")
    RE_SCI_EXPR = re.compile(
        "((?:(?:\\d+(?:\\.\\d+)?(?:[eE][+\\-]?\\d+)?|pi|e|sqrt|sin|cos|tan|exp|ln|log|abs|[+\\-*/^()\\s])){3,})\\s*=$",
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
        m = self.RE_FRAC.search(s)
        if m:
            p1, q1, op, p2, q2 = (
                int(m.group(1)),
                int(m.group(2)),
                m.group(3),
                int(m.group(4)),
                int(m.group(5)),
            )
            if q1 > 0 and q2 > 0:
                rp, rq = self.mb.nt_alu.fraction_op(p1, q1, op, p2, q2)
                return ("numtheory.fraction", str(rp) if rq == 1 else f"{rp}/{rq}")
        m = self.RE_POWMOD.search(s)
        if m:
            a, b, mod = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if mod >= 1:
                return ("numtheory.pow_mod", str(self.mb.nt_alu.pow_mod(a, b, mod)))
        m = self.RE_GCD.search(s)
        if m:
            fn, a, b = (m.group(1).lower(), int(m.group(2)), int(m.group(3)))
            ans = self.mb.nt_alu.gcd(a, b) if fn == "gcd" else self.mb.nt_alu.lcm(a, b)
            return (f"numtheory.{fn}", str(ans))
        m = self.RE_COMB.search(s)
        if m:
            return ("numtheory.nCr", str(self.mb.nt_alu.nCr(int(m.group(1)), int(m.group(2)))))
        m = self.RE_FACT.search(s)
        if m:
            n = int(m.group(1))
            if n <= 16:
                return ("numtheory.factorial", str(self.mb.nt_alu.factorial(n)))
        m = self.RE_DIFF.search(s)
        if m:
            return ("numtheory.diff", self.mb.poly_alu.differentiate(m.group(1)))
        m = self.RE_INT.search(s)
        if m:
            return ("numtheory.integrate", self.mb.poly_alu.integrate(m.group(1)))
        m = self.RE_QUAD.search(s)
        if m:
            a, b, c = (
                self._parse_coeff(m.group(1)),
                self._parse_coeff(m.group(2)),
                float(m.group(3).replace(" ", "")),
            )
            res = self.mb.stats_eng.solve_quadratic(a, b, c)
            if not res["roots"]:
                return ("linalg.quad", "no real roots")
            return ("linalg.quad", ", ".join((_fmt_num(r) for r in res["roots"])))
        m = self.RE_SYS2.search(s)
        if m:
            a1, b1, c1 = (
                self._parse_coeff(m.group(1)),
                self._parse_coeff(m.group(2)),
                float(m.group(3)),
            )
            a2, b2, c2 = (
                self._parse_coeff(m.group(4)),
                self._parse_coeff(m.group(5)),
                float(m.group(6)),
            )
            sol, _ = self.mb.lin_alu.solve([[a1, b1], [a2, b2]], [c1, c2])
            return ("linalg.solve2", f"x={_fmt_num(sol[0])}, y={_fmt_num(sol[1])}")
        m = self.RE_COUNT_CHAR.search(s)
        if m:
            ch, word = (m.group(1), m.group(2))
            res = self.mb.auto_alu.analyze_text(word, target_char=ch)
            return ("automata.count", str(res["char_count"]))
        m = self.RE_BRACKETS.search(s)
        if m:
            res = self.mb.auto_alu.analyze_text(m.group(1), target_char="a")
            return ("automata.brackets", "true" if res["brackets_balanced"] else "false")
        m = self.RE_BITWISE.search(s)
        if m:
            a_str, op, b_str = (m.group(1), m.group(2).lower(), m.group(3))
            is_hex = a_str.lower().startswith("0x") or b_str.lower().startswith("0x")
            a, bv = (int(a_str, 0), int(b_str, 0))
            out = self.mb.bit_alu.run_op(a, bv, op)
            return ("bitwise.op", f"0x{out:X}" if is_hex else str(out))
        m = self.RE_CIDR.search(s)
        if m:
            info = self.mb.bit_alu.cidr_info(m.group(1))
            if "hosts" in s.lower():
                return ("bitwise.cidr", str(info["usable_hosts"]))
            if "network" in s.lower():
                return ("bitwise.cidr", info["network"])
            return ("bitwise.cidr", f"{info['network']} ({info['usable_hosts']} hosts)")
        m = self.RE_DATE_ADD.search(s)
        if m:
            info = self.mb.cal_alu.date_info(
                int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            )
            return ("calendar.add", f"{info['date']} ({info['day_of_week']})")
        m = self.RE_DOW.search(s)
        if m:
            info = self.mb.cal_alu.date_info(int(m.group(1)), int(m.group(2)), int(m.group(3)), 0)
            return ("calendar.dow", info["day_of_week"])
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
                return ("chain.physics", f"{ve_kmh:.2f} km/h")
            return ("chain.physics", f"{ve_ms:.2f} m/s")
        m = self.RE_UNIT.search(s)
        if m:
            val, src_u, dst_u = (float(m.group(1)), m.group(2), m.group(3))
            if (src_u, dst_u) in self.mb.rom.unit_to_idx:
                out = self.mb.rom.convert(val, src_u, dst_u)
                return ("rom.unit", _fmt_num(out))
        m = self.RE_FAST_LET.search(s)
        if m:
            binds_str, eval_expr = (m.group(1), m.group(2).strip())
            self.mb.fast_weights.reset_fast_weights()
            for bm in re.finditer(
                "(?:let\\s+)?([a-zA-Z_]\\w*)\\s*=\\s*(-?\\d+(?:\\.\\d+)?)", binds_str
            ):
                self.mb.fast_weights.bind_scalar(bm.group(1), float(bm.group(2)))

            def _sub_var(vm):
                name = vm.group(0)
                val = self.mb.fast_weights.read_scalar(name)
                return f"({val})" if val is not None else name

            resolved = re.sub("\\b[a-zA-Z_]\\w*\\b", _sub_var, eval_expr)
            try:
                rpn = compile_expr_to_rpn(resolved)
                ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=dev)
                val = float(self.mb.sci_alu(ops, imm, max_loops=loops)[0].item())
                return ("fast_weights.eval", _fmt_num(val))
            except Exception:
                pass
        m = self.RE_VM_SUMSQ.search(s)
        if m:
            n = int(m.group(1))
            prog = [
                (VM_MOVI, 0, 0, 0),
                (VM_MOVI, 1, 0, 1),
                (VM_MOVI, 2, 0, n + 1),
                (VM_JLT, 1, 2, 5),
                (VM_HALT, 0, 0, 0),
                (VM_MOVR, 3, 1, 0),
                (VM_MUL, 3, 1, 0),
                (VM_ADD, 0, 3, 0),
                (VM_ADDI, 1, 0, 1),
                (VM_JMP, 0, 0, 3),
            ]
            return (
                "coding.vm_sumsq",
                str(self.mb.code_vm.run_program(prog, max_steps=max(200, n * 10))[0]),
            )
        m = self.RE_VM_FIB.search(s)
        if m:
            n = int(m.group(1))
            prog = [
                (VM_MOVI, 0, 0, 0),
                (VM_MOVI, 1, 0, 1),
                (VM_MOVI, 2, 0, n),
                (VM_MOVI, 3, 0, 0),
                (VM_JEQ, 2, 3, 11),
                (VM_MOVR, 3, 0, 0),
                (VM_ADD, 3, 1, 0),
                (VM_MOVR, 0, 1, 0),
                (VM_MOVR, 1, 3, 0),
                (VM_ADDI, 2, 0, -1),
                (VM_JMP, 0, 0, 3),
                (VM_HALT, 0, 0, 0),
            ]
            return (
                "coding.vm_fib",
                str(self.mb.code_vm.run_program(prog, max_steps=max(200, n * 12))[0]),
            )
        m = self.RE_VM_DIVCNT.search(s)
        if m:
            n, d = (int(m.group(1)), int(m.group(2)))
            prog = [
                (VM_MOVI, 0, 0, 0),
                (VM_MOVI, 1, 0, 1),
                (VM_MOVI, 2, 0, n + 1),
                (VM_JLT, 1, 2, 5),
                (VM_HALT, 0, 0, 0),
                (VM_MOVR, 3, 1, 0),
                (VM_MOVI, 2, 0, d),
                (VM_MOD, 3, 2, 0),
                (VM_MOVI, 2, 0, 0),
                (VM_JNE, 3, 2, 11),
                (VM_ADDI, 0, 0, 1),
                (VM_ADDI, 1, 0, 1),
                (VM_MOVI, 2, 0, n + 1),
                (VM_JMP, 0, 0, 3),
            ]
            return (
                "coding.vm_divcnt",
                str(self.mb.code_vm.run_program(prog, max_steps=max(400, n * 16))[0]),
            )
        m = self.RE_CODE_SYN.search(s)
        if m:
            res = self.mb.code_syntax.check_code(m.group(1))
            return (
                "coding.syntax",
                "true" if res["valid_brackets"] and res["indent_ok"] else "false",
            )
        m = self.RE_CODE_CLOSER.search(s)
        if m:
            res = self.mb.code_syntax.check_code(m.group(1))
            return ("coding.closer", res["expected_next_closer"] or "none")
        m = self.RE_REGEX.search(s)
        if m:
            hit = self.mb.regex_alu.regex_match(m.group(1), m.group(2))
            return ("coding.regex", "true" if hit else "false")
        m = self.RE_SLICE.search(s)
        if m:
            txt = m.group(1)
            st = int(m.group(2)) if m.group(2) else None
            sp = int(m.group(3)) if m.group(3) else None
            step = int(m.group(4)) if m.group(4) else None
            return ("coding.slice", self.mb.regex_alu.py_slice(txt, st, sp, step))
        m = self.RE_UTF8.search(s)
        if m:
            _, blen = self.mb.regex_alu.utf8_len(m.group(1))
            return ("coding.utf8", str(blen))
        m = self.RE_BSWAP.search(s)
        if m:
            sw = self.mb.sys_alu.byte_swap_32(int(m.group(1), 16))
            return ("coding.bswap", f"0x{sw:08X}")
        m = self.RE_TWOS.search(s)
        if m:
            bits, val = (int(m.group(1)), int(m.group(2)))
            return (f"coding.int{bits}", str(self.mb.sys_alu.to_signed(val, bits)))
        m = self.RE_ALIGN.search(s)
        if m:
            return ("coding.align", str(self.mb.sys_alu.align_up(int(m.group(1)), int(m.group(2)))))
        m = self.RE_EXACT_INT.search(s)
        if m:
            a, op, bv = (int(m.group(1)), m.group(2), int(m.group(3)))
            if op != "/" or (bv > 0 and a % bv == 0):
                h0 = self.mb.int_alu.encode_registers(a, bv, op, active=True, device=dev)
                hf = self.mb.int_alu(h0.unsqueeze(0)).squeeze(0)
                q, _ = self.mb.int_alu.decode_registers(hf)
                return ("int_alu", str(q))
        m = self.RE_SCI_EXPR.search(s)
        if m:
            expr = m.group(1).strip()
            if re.search("[+\\-*/^]|sqrt|sin|cos|tan|exp|ln|log|abs", expr, re.I):
                try:
                    rpn = compile_expr_to_rpn(expr)
                    if not any((t == "PUSH_X" for t, _ in rpn)):
                        ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=dev)
                        val = float(self.mb.sci_alu(ops, imm, max_loops=loops)[0].item())
                        if math.isfinite(val):
                            return ("sci_alu", _fmt_num(val))
                except Exception:
                    pass
        return None


class AutonomousMotherboardHost(nn.Module):
    """Wraps ANY HuggingFace CausalLM with `WSPMotherboard` + `WSPBusRouter`.
    - Dormant prompts: returns exact untouched host logits (`max_abs_diff == 0.0e+00`) at 100% native TPS!
    - Triggered prompts: executes the exact compiled co-processor ONCE on trigger detection,
      caches the answer token sequence, and steers emission deterministically!
    """

    def __init__(
        self, host_model: nn.Module, tokenizer, motherboard: Optional[WSPMotherboard] = None
    ):
        super().__init__()
        self.host = host_model
        self.tokenizer = tokenizer
        dev = next((p for p in host_model.parameters() if p.device.type != "meta")).device
        cfg = getattr(host_model.config, "text_config", host_model.config)
        hdim = getattr(cfg, "hidden_size", 1024)
        self.mb = (motherboard if motherboard is not None else WSPMotherboard(hidden_size=hdim)).to(
            dev
        )
        self.router = WSPBusRouter(self.mb)
        self.nl_id = tokenizer.encode("\n", add_special_tokens=False)[-1]
        self.eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else self.nl_id
        lm_head = None
        for mname, mmod in host_model.named_modules():
            if mname.endswith("lm_head") and hasattr(mmod, "weight"):
                lm_head = mmod
                break
        if (
            lm_head is not None
            and lm_head.weight.is_floating_point()
            and (lm_head.weight.device.type != "meta")
        ):
            self.nullspace_stats = self.mb.calibrate_nullspace_bus(lm_head.weight)
        else:
            self.nullspace_stats = {}

    @torch.no_grad()
    def generate_autonomous(
        self, prompt: str, max_new_tokens: int = 24
    ) -> Tuple[str, Optional[str]]:
        """Greedy generation with autonomous zero-activation motherboard routing.
        Returns `(generated_text, fired_slot_or_None)`.
        """
        dev = next(self.host.parameters()).device
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(dev)
        routed = self.router.route_and_execute(prompt)
        if routed is None:
            out_ids = self.host.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.eos_id
            )
            return (
                self.tokenizer.decode(out_ids[0, ids.shape[1] :], skip_special_tokens=True).strip(),
                None,
            )
        slot_name, ans_str = routed
        ans_toks = self.tokenizer.encode(" " + ans_str, add_special_tokens=False)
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
        return (self.tokenizer.decode(gen, skip_special_tokens=True).strip(), slot_name)
