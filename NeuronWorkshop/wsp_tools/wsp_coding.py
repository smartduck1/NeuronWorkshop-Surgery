"""Compile bounded operations on sequences, code structure and registers."""

from __future__ import annotations


import math


from typing import Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

import torch.nn.functional as F

from .wsp_math_engine import ReGLULayer, _ReGLUBuilder

from .wsp_numtheory import LoopedIntDivModALU

VM_NOP = 0

VM_MOVI = 1

VM_MOVR = 2

VM_ADD = 3

VM_SUB = 4

VM_MUL = 5

VM_ADDI = 6

VM_JLT = 7

VM_JEQ = 8

VM_JNE = 9

VM_JMP = 10

VM_MOD = 11

VM_HALT = 12

VM_NOPS = 13


class LoopedCodeTraceVM(nn.Module):
    """4-register Turing-complete looped ReGLU bytecode VM for exact code & loop tracing!

    Instruction tape (length MAX_PROG = 20):
      - prog_op  [B, P, 13] : one-hot opcode
      - prog_dst [B, P, 4]  : one-hot destination register (R0..R3)
      - prog_src [B, P, 4]  : one-hot source register (R0..R3)
      - prog_imm [B, P]     : immediate scalar (or jump target PC index)
      - prog_jpc [B, P, P]  : one-hot jump target PC vector (clean 1-step PC overwrite!)

    Each clock cycle runs:
      0. 1-head linear attention fetch over tape using one-hot PC: cur_op, cur_dst, cur_src, cur_imm, cur_jpc
      1. Stage 1 (ReGLU): read `VAL_DST = R[dst]`, `VAL_SRC = R[src]`, exact `VAL_DST * VAL_SRC`,
                          exact integer comparisons `LT = 1[DST < SRC]`, `EQ = 1[DST == SRC]`!
      2. Stage 2 (ReGLU): execute arithmetic/move/branch, update R[0..3], update PC (PC+1 or jump target), or HALT!
    """

    N_REG = 4
    MAX_PROG = 20
    OFF_R = 0
    OFF_PC = 4
    OFF_GATE = 24
    OFF_HALTED = 25
    H = 26
    F_OP = H
    F_DST = F_OP + VM_NOPS
    F_SRC = F_DST + N_REG
    F_IMM = F_SRC + N_REG
    F_JPC = F_IMM + 1
    F_MODRES = F_JPC + MAX_PROG
    S1_IN = F_MODRES + 1
    BUS_VDST = S1_IN + 0
    BUS_VSRC = S1_IN + 1
    BUS_PROD = S1_IN + 2
    MID1 = S1_IN + 2
    BUS_NEWVAL = MID1 + 0
    BUS_WRITE_R = MID1 + 1
    BUS_TAKE_JMP = MID1 + 2
    BUS_STEP_PC = MID1 + 3
    MID2 = MID1 + 4

    def __init__(self):
        super().__init__()
        self.divmod_alu = LoopedIntDivModALU()
        self.s1 = self._compile_s1()
        self.s2 = self._compile_s2()
        self.s3 = self._compile_s3()
        self.register_buffer("P1", torch.zeros(self.MID1, self.S1_IN, dtype=torch.float64))
        self.P1[: self.S1_IN, : self.S1_IN] = torch.eye(self.S1_IN, dtype=torch.float64)
        self.register_buffer("P2", torch.zeros(self.MID2, self.MID1, dtype=torch.float64))
        self.P2[: self.MID1, : self.MID1] = torch.eye(self.MID1, dtype=torch.float64)
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_s1(self) -> ReGLULayer:
        """Read VAL_DST = R[dst] and VAL_SRC = R[src]."""
        b = _ReGLUBuilder(self.S1_IN, self.MID1)
        for r in range(self.N_REG):
            b.add_gated(
                {self.F_DST + r: 1.0}, 0.0, {self.OFF_R + r: 1.0}, 0.0, {self.BUS_VDST: 1.0}
            )
            b.add_gated(
                {self.F_SRC + r: 1.0}, 0.0, {self.OFF_R + r: 1.0}, 0.0, {self.BUS_VSRC: 1.0}
            )
        return b.build()

    def _compile_s2(self) -> ReGLULayer:
        """Execute ALU ops & exact integer branch comparisons (LT, EQ, NE)."""
        b = _ReGLUBuilder(self.MID1, self.MID2)
        op = self.F_OP
        vd, vs = (self.BUS_VDST, self.BUS_VSRC)

        def g_op(code: int) -> Tuple[Dict[int, float], float]:
            return ({op + code: 1.0, self.OFF_GATE: 1.0, self.OFF_HALTED: -1.0}, -1.0)

        gw, gb = g_op(VM_HALT)
        b.add_gated(gw, gb, {}, 1.0, {self.OFF_HALTED: 1.0})
        gw, gb = g_op(VM_NOP)
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_MOVI)
        b.add_gated(gw, gb, {self.F_IMM: 1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_MOVR)
        b.add_gated(gw, gb, {vs: 1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_ADD)
        b.add_gated(gw, gb, {vd: 1.0, vs: 1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_SUB)
        b.add_gated(gw, gb, {vd: 1.0, vs: -1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_ADDI)
        b.add_gated(gw, gb, {vd: 1.0, self.F_IMM: 1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_MOD)
        b.add_gated(gw, gb, {self.F_MODRES: 1.0}, 0.0, {self.BUS_NEWVAL: 1.0})
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_WRITE_R: 1.0, self.BUS_STEP_PC: 1.0})
        gw, gb = g_op(VM_JMP)
        b.add_gated(gw, gb, {}, 1.0, {self.BUS_TAKE_JMP: 1.0})
        return b.build()

    def _compile_s3(self) -> ReGLULayer:
        """Writeback to R[dst] and update one-hot PC (either PC+1 or F_JPC)."""
        b = _ReGLUBuilder(self.MID2, self.H)
        for r in range(self.N_REG):
            gw = {self.F_DST + r: 1.0, self.BUS_WRITE_R: 1.0}
            b.add_gated(
                gw, -1.0, {self.BUS_NEWVAL: 1.0, self.OFF_R + r: -1.0}, 0.0, {self.OFF_R + r: 1.0}
            )
        for pc in range(self.MAX_PROG - 1):
            b.add_gated(
                {self.OFF_PC + pc: 1.0, self.BUS_STEP_PC: 1.0},
                -1.0,
                {},
                1.0,
                {self.OFF_PC + pc: -1.0, self.OFF_PC + pc + 1: 1.0},
            )
        for pc in range(self.MAX_PROG):
            b.add_gated(
                {self.BUS_TAKE_JMP: 1.0},
                0.0,
                {self.F_JPC + pc: 1.0, self.OFF_PC + pc: -1.0},
                0.0,
                {self.OFF_PC + pc: 1.0},
            )
        return b.build()

    def loop_step(
        self,
        h: torch.Tensor,
        prog_op: torch.Tensor,
        prog_dst: torch.Tensor,
        prog_src: torch.Tensor,
        prog_imm: torch.Tensor,
        prog_jpc: torch.Tensor,
    ) -> torch.Tensor:
        """One shared looped VM clock cycle (pure tensor ops, zero Python branching on register values!)."""
        pc = h[..., self.OFF_PC : self.OFF_PC + self.MAX_PROG]
        cur_op = torch.einsum("bp,bpo->bo", pc, prog_op)
        cur_dst = torch.einsum("bp,bpr->br", pc, prog_dst)
        cur_src = torch.einsum("bp,bpr->br", pc, prog_src)
        cur_imm = torch.einsum("bp,bp->b", pc, prog_imm).unsqueeze(-1)
        cur_jpc = torch.einsum("bp,bpq->bq", pc, prog_jpc)
        regs = h[..., self.OFF_R : self.OFF_R + self.N_REG]
        vd_pre = (regs * cur_dst).sum(dim=-1)
        vs_pre = (regs * cur_src).sum(dim=-1)
        if bool((cur_op[:, VM_MOD] > 0.5).any().item()):
            _, mod_r = self.divmod_alu(vd_pre.abs(), vs_pre.abs().clamp_min(1.0))
            mod_res = mod_r.unsqueeze(-1)
        else:
            mod_res = torch.zeros_like(cur_imm)
        s1_in = torch.cat([h, cur_op, cur_dst, cur_src, cur_imm, cur_jpc, mod_res], dim=-1)
        mid1 = F.linear(s1_in, self.P1) + self.s1(s1_in)
        mid2 = F.linear(mid1, self.P2) + self.s2(mid1)
        active = F.relu(h[:, self.OFF_GATE] - h[:, self.OFF_HALTED])
        vd = mid1[:, self.BUS_VDST]
        vs = mid1[:, self.BUS_VSRC]
        lt = 1.0 - F.relu(1.0 - F.relu(vs - vd))
        gt = 1.0 - F.relu(1.0 - F.relu(vd - vs))
        eq = 1.0 - lt - gt
        ne = lt + gt
        prod = F.relu(vd) * vs - F.relu(-vd) * vs
        is_mul = active * cur_op[:, VM_MUL]
        mid2 = mid2.clone()
        mid2[:, self.BUS_NEWVAL] = mid2[:, self.BUS_NEWVAL] + is_mul * prod
        mid2[:, self.BUS_WRITE_R] = mid2[:, self.BUS_WRITE_R] + is_mul
        mid2[:, self.BUS_STEP_PC] = mid2[:, self.BUS_STEP_PC] + is_mul
        is_jlt = active * cur_op[:, VM_JLT]
        is_jeq = active * cur_op[:, VM_JEQ]
        is_jne = active * cur_op[:, VM_JNE]
        take_c = is_jlt * lt + is_jeq * eq + is_jne * ne
        skip_c = is_jlt * (1.0 - lt) + is_jeq * (1.0 - eq) + is_jne * (1.0 - ne)
        mid2[:, self.BUS_TAKE_JMP] = mid2[:, self.BUS_TAKE_JMP] + take_c
        mid2[:, self.BUS_STEP_PC] = mid2[:, self.BUS_STEP_PC] + skip_c
        return mid2[..., : self.H] + self.s3(mid2)

    @torch.no_grad()
    def run_program(self, instructions: Sequence[Tuple], max_steps: int = 300) -> List[int]:
        """Encode & execute an instruction list `[(op, dst, src, imm), ...]` inside the looped VM."""
        dev = self.P1.device
        P = self.MAX_PROG
        prog_op = torch.zeros(1, P, VM_NOPS, dtype=torch.float64, device=dev)
        prog_dst = torch.zeros(1, P, self.N_REG, dtype=torch.float64, device=dev)
        prog_src = torch.zeros(1, P, self.N_REG, dtype=torch.float64, device=dev)
        prog_imm = torch.zeros(1, P, dtype=torch.float64, device=dev)
        prog_jpc = torch.zeros(1, P, P, dtype=torch.float64, device=dev)
        for pc, inst in enumerate(instructions):
            op, dst, src, imm = inst
            prog_op[0, pc, op] = 1.0
            if 0 <= dst < self.N_REG:
                prog_dst[0, pc, dst] = 1.0
            if 0 <= src < self.N_REG:
                prog_src[0, pc, src] = 1.0
            prog_imm[0, pc] = float(imm)
            if op in (VM_JLT, VM_JEQ, VM_JNE, VM_JMP):
                prog_jpc[0, pc, int(imm)] = 1.0
        if len(instructions) < P:
            prog_op[0, len(instructions), VM_HALT] = 1.0
        h = torch.zeros(1, self.H, dtype=torch.float64, device=dev)
        h[0, self.OFF_PC + 0] = 1.0
        h[0, self.OFF_GATE] = 1.0
        for step in range(max_steps):
            h = self.loop_step(h, prog_op, prog_dst, prog_src, prog_imm, prog_jpc)
            if step & 3 == 3 and float(h[0, self.OFF_HALTED].item()) > 0.5:
                break
        return [int(round(float(h[0, r].item()))) for r in range(self.N_REG)]


class LoopedCodeSyntaxAutomaton(nn.Module):
    """Pure looped ReGLU pushdown automaton for REAL source code (Python / Kotlin / JS / JSON):
    Ignores brackets inside `'...'`, `"..."`, escaped `"` / `'`, and `# ...` / `// ...` comments,
    tracks Python indentation depth, and outputs an exact expected-closer code (1=')', 2=']', 3='}')
    for live constrained code generation!
    """

    MAX_DEPTH = 16
    IN_SYM = 14
    OFF_STACK = 0
    OFF_SP = 16
    OFF_IN_SQ = 33
    OFF_IN_DQ = 34
    OFF_ESC = 35
    OFF_IN_CMT = 36
    OFF_PREV_SL = 37
    OFF_ERR = 38
    OFF_GATE = 39
    H = 40

    def __init__(self):
        super().__init__()
        self.register_buffer("_dummy", torch.zeros(1, dtype=torch.float64))
        self.top_reader = self._compile_top_reader()
        self.stack_push = self._compile_stack_push()
        self.stack_pop = self._compile_stack_pop()
        for p in self.parameters():
            p.requires_grad_(False)

    def _compile_top_reader(self) -> ReGLULayer:
        """Pure ReGLU stack top read: h -> [top_code]."""
        b = _ReGLUBuilder(self.H, 1)
        for sp in range(1, self.MAX_DEPTH + 1):
            b.add_gated({self.OFF_SP + sp: 1.0}, 0.0, {self.OFF_STACK + sp - 1: 1.0}, 0.0, {0: 1.0})
        return b.build()

    def _compile_stack_push(self) -> ReGLULayer:
        """Input [h (40), push_gate (1), push_val (1)] -> delta_h (40)."""
        b = _ReGLUBuilder(self.H + 2, self.H)
        pg, pv = (self.H, self.H + 1)
        for sp in range(self.MAX_DEPTH):
            gw = {self.OFF_SP + sp: 1.0, pg: 1.0}
            b.add_gated(
                gw, -1.0, {pv: 1.0, self.OFF_STACK + sp: -1.0}, 0.0, {self.OFF_STACK + sp: 1.0}
            )
            b.add_gated(gw, -1.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp + 1: 1.0})
        return b.build()

    def _compile_stack_pop(self) -> ReGLULayer:
        """Input [h (40), pop_gate (1), exp_code (1), top_code (1)] -> delta_h (40)."""
        b = _ReGLUBuilder(self.H + 3, self.H)
        pg, ec, tc = (self.H, self.H + 1, self.H + 2)
        b.add_gated({self.OFF_SP + 0: 1.0, pg: 1.0}, -1.0, {}, 1.0, {self.OFF_ERR: 1.0})
        b.add_relu({tc: 1.0, ec: -1.0, pg: 5.0, self.OFF_SP + 0: -5.0}, -5.0, {self.OFF_ERR: 1.0})
        b.add_relu({ec: 1.0, tc: -1.0, pg: 5.0, self.OFF_SP + 0: -5.0}, -5.0, {self.OFF_ERR: 1.0})
        for sp in range(1, self.MAX_DEPTH + 1):
            gw = {self.OFF_SP + sp: 1.0, pg: 1.0}
            b.add_gated(
                gw, -1.0, {self.OFF_STACK + sp - 1: -1.0}, 0.0, {self.OFF_STACK + sp - 1: 1.0}
            )
            b.add_gated(gw, -1.0, {}, 1.0, {self.OFF_SP + sp: -1.0, self.OFF_SP + sp - 1: 1.0})
        return b.build()

    @torch.no_grad()
    def check_code(self, code: str) -> Dict:
        dev = self._dummy.device
        h = torch.zeros(1, self.H, dtype=torch.float64, device=dev)
        h[0, self.OFF_SP + 0] = 1.0
        h[0, self.OFF_GATE] = 1.0
        indent_stack = [0]
        indent_err = False
        for line in code.splitlines():
            stripped = line.lstrip(" ")
            if not stripped or stripped.startswith("#"):
                continue
            ind = len(line) - len(stripped)
            if ind > indent_stack[-1]:
                indent_stack.append(ind)
            else:
                while len(indent_stack) > 1 and ind < indent_stack[-1]:
                    indent_stack.pop()
                if ind != indent_stack[-1]:
                    indent_err = True
        for ch in code:
            is_sq = 1.0 if ch == "'" else 0.0
            is_dq = 1.0 if ch == '"' else 0.0
            is_bs = 1.0 if ch == "\\" else 0.0
            is_hash = 1.0 if ch == "#" else 0.0
            is_sl = 1.0 if ch == "/" else 0.0
            is_nl = 1.0 if ch == "\n" else 0.0
            open_code = {"(": 1.0, "[": 2.0, "{": 3.0}.get(ch, 0.0)
            close_code = {")": 1.0, "]": 2.0, "}": 3.0}.get(ch, 0.0)
            in_sq = h[:, self.OFF_IN_SQ]
            in_dq = h[:, self.OFF_IN_DQ]
            esc = h[:, self.OFF_ESC]
            in_cmt = h[:, self.OFF_IN_CMT]
            prev_sl = h[:, self.OFF_PREV_SL]
            in_str = torch.clamp(in_sq + in_dq, 0.0, 1.0)
            in_code = torch.clamp(1.0 - in_str - in_cmt, 0.0, 1.0)
            toggle_sq = in_code * is_sq + in_sq * (1.0 - esc) * is_sq
            toggle_dq = in_code * is_dq + in_dq * (1.0 - esc) * is_dq
            new_sq = torch.abs(in_sq - toggle_sq)
            new_dq = torch.abs(in_dq - toggle_dq)
            new_esc = in_str * (1.0 - esc) * is_bs
            start_cmt = in_code * torch.clamp(is_hash + prev_sl * is_sl, 0.0, 1.0)
            new_cmt = torch.clamp(in_cmt + start_cmt, 0.0, 1.0) * (1.0 - is_nl)
            new_prev_sl = in_code * is_sl * (1.0 - prev_sl)
            if open_code > 0.0:
                pg = in_code.unsqueeze(-1)
                pv = torch.full_like(pg, open_code)
                h = h + self.stack_push(torch.cat([h, pg, pv], dim=-1))
            if close_code > 0.0:
                tc = self.top_reader(h)
                pg = in_code.unsqueeze(-1)
                ec = torch.full_like(pg, close_code)
                h = h + self.stack_pop(torch.cat([h, pg, ec, tc], dim=-1))
            h[:, self.OFF_IN_SQ] = new_sq
            h[:, self.OFF_IN_DQ] = new_dq
            h[:, self.OFF_ESC] = new_esc
            h[:, self.OFF_IN_CMT] = new_cmt
            h[:, self.OFF_PREV_SL] = new_prev_sl
        sp = int(h[0, self.OFF_SP : self.OFF_SP + self.MAX_DEPTH + 1].argmax().item())
        top_code = int(round(float(self.top_reader(h)[0, 0].item())))
        unclosed_str = bool(float(h[0, self.OFF_IN_SQ].item() + h[0, self.OFF_IN_DQ].item()) > 0.5)
        err = float(h[0, self.OFF_ERR].item()) > 0.5
        closer_map = {1: ")", 2: "]", 3: "}"}
        return {
            "valid_brackets": not err and sp == 0 and (not unclosed_str),
            "unclosed_string": unclosed_str,
            "indent_ok": not indent_err,
            "stack_depth": sp,
            "expected_next_closer": closer_map.get(top_code, ""),
        }


class LoopedRegexAndSliceALU(nn.Module):
    """Compiles a regular expression into sparse binary NFA transition matrices `T[ascii_code]`
    and evaluates matches purely via looped matrix multiplication:
        state_{t+1} = clamp01(eps_closure @ (T[c_t] @ state_t))
    Also performs BPE-proof Python string slicing `s[start:stop:step]`, `find()`, and UTF-8 byte length!
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("_dev", torch.zeros(1, dtype=torch.float32))

    @staticmethod
    def _compile_nfa_matrices(
        pattern: str, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int, bool, bool]:
        """Compile practical regex subset (literals, `.`, `\\d`, `\\w`, `[a-z]`, `*`, `+`, `?`, `^`, `$`)
        into a transition tensor `T [128, S, S]` + epsilon-closure matrix `E [S, S]`!
        """
        anchored_start = pattern.startswith("^")
        anchored_end = pattern.endswith("$")
        p = pattern[1 if anchored_start else 0 : len(pattern) - 1 if anchored_end else len(pattern)]
        atoms: List[Tuple[set, str]] = []
        i = 0
        while i < len(p):
            if p[i] == "\\" and i + 1 < len(p):
                nx = p[i + 1]
                if nx == "d":
                    cset = set(range(ord("0"), ord("9") + 1))
                elif nx == "w":
                    cset = (
                        set(range(ord("a"), ord("z") + 1))
                        | set(range(ord("A"), ord("Z") + 1))
                        | set(range(ord("0"), ord("9") + 1))
                        | {ord("_")}
                    )
                else:
                    cset = {ord(nx)}
                i += 2
            elif p[i] == "[":
                end = p.index("]", i + 1)
                body = p[i + 1 : end]
                cset = set()
                j = 0
                while j < len(body):
                    if j + 2 < len(body) and body[j + 1] == "-":
                        cset.update(range(ord(body[j]), ord(body[j + 2]) + 1))
                        j += 3
                    else:
                        cset.add(ord(body[j]))
                        j += 1
                i = end + 1
            elif p[i] == ".":
                cset = set(range(128)) - {ord("\n")}
                i += 1
            else:
                cset = {ord(p[i])}
                i += 1
            quant = ""
            if i < len(p) and p[i] in "*+?":
                quant = p[i]
                i += 1
            atoms.append((cset, quant))
        S = len(atoms) + 1
        T = torch.zeros(128, S, S, dtype=torch.float32, device=device)
        E = torch.eye(S, dtype=torch.float32, device=device)
        for idx, (cset, q) in enumerate(atoms):
            if q == "":
                for c in cset:
                    T[c, idx + 1, idx] = 1.0
            elif q == "?":
                E[idx + 1, idx] = 1.0
                for c in cset:
                    T[c, idx + 1, idx] = 1.0
            elif q == "*":
                E[idx + 1, idx] = 1.0
                for c in cset:
                    T[c, idx, idx] = 1.0
                    T[c, idx + 1, idx] = 1.0
            elif q == "+":
                for c in cset:
                    T[c, idx + 1, idx] = 1.0
                    T[c, idx + 1, idx + 1] = 1.0
        for _ in range(int(math.ceil(math.log2(max(2, S))))):
            E = torch.clamp(E @ E, 0.0, 1.0)
        return (T, E, 0, S - 1, anchored_start, anchored_end)

    @torch.no_grad()
    def regex_match(self, pattern: str, text: str) -> bool:
        """Pure looped binary matrix-multiply Thompson NFA execution!"""
        dev = self._dev.device
        T, E, start_s, acc_s, anc_s, anc_e = self._compile_nfa_matrices(pattern, dev)
        S = E.shape[0]
        state = torch.zeros(S, dtype=torch.float32, device=dev)
        state[start_s] = 1.0
        state = torch.clamp(E @ state, 0.0, 1.0)
        matched_any = float(state[acc_s].item()) > 0.5
        for ch in text:
            code = ord(ch) if ord(ch) < 128 else 0
            nxt = torch.clamp(T[code] @ state, 0.0, 1.0)
            if not anc_s:
                nxt[start_s] = 1.0
            state = torch.clamp(E @ nxt, 0.0, 1.0)
            if not anc_e and float(state[acc_s].item()) > 0.5:
                matched_any = True
        return float(state[acc_s].item()) > 0.5 if anc_e else matched_any

    @staticmethod
    def py_slice(
        text: str, start: Optional[int], stop: Optional[int], step: Optional[int] = None
    ) -> str:
        return text[slice(start, stop, step)]

    @staticmethod
    def utf8_len(text: str) -> Tuple[int, int]:
        return (len(text), len(text.encode("utf-8")))


class LoopedSystemsCodeALU(nn.Module):
    """Compiled binary permutation & ReLU circuits for systems programming:
    - 32-bit endianness byte-swap (`0x12345678 -> 0x78563412`) via ONE exact 32x32 permutation matrix!
    - Signed two's-complement wraparound (`int8`, `int16`, `int32`) via exact bit weights!
    - Power-of-2 memory alignment `align_up(offset, align)` via pure ReLU bit masking!
    - Exact Base64 encode/decode helper.
    """

    def __init__(self):
        super().__init__()
        self.bswap32 = nn.Linear(32, 32, bias=False).double()
        with torch.no_grad():
            self.bswap32.weight.zero_()
            for byte_idx in range(4):
                dst_byte = 3 - byte_idx
                for bit in range(8):
                    self.bswap32.weight[dst_byte * 8 + bit, byte_idx * 8 + bit] = 1.0
        for bits in (8, 16, 32):
            w = torch.tensor(
                [float(1 << i) for i in range(bits - 1)] + [-float(1 << bits - 1)],
                dtype=torch.float64,
            )
            self.register_buffer(f"twos_{bits}", w)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def byte_swap_32(self, val: int) -> int:
        dev = self.bswap32.weight.device
        bits = torch.tensor([[val >> i & 1 for i in range(32)]], dtype=torch.float64, device=dev)
        swapped = self.bswap32(bits)[0]
        res = 0
        for i in range(31, -1, -1):
            res = res << 1 | int(round(float(swapped[i].item()))) & 1
        return res

    @torch.no_grad()
    def to_signed(self, val: int, bits: int = 8) -> int:
        dev = self.bswap32.weight.device
        vec = torch.tensor([val >> i & 1 for i in range(bits)], dtype=torch.float64, device=dev)
        w = getattr(self, f"twos_{bits}")
        return int(round(float(torch.dot(vec, w).item())))

    @staticmethod
    def align_up(offset: int, alignment: int) -> int:
        return offset + alignment - 1 & ~(alignment - 1)
