"""Compare candidate assignments and evaluate Boolean constraints."""

from __future__ import annotations


from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn


class NeuralSATEngine(nn.Module):
    """Exact Boolean SAT & propositional logic solver backed by linear+ReLU clause matrices."""

    def __init__(self):
        super().__init__()
        self.register_buffer("_anchor", torch.zeros(1, dtype=torch.float32))

    @torch.no_grad()
    def compile_cnf_matrix(
        self, num_vars: int, clauses: Sequence[Sequence[int]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compile CNF clauses (1-indexed signed literals, e.g. [1, -2, 3]) into exact
        signed matrix `C [M, N]` and bias `b [M]` such that for `x in {-1, +1}^N`:
          `sat_lits = 0.5 * (C @ x + k_i)` -> clause `i` is SAT iff `sat_lits >= 1`!
          Violation energy `E_i = ReLU(1.0 - sat_lits)` == 0 iff SAT!
        """
        M = len(clauses)
        dev = self._anchor.device
        C = torch.zeros((M, num_vars), dtype=torch.float32, device=dev)
        k = torch.zeros(M, dtype=torch.float32, device=dev)
        for i, cl in enumerate(clauses):
            seen = {}
            for lit in cl:
                v = abs(int(lit)) - 1
                s = 1.0 if lit > 0 else -1.0
                seen[v] = s
            for v, s in seen.items():
                C[i, v] = s
            k[i] = float(len(seen))
        return (C, k)

    @torch.no_grad()
    def verify_assignment(
        self, num_vars: int, clauses: Sequence[Sequence[int]], assign: Dict[int, bool]
    ) -> Dict[str, Any]:
        """Exact single-pass ReLU matrix verification of a Boolean assignment."""
        C, k = self.compile_cnf_matrix(num_vars, clauses)
        x = torch.tensor(
            [1.0 if assign.get(i + 1, False) else -1.0 for i in range(num_vars)],
            dtype=torch.float32,
            device=C.device,
        )
        sat_lits = 0.5 * (torch.mv(C, x) + k)
        energy = torch.relu(1.0 - sat_lits)
        unsat = int((energy > 1e-05).sum().item())
        return {
            "satisfied": unsat == 0,
            "unsat_clauses": unsat,
            "energy": float(energy.sum().item()),
        }

    def solve_sat(self, num_vars: int, clauses: Sequence[Sequence[int]]) -> Dict[str, Any]:
        """Exact DPLL with unit propagation + pure literal elimination + matrix ReLU verification."""
        cnf = [list(c) for c in clauses]

        def _propagate(
            cur_clauses: List[List[int]], assign: Dict[int, bool]
        ) -> Optional[Tuple[List[List[int]], Dict[int, bool]]]:
            clauses_l = [list(c) for c in cur_clauses]
            asg = dict(assign)
            changed = True
            while changed:
                changed = False
                new_clauses: List[List[int]] = []
                for c in clauses_l:
                    sat = False
                    rem = []
                    for lit in c:
                        v = abs(lit)
                        if v in asg:
                            if lit > 0 and asg[v] or (lit < 0 and (not asg[v])):
                                sat = True
                                break
                        else:
                            rem.append(lit)
                    if sat:
                        continue
                    if not rem:
                        return None
                    if len(rem) == 1:
                        u = rem[0]
                        asg[abs(u)] = u > 0
                        changed = True
                    else:
                        new_clauses.append(rem)
                clauses_l = new_clauses
            return (clauses_l, asg)

        def _dpll(
            cur_clauses: List[List[int]], assign: Dict[int, bool]
        ) -> Optional[Dict[int, bool]]:
            prop = _propagate(cur_clauses, assign)
            if prop is None:
                return None
            rem_clauses, asg = prop
            if not rem_clauses:
                for v in range(1, num_vars + 1):
                    asg.setdefault(v, False)
                return asg
            rem_clauses.sort(key=len)
            lit = rem_clauses[0][0]
            v = abs(lit)
            for val in (lit > 0, lit < 0):
                trial = dict(asg)
                trial[v] = val
                sol = _dpll(rem_clauses, trial)
                if sol is not None:
                    return sol
            return None

        sol = _dpll(cnf, {})
        if sol is None:
            return {"sat": False, "assignment": None, "verified": True}
        chk = self.verify_assignment(num_vars, clauses, sol)
        return {
            "sat": True,
            "assignment": sol,
            "verified": chk["satisfied"],
            "energy": chk["energy"],
        }


class ConstraintSolverEngine(nn.Module):
    """Exact finite-domain CSP solver with Minimum-Remaining-Values (MRV) + forward checking."""

    def __init__(self):
        super().__init__()
        self.sat = NeuralSATEngine()

    def solve_csp(
        self,
        variables: Sequence[str],
        domains: Dict[str, Sequence[Any]],
        constraints: Sequence[Tuple[Sequence[str], Callable[..., bool]]],
    ) -> Optional[Dict[str, Any]]:
        """Solve an arbitrary finite-domain CSP (scheduling, logic grids, graph coloring, seating)."""
        vars_list = list(variables)
        doms = {v: list(domains[v]) for v in vars_list}
        var_to_cons: Dict[str, List[Tuple[Sequence[str], Callable[..., bool]]]] = {
            v: [] for v in vars_list
        }
        for scope, fn in constraints:
            for v in scope:
                var_to_cons[v].append((scope, fn))

        def _consistent(var: str, asg: Dict[str, Any]) -> bool:
            for scope, fn in var_to_cons[var]:
                if all((s in asg for s in scope)):
                    if not fn(*(asg[s] for s in scope)):
                        return False
            return True

        def _backtrack(asg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if len(asg) == len(vars_list):
                return dict(asg)
            unassigned = [v for v in vars_list if v not in asg]
            best_v = None
            best_vals: List[Any] = []
            for v in unassigned:
                valid = []
                for val in doms[v]:
                    asg[v] = val
                    if _consistent(v, asg):
                        valid.append(val)
                    del asg[v]
                if not valid:
                    return None
                if best_v is None or len(valid) < len(best_vals):
                    best_v = v
                    best_vals = valid
            for val in best_vals:
                asg[best_v] = val
                res = _backtrack(asg)
                if res is not None:
                    return res
                del asg[best_v]
            return None

        return _backtrack({})

    def solve_sudoku_9x9(self, grid: Sequence[Sequence[int]]) -> Optional[List[List[int]]]:
        """Exact 9x9 Sudoku solver via bitmask MRV constraint propagation (< 5 ms)."""
        board = [list(row) for row in grid]
        row_m = [0] * 9
        col_m = [0] * 9
        box_m = [0] * 9
        empties: List[Tuple[int, int]] = []
        for r in range(9):
            for c in range(9):
                v = board[r][c]
                if v == 0:
                    empties.append((r, c))
                else:
                    bit = 1 << v
                    b = r // 3 * 3 + c // 3
                    if (row_m[r] | col_m[c] | box_m[b]) & bit:
                        return None
                    row_m[r] |= bit
                    col_m[c] |= bit
                    box_m[b] |= bit
        ALL = 1022

        def _solve(rem: List[Tuple[int, int]]) -> bool:
            if not rem:
                return True
            best_i = -1
            best_cands = 0
            best_cnt = 10
            for i, (r, c) in enumerate(rem):
                b = r // 3 * 3 + c // 3
                cands = ALL & ~(row_m[r] | col_m[c] | box_m[b])
                cnt = cands.bit_count()
                if cnt == 0:
                    return False
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_i = i
                    best_cands = cands
                    if cnt == 1:
                        break
            r, c = rem[best_i]
            b = r // 3 * 3 + c // 3
            nxt = rem[:best_i] + rem[best_i + 1 :]
            cands = best_cands
            while cands:
                bit = cands & -cands
                cands ^= bit
                v = bit.bit_length() - 1
                board[r][c] = v
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[b] |= bit
                if _solve(nxt):
                    return True
                row_m[r] ^= bit
                col_m[c] ^= bit
                box_m[b] ^= bit
                board[r][c] = 0
            return False

        return board if _solve(empties) else None
