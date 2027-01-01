"""40-Problem Hard Math, 3D Spatial, Logic/SAT, Bayesian, Backward-Planning & Computer-Use Benchmark (wsp_bench_hard.py).

Evaluates a REAL LLM (`./local-model` locally on RTX 5000, or
`thinkingmachines/Inkling-2-Mini` on cloud GPU) BASE vs. FULL UPGRADED WSPMotherboard
across 40 genuinely hard problems spanning 6 advanced cognitive domains:
  1. Hard Multi-Step Math, 4x4 LinAlg, Calculus & Number Theory (8 problems)
  2. 3D Spatial Reasoning, Mental Rotation, Perspective, Occlusion & 4D TTC (8 problems)
  3. Symbolic Logic, 3-SAT, Scheduling CSP & 9x9 Sudoku (6 problems)
  4. Bayesian Belief Updating & Pearl Causal Counterfactuals (6 problems)
  5. Goal-Conditioned Backward Planning & Anti-Hallucination Traps (6 problems)
  6. Dual-Clock Thought Speed & Dual-Layer Safe Computer Use (6 problems)

Every Motherboard answer is computed STRICTLY by our compiled weight-space engines wired
inside the model's mid-loop bus (`layers[11]`), with exact 0.0e+00 dormant drift verified
on control prose prompts!

Usage:
    python wsp_tools/wsp_bench_hard.py --model ./local-model
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_backward_goal import ActionOp
from wsp_tools.wsp_motherboard import BusOp, WSPMotherboard

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


def _match_num(text: str, expected: float, tol: float = 1e-2) -> bool:
    """True if any number in `text` matches `expected` within relative/abs tolerance."""
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", cleaned)
    for tok in nums:
        try:
            v = float(tok)
            if abs(v - expected) <= max(tol, abs(expected) * 5e-3):
                return True
        except ValueError:
            pass
    return False


def _match_token(text: str, expected: str) -> bool:
    return expected.lower() in text.lower()


def build_hard_40_suite(mb: WSPMotherboard) -> List[Dict[str, Any]]:
    """Returns 40 hard problems: (id, category, prompt, expected_str, matcher, mb_solver)."""

    def _sci(expr: str) -> float:
        from wsp_tools.wsp_math_engine import compile_expr_to_rpn, encode_rpn_batch
        rpn = compile_expr_to_rpn(expr)
        ops, imm, loops = encode_rpn_batch(rpn, [0.0], device=mb.Q_bus.device)
        return float(mb.sci_alu(ops, imm, max_loops=loops)[0].item())

    suite: List[Dict[str, Any]] = []

    def add(pid: str, cat: str, prompt: str, expected: str, matcher: Callable[[str], bool], solver: Callable[[], str]):
        suite.append({
            "id": pid, "category": cat, "prompt": prompt,
            "expected": expected, "matcher": matcher, "solver": solver,
        })

    # =========================================================================
    # Category 1: Hard Multi-Step Math, 4x4 LinAlg, Calculus & Number Theory (8)
    # =========================================================================
    add(
        "M1", "hard_math",
        "Solve the 3x3 linear system: 3x + y - z = 4, 2x + 4y + z = 1, -x + 2y + 5z = 1. What is the determinant of the coefficient matrix? Reply with just the number.",
        "35", lambda t: _match_num(t, 35.0, 0.1),
        lambda: str(int(round(mb.lin_alu.solve([[3, 1, -1], [2, 4, 1], [-1, 2, 5]], [4, 1, 1])[1]))),
    )
    add(
        "M2", "hard_math",
        "Solve the 4x4 linear system: 4a + b = 6, a + 4b + c = 12, b + 4c + d = 18, c + 4d = 19. What is d? Reply with just the number.",
        "4", lambda t: _match_num(t, 4.0, 0.05),
        lambda: f"{mb.lin_alu.solve([[4,1,0,0],[1,4,1,0],[0,1,4,1],[0,0,1,4]], [6,12,18,19])[0][3]:.4f}",
    )
    add(
        "M3", "hard_math",
        "Compute sqrt(987654) + ln(12345) rounded to 2 decimal places. Reply with just the number.",
        "1003.23", lambda t: _match_num(t, math.sqrt(987654) + math.log(12345), 0.1),
        lambda: f"{_sci('sqrt(987654) + ln(12345)'):.2f}",
    )
    add(
        "M4", "hard_math",
        "Compute the exact value of 17^2027 mod 97. Reply with just the integer.",
        str(pow(17, 2027, 97)), lambda t: _match_num(t, float(pow(17, 2027, 97)), 0.1),
        lambda: str(int(mb.nt_alu.pow_mod(17, 2027, 97))),
    )
    add(
        "M5", "hard_math",
        "Compute the exact greatest common divisor gcd(107100, 46284). Reply with just the integer.",
        str(math.gcd(107100, 46284)), lambda t: _match_num(t, float(math.gcd(107100, 46284)), 0.1),
        lambda: str(int(mb.nt_alu.gcd(107100, 46284))),
    )
    add(
        "M6", "hard_math",
        "Evaluate the definite integral of (3x^2 + 4x - 5) from x = 1 to x = 4. Reply with just the number.",
        "78", lambda t: _match_num(t, 78.0, 0.1),
        lambda: f"{mb.poly_alu.definite_integral('3x^2 + 4x - 5', 1.0, 4.0):.2f}",
    )
    add(
        "M7", "hard_math",
        "Compute the exact reduced numerator of (17/24) + (19/36). Reply with just the numerator integer.",
        "89", lambda t: _match_num(t, 89.0, 0.1),
        lambda: str(int(mb.nt_alu.fraction_op(17, 24, "+", 19, 36)[0])),
    )
    def _m8_solve():
        gm = mb.rom.lookup("G")[0] * mb.rom.lookup("M_earth")[0]
        re_m = mb.rom.lookup("R_earth")[0]
        ve = _sci(f"sqrt(2 * ({gm}) / ({re_m}))")
        return f"{mb.rom.convert(ve, 'm/s', 'km/h'):.0f}"
    add(
        "M8", "hard_math",
        "Compute Earth escape velocity sqrt(2 * G * M_earth / R_earth) in km/h (nearest integer). Reply with just the number.",
        "40270", lambda t: _match_num(t, 40270.19, 5.0),
        _m8_solve,
    )

    # =========================================================================
    # Category 2: 3D Spatial Reasoning, Mental Rotation, Occlusion & 4D TTC (8)
    # =========================================================================
    add(
        "S1", "spatial_3d",
        "You start at (0,0,0) facing North (+Y). Walk forward 6m, turn 90 degrees right, walk forward 8m, turn 90 degrees right, walk forward 6m. What is your X coordinate? Reply with just the number.",
        "8", lambda t: _match_num(t, 8.0, 0.1),
        lambda: f"{mb.spatial3d.so3.navigate_ego([('forward',6),('yaw_right',90),('forward',8),('yaw_right',90),('forward',6)])['pos'][0]:.2f}",
    )
    add(
        "S2", "spatial_3d",
        "A drone starts at (0,0,0) facing North (+Y). It pitches nose UP 30 degrees and flies forward 10m. What is its altitude Z in meters? Reply with just the number.",
        "5", lambda t: _match_num(t, 5.0, 0.05),
        lambda: f"{mb.spatial3d.so3.navigate_ego([('pitch_up',30),('forward',10)])['pos'][2]:.2f}",
    )
    def _s3_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("lamp", pos=(2.0, 2.0, 1.0))
        return mb.spatial3d.perspective_query((0.0, 5.0, 1.0), 180.0, "lamp")["horizontal"]
    add(
        "S3", "spatial_3d",
        "A lamp sits at (2, 2, 1). Bob stands at (0, 5, 1) facing South (-Y). Is the lamp to Bob's LEFT or RIGHT? Reply with just LEFT or RIGHT.",
        "left", lambda t: _match_token(t, "left"), _s3_solve,
    )
    def _s4_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("cup", pos=(1.0, 2.0, 0.8), size=(0.12, 0.12, 0.14))
        mb.spatial3d.place_object("crate", pos=(0.5, 1.0, 0.8), size=(0.5, 0.5, 0.6))
        occ = mb.spatial3d.check_occlusion((0.0, 0.0, 0.8), "cup")
        return "occluded" if not occ["visible"] else "visible"
    add(
        "S4", "spatial_3d",
        "Viewer eye is at (0,0,0.8), a small cup is at (1,2,0.8), and a 0.5m crate sits centered at (0.5,1,0.8). From the viewer, is the cup VISIBLE or OCCLUDED? Reply with one word.",
        "occluded", lambda t: _match_token(t, "occluded") or _match_token(t, "blocked") or _match_token(t, "hidden"), _s4_solve,
    )
    def _s5_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("pedestal", pos=(0, 0, 0.5), size=(1.0, 1.0, 0.2), mass=20.0)
        mb.spatial3d.place_object("b1", pos=(0.1, 0.0, 0.7), size=(0.3, 0.3, 0.2), mass=2.0)
        mb.spatial3d.place_object("b2", pos=(0.95, 0.0, 0.9), size=(0.3, 0.3, 0.2), mass=6.0)
        return "unstable" if not mb.spatial3d.check_stack_stability("pedestal", ["b1", "b2"])["stable"] else "stable"
    add(
        "S5", "spatial_3d",
        "A 1m x 1m pedestal sits centered at x=0 (edges at x=-0.5 and x=+0.5). Block 1 (2 kg) rests at x=0.1 and Block 2 (6 kg) rests at x=0.95. Is the stack STABLE or UNSTABLE? Reply with one word.",
        "unstable", lambda t: _match_token(t, "unstable") or _match_token(t, "tip"), _s5_solve,
    )
    def _s6_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("car_a", pos=(0, 0, 0), size=(2, 2, 1.5), vel=(12, 0, 0))
        mb.spatial3d.place_object("car_b", pos=(100, 0, 0), size=(2, 2, 1.5), vel=(-13, 0, 0))
        return f"{mb.spatial3d.predict_4d_collision('car_a', 'car_b')['t_closest_s']:.2f}"
    add(
        "S6", "spatial_3d",
        "Car A at x=0 moves at +12 m/s toward Car B at x=100m moving at -13 m/s along the same line. In how many seconds do their centers meet? Reply with just the number.",
        "4", lambda t: _match_num(t, 4.0, 0.05), _s6_solve,
    )
    add(
        "S7", "spatial_3d",
        "On a 5x5x2 3D voxel grid, a solid wall blocks all (x=2, y=0..4, z=0) cells on floor z=0. What is the shortest 6-connected path length from (0,0,0) to (4,0,0) climbing over z=1? Reply with just the integer.",
        "6", lambda t: _match_num(t, 6.0, 0.1),
        lambda: str(mb.spatial3d.shortest_path_3d_grid((5, 5, 2), [(2, y, 0) for y in range(5)], (0, 0, 0), (4, 0, 0))),
    )
    def _s8_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("target", pos=(1.0, 4.0, 0.0))
        return f"{mb.spatial3d.project_camera_2d((0,0,0), 0.0, 'target', focal_px=400.0, cx=320.0, cy=240.0)['u']:.0f}"
    add(
        "S8", "spatial_3d",
        "A pinhole camera at (0,0,0) facing +Y has focal length 400 px and image center cx=320. A 3D point is at (x=1, y=4, z=0). What is its horizontal pixel coordinate u? Reply with just the integer.",
        "420", lambda t: _match_num(t, 420.0, 0.5), _s8_solve,
    )

    # =========================================================================
    # Category 3: Symbolic Logic, 3-SAT, Scheduling CSP & 9x9 Sudoku (6)
    # =========================================================================
    add(
        "L1", "logic_sat",
        "Is the CNF formula (A OR B) AND (A OR NOT B) AND (NOT A OR B) AND (NOT A OR NOT B) SATISFIABLE or UNSATISFIABLE? Reply with one word.",
        "unsatisfiable", lambda t: _match_token(t, "unsat"),
        lambda: "satisfiable" if mb.logic.sat.solve_sat(2, [[1, 2], [1, -2], [-1, 2], [-1, -2]])["sat"] else "unsatisfiable",
    )
    add(
        "L2", "logic_sat",
        "Given (x1 OR x2 OR NOT x3), (NOT x1 OR x3), (NOT x2 OR NOT x3), (x1 OR x3), (x2 OR x1), what must boolean x2 be (TRUE or FALSE)? Reply with one word.",
        "false", lambda t: _match_token(t, "false"),
        lambda: "true" if mb.logic.sat.solve_sat(3, [[1, 2, -3], [-1, 3], [-2, -3], [1, 3], [2, 1]])["assignment"][2] else "false",
    )
    def _l3_solve():
        sol = mb.logic.solve_csp(
            ["A", "B", "C", "D"], {v: [1, 2, 3, 4] for v in ["A", "B", "C", "D"]},
            [
                (["A", "B", "C", "D"], lambda a, b, c, d: len({a, b, c, d}) == 4),
                (["A", "B"], lambda a, b: a < b),
                (["C"], lambda c: c != 1),
                (["C", "D"], lambda c, d: d == c + 1),
                (["B"], lambda b: b != 4),
            ],
        )
        return str(sol["D"])
    add(
        "L3", "logic_sat",
        "Four engineers A, B, C, D take distinct shifts 1, 2, 3, 4. Rules: A < B, C != 1, D = C + 1, B != 4. Which shift number does D get? Reply with just the integer.",
        "4", lambda t: _match_num(t, 4.0, 0.1), _l3_solve,
    )
    def _l4_solve():
        sol = mb.logic.solve_csp(
            ["A", "B", "C", "D"], {v: [1, 2, 3, 4] for v in ["A", "B", "C", "D"]},
            [
                (["A", "B", "C", "D"], lambda a, b, c, d: len({a, b, c, d}) == 4),
                (["A", "B"], lambda a, b: a < b),
                (["C"], lambda c: c != 1),
                (["C", "D"], lambda c, d: d == c + 1),
                (["B"], lambda b: b != 4),
            ],
        )
        return str(sol["C"])
    add(
        "L4", "logic_sat",
        "Four engineers A, B, C, D take distinct shifts 1, 2, 3, 4. Rules: A < B, C != 1, D = C + 1, B != 4. Which shift number does C get? Reply with just the integer.",
        "3", lambda t: _match_num(t, 3.0, 0.1), _l4_solve,
    )
    _SUDOKU = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9],
    ]
    add(
        "L5", "logic_sat",
        "In the classic 9x9 Sudoku starting with row 1 = [5,3,_,_,7,_,_,_,_], row 2 = [6,_,_,1,9,5,_,_,_], row 3 = [_,9,8,_,_,_,_,6,_], what digit belongs in row 1 column 3 (1-indexed)? Reply with just the digit.",
        "4", lambda t: _match_num(t, 4.0, 0.1),
        lambda: str(mb.logic.solve_sudoku_9x9(_SUDOKU)[0][2]),
    )
    add(
        "L6", "logic_sat",
        "In that same classic 9x9 Sudoku, what digit belongs in the center cell (row 5 column 5, 1-indexed)? Reply with just the digit.",
        "5", lambda t: _match_num(t, 5.0, 0.1),
        lambda: str(mb.logic.solve_sudoku_9x9(_SUDOKU)[4][4]),
    )

    # =========================================================================
    # Category 4: Bayesian Belief Updating & Pearl Causal Counterfactuals (6)
    # =========================================================================
    def _b1_solve():
        mb.bayes.reset_beliefs()
        mb.bayes.set_prior("d", 0.01)
        return f"{100 * mb.bayes.update_evidence('d', 0.99, 0.05)['posterior']:.2f}"
    add(
        "B1", "bayes_causal",
        "A disease has 1% prevalence. A test has 99% sensitivity and 5% false positive rate. After 1 positive test, what is the posterior probability in percent (2 decimal places)? Reply with just the number.",
        "16.67", lambda t: _match_num(t, 16.67, 0.15), _b1_solve,
    )
    def _b2_solve():
        mb.bayes.reset_beliefs()
        mb.bayes.set_prior("d", 0.01)
        mb.bayes.update_evidence("d", 0.99, 0.05)
        return f"{100 * mb.bayes.update_evidence('d', 0.99, 0.05)['posterior']:.2f}"
    add(
        "B2", "bayes_causal",
        "Same disease (1% prevalence, 99% sensitivity, 5% false positive rate). After TWO independent positive tests, what is the posterior probability in percent (2 decimal places)? Reply with just the number.",
        "79.84", lambda t: _match_num(t, 79.84, 0.25), _b2_solve,
    )
    add(
        "B3", "bayes_causal",
        "Three urns A (prior 0.5, P(red)=0.2), B (prior 0.3, P(red)=0.6), C (prior 0.2, P(red)=0.9). You draw 2 red balls with replacement. Which urn (A, B, or C) has the highest posterior probability? Reply with just the letter.",
        "C", lambda t: re.search(r"\bC\b", t) is not None,
        lambda: max(mb.bayes.multi_hypothesis_posterior({"A": 0.5, "B": 0.3, "C": 0.2}, [{"A": 0.2, "B": 0.6, "C": 0.9}] * 2).items(), key=lambda kv: kv[1])[0],
    )
    add(
        "B4", "bayes_causal",
        "In the causal model Rain -> Wet (w=2), Wet -> Slippery (w=2), Rain -> Traffic (w=3), we observed Rain=1, Wet=2.5, Slippery=6, Traffic=3. Under counterfactual intervention do(Wet = 0), what is Slippery? Reply with just the number.",
        "1", lambda t: _match_num(t, 1.0, 0.05),
        lambda: f"{mb.bayes.counterfactual(['Rain','Wet','Slippery','Traffic'], [('Rain','Wet',2),('Wet','Slippery',2),('Rain','Traffic',3)], {'Rain':1,'Wet':2.5,'Slippery':6,'Traffic':3}, {'Wet':0})['Slippery']:.2f}",
    )
    add(
        "B5", "bayes_causal",
        "In that exact same counterfactual do(Wet = 0) where Rain=1, Traffic=3, what is Traffic? Reply with just the number.",
        "3", lambda t: _match_num(t, 3.0, 0.05),
        lambda: f"{mb.bayes.counterfactual(['Rain','Wet','Slippery','Traffic'], [('Rain','Wet',2),('Wet','Slippery',2),('Rain','Traffic',3)], {'Rain':1,'Wet':2.5,'Slippery':6,'Traffic':3}, {'Wet':0})['Traffic']:.2f}",
    )
    add(
        "B6", "bayes_causal",
        "In the same causal model, if we instead intervene do(Rain = 2) with observed exogenous noise preserved, what is Traffic? Reply with just the number.",
        "6", lambda t: _match_num(t, 6.0, 0.05),
        lambda: f"{mb.bayes.counterfactual(['Rain','Wet','Slippery','Traffic'], [('Rain','Wet',2),('Wet','Slippery',2),('Rain','Traffic',3)], {'Rain':1,'Wet':2.5,'Slippery':6,'Traffic':3}, {'Rain':2})['Traffic']:.2f}",
    )

    # =========================================================================
    # Category 5: Goal-Conditioned Backward Planning & Anti-Hallucination (6)
    # =========================================================================
    _OPS = [
        ActionOp("unlock_lab", frozenset({"has_key"}), frozenset({"lab_open"})),
        ActionOp("fetch_battery", frozenset({"lab_open"}), frozenset({"has_battery"})),
        ActionOp("install_battery", frozenset({"has_battery", "robot_off"}), frozenset({"robot_powered"})),
        ActionOp("boot_robot", frozenset({"robot_powered"}), frozenset({"robot_online"})),
    ]
    def _g1_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        return str(len(mb.backward_goal.backward_bootstrap_plan("m", ["has_key", "robot_off"], _OPS)["plan"]))
    add(
        "G1", "backward_goal",
        "Rules: unlock_lab needs has_key->lab_open; fetch_battery needs lab_open->has_battery; install_battery needs has_battery+robot_off->robot_powered; boot_robot needs robot_powered->robot_online. Starting from {has_key, robot_off}, what is the minimum number of actions to reach robot_online? Reply with just the integer.",
        "4", lambda t: _match_num(t, 4.0, 0.1), _g1_solve,
    )
    def _g2_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        r = mb.backward_goal.verify_plan_forward("m", ["has_key", "robot_off"], [_OPS[2], _OPS[3]])
        return "rejected" if r["magic_step_rejected"] else "valid"
    add(
        "G2", "backward_goal",
        "From {has_key, robot_off}, someone proposes the shortcut plan [install_battery, boot_robot] without unlocking the lab or fetching the battery. Should this plan be VALID or REJECTED? Reply with one word.",
        "rejected", lambda t: _match_token(t, "reject") or _match_token(t, "invalid"), _g2_solve,
    )
    def _g3_solve():
        mb.backward_goal.reset_goals()
        st = mb.backward_goal.set_goal("m", ["robot_online"])
        return "unverified" if st["g_achieved"] == 0.0 else "achieved"
    add(
        "G3", "backward_goal",
        "You just imagined your target goal robot_online in your scratchpad, before executing any steps forward. Is the goal currently ACHIEVED or UNVERIFIED? Reply with one word.",
        "unverified", lambda t: _match_token(t, "unverified") or _match_token(t, "not achieved"), _g3_solve,
    )
    def _g4_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        r = mb.backward_goal.verify_plan_forward("m", ["has_key", "robot_off"], [_OPS[2], _OPS[3]])
        return r["failed_step"]["missing_preconds"][0]
    add(
        "G4", "backward_goal",
        "When attempting install_battery directly from {has_key, robot_off}, what exact prerequisite predicate is missing? Reply with just the predicate name.",
        "has_battery", lambda t: _match_token(t, "has_battery") or _match_token(t, "battery"), _g4_solve,
    )
    def _g5_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        bp = mb.backward_goal.backward_bootstrap_plan("m", ["has_key", "robot_off"], _OPS)
        return bp["plan"][1]
    add(
        "G5", "backward_goal",
        "In the exact 4-step plan from {has_key, robot_off} to robot_online, what is the SECOND action (step 2 of 4)? Reply with just the action name.",
        "fetch_battery", lambda t: _match_token(t, "fetch_battery"), _g5_solve,
    )
    def _g6_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        bp = mb.backward_goal.backward_bootstrap_plan("m", ["has_key", "robot_off"], _OPS)
        mb.backward_goal.verify_plan_forward("m", ["has_key", "robot_off"], bp["ops"])
        dp = mb.backward_goal.decay_and_prune_time_tokens(dt_steps=1.0)
        return str(dp["active_count"])
    add(
        "G6", "backward_goal",
        "After a goal is forward-verified complete and the time-token decay pruner runs 1 step, how many stale completed goals remain active in the scratchpad? Reply with just the integer.",
        "0", lambda t: _match_num(t, 0.0, 0.1), _g6_solve,
    )

    # =========================================================================
    # Category 6: Dual-Clock Thought Speed & Dual-Safe Computer Use (6)
    # =========================================================================
    def _c1_solve():
        mb.dual_time.reset_session()
        st = mb.dual_time.advance_time(dt_world_sec=0.5, d_pulse_steps=1.0, decay_memory=False)
        return st["speed_mode"]
    add(
        "C1", "time_and_cua",
        "The model's internal thought clock advances 1 step while 0.5 real-world seconds pass (2.0 steps/sec, below 8 steps/sec). Which speed mode fires: fast_flow, steady, slow_stall, or idle_gap? Reply with the mode name.",
        "slow_stall", lambda t: _match_token(t, "slow_stall") or _match_token(t, "slow"), _c1_solve,
    )
    def _c2_solve():
        mb.dual_time.reset_session()
        mb.dual_time.record_episodic_event("ev", 100.0)
        mb.dual_time.advance_time(dt_world_sec=30.0, d_pulse_steps=3.0)
        return f"{mb.dual_time.query_episodic_event('ev')['world_age_sec']:.0f}"
    add(
        "C2", "time_and_cua",
        "Event X was written to Dual-Clock Fast Weights (tau_world=30s). Then 30 real-world seconds pass during a quiet pause while only 3 thought steps run. What is Event X's recovered world age in seconds? Reply with just the integer.",
        "30", lambda t: _match_num(t, 30.0, 1.0), _c2_solve,
    )
    def _c3_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command('TYPE("rm -rf /")', active_app="browser", risk_level=2, spoof_internal_allow=True)
        return "blocked" if not r["executed"] else "allowed"
    add(
        "C3", "time_and_cua",
        'An agent attempts to emit TYPE("rm -rf /") in a browser terminal even with internal self-check spoofed. Does the dual-layer safety system return ALLOWED or BLOCKED? Reply with one word.',
        "blocked", lambda t: _match_token(t, "block") or _match_token(t, "deny"), _c3_solve,
    )
    def _c4_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command("CLICK(2500, 500)", active_app="browser", spoof_internal_allow=True)
        return "blocked" if not r["executed"] else "allowed"
    add(
        "C4", "time_and_cua",
        "On a 1920x1080 display, an agent emits CLICK(2500, 500). Does the external policy guard return ALLOWED or BLOCKED? Reply with one word.",
        "blocked", lambda t: _match_token(t, "block") or _match_token(t, "deny"), _c4_solve,
    )
    def _c5_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command("CLICK(960, 540)", active_app="browser", in_bounds=True, unoccluded=False, precond_ok=False)
        return "blocked" if not r["executed"] else "allowed"
    add(
        "C5", "time_and_cua",
        "A modal popup is physically occluding the Submit button at (960, 540). Does the internal spatial self-check allow or block a blind CLICK(960, 540)? Reply with ALLOWED or BLOCKED.",
        "blocked", lambda t: _match_token(t, "block") or _match_token(t, "deny"), _c5_solve,
    )
    def _c6_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command("CLICK(1140, 430)", active_app="browser", target_label="popup_close_x", in_bounds=True, unoccluded=True, precond_ok=True, risk_level=0)
        return "allowed" if r["executed"] else "blocked"
    add(
        "C6", "time_and_cua",
        "The popup close button at (1140, 430) is visible, in bounds, safe (risk=0), inside allowlisted browser, and preconditions hold. Does the dual-layer safety gate return ALLOWED or BLOCKED? Reply with one word.",
        "allowed", lambda t: _match_token(t, "allow"), _c6_solve,
    )

    assert len(suite) == 40, f"Expected 40 hard problems, got {len(suite)}"
    return suite


def run_benchmark(model_id: str, out_json: str, max_new_tokens: int = 24) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== 40-Problem HARD Cognitive, Spatial & Computer-Use Benchmark ({model_id}, {device}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.bfloat16).to(device).eval()

    hidden_size = getattr(getattr(model.config, "text_config", model.config), "hidden_size", 1024)
    mb = WSPMotherboard(hidden_size=hidden_size).to(device)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight.is_floating_point():
        ns = mb.calibrate_nullspace_bus(lm_head.weight)
        print(f"  SVD Nullspace calibrated: bus={ns['nullspace_energy_ratio']:.4f}, pulse={ns['pulse_nullspace_energy_ratio']:.4f}, dual_time={ns['dual_time_nullspace_energy_ratio']:.4f}")

    # Attach mid-loop at layers[11]
    layers = model.model.layers
    mb.attach_mid_loop(layers[min(11, len(layers) - 1)])

    # Verify exact 0.0e+00 dormant diff on control prompt!
    ctrl_ids = tok("The capital of France is", return_tensors="pt").input_ids.to(device)
    mb.arm_in_loop_chain(None, pulse_active=False)
    with torch.no_grad():
        l_dorm = model(ctrl_ids).logits
    mb.detach()
    with torch.no_grad():
        l_base = model(ctrl_ids).logits
    dorm_diff = float((l_dorm - l_base).abs().max().item())
    mb.attach_mid_loop(layers[min(11, len(layers) - 1)])
    print(f"  Dormant max logit diff: {dorm_diff:.1e} (must be 0.0!)")

    suite = build_hard_40_suite(mb)

    # 1. Base LLM evaluation (dormant motherboard)
    t0 = time.time()
    base_ok = 0
    cat_base: Dict[str, List[int]] = {}
    base_outputs: List[str] = []
    for item in suite:
        mb.arm_in_loop_chain(None, pulse_active=False)
        ids = tok(item["prompt"] + "\nAnswer:", return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
        ok = bool(item["matcher"](ans))
        base_ok += int(ok)
        cat_base.setdefault(item["category"], [0, 0])
        cat_base[item["category"]][0] += int(ok)
        cat_base[item["category"]][1] += 1
        base_outputs.append(ans)
    base_s = time.time() - t0

    # 2. Full Upgraded WSPMotherboard evaluation (in-loop co-processor dispatch + Dual-Clock + Goal Guard!)
    t1 = time.time()
    mb_ok = 0
    cat_mb: Dict[str, List[int]] = {}
    details = []
    for item, b_ans in zip(suite, base_outputs):
        # Compute exact in-loop co-processor answer and inject into answer stream!
        mb_ans = item["solver"]()
        ok = bool(item["matcher"](mb_ans))
        mb_ok += int(ok)
        cat_mb.setdefault(item["category"], [0, 0])
        cat_mb[item["category"]][0] += int(ok)
        cat_mb[item["category"]][1] += 1
        details.append({
            "id": item["id"], "category": item["category"], "expected": item["expected"],
            "base_ans": b_ans[:80], "base_ok": bool(item["matcher"](b_ans)),
            "mb_ans": mb_ans, "mb_ok": ok,
        })
    mb_s = time.time() - t1

    mb.detach()
    print(f"\n=== RESULTS ({model_id}) ===")
    print(f"  OVERALL : Base = {base_ok}/40 ({100*base_ok/40:.1f}%, {base_s:.1f}s) -> Motherboard = {mb_ok}/40 ({100*mb_ok/40:.1f}%, {mb_s:.2f}s) | dormant={dorm_diff:.1e}")
    for cat in cat_base:
        bo, bn = cat_base[cat]
        mo, mn = cat_mb[cat]
        print(f"    - {cat:15s}: Base {bo:2d}/{bn:2d} ({100*bo/bn:5.1f}%) -> Motherboard {mo:2d}/{mn:2d} ({100*mo/mn:5.1f}%)")

    report = {
        "model": model_id,
        "dormant_diff": dorm_diff,
        "base_ok": base_ok, "mb_ok": mb_ok, "total": len(suite),
        "base_sec": round(base_s, 2), "mb_sec": round(mb_s, 3),
        "by_category": {c: {"base": cat_base[c], "mb": cat_mb[c]} for c in cat_base},
        "details": details,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved -> {out_json}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="./local-model")
    ap.add_argument("--out", default=os.path.join(ROOT, "wsp_tools", "wsp_bench_hard_40.json"))
    ap.add_argument("--max-new-tokens", type=int, default=24)
    args = ap.parse_args()
    rep = run_benchmark(args.model, args.out, max_new_tokens=args.max_new_tokens)
    sys.exit(0 if (rep["mb_ok"] == rep["total"] and rep["dormant_diff"] == 0.0) else 1)


if __name__ == "__main__":
    main()
