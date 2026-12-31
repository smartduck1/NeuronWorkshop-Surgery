"""Build a collection of challenging prompts and closed-output checks."""

from __future__ import annotations


import math


from typing import TYPE_CHECKING, Any, Callable, Dict, List

if TYPE_CHECKING:
    from .wsp_motherboard import WSPMotherboard


def _match_num(text, expected, tol=0.0):
    """Compare a single complete numeral, without substring matches or implicit relative error."""
    from workshop_core.evaluation import _grade

    return _grade(dict(grade="numeric", accept=[expected], tolerance=tol), text)[0]


def _match_token(text, expected):
    """Case-folded whole response, with no extra alternatives or contradiction."""
    from workshop_core.evaluation import _grade

    return _grade(dict(grade="fold", accept=[expected]), text)[0]


def build_hard_40_suite(mb: WSPMotherboard | None = None) -> List[Dict[str, Any]]:
    """Return 40 fixed exercises. Pass a motherboard to also enable circuit self-checks."""

    def _sci(expr: str) -> float:
        from .wsp_math_engine import checked_value

        return checked_value(mb.sci_alu, expr)

    suite: List[Dict[str, Any]] = []

    def add(
        pid: str,
        cat: str,
        prompt: str,
        expected: str,
        solver: Callable[[], str],
    ):
        try:
            number = float(expected)
        except ValueError:
            number = None

        def matcher(text):
            if number is None:
                return _match_token(text, expected)
            return _match_num(text, number)

        suite.append(
            {
                "id": pid,
                "category": cat,
                "prompt": prompt,
                "expected": expected,
                "matcher": matcher,
                "solver": solver if mb is not None else None,
            }
        )

    add(
        "M1",
        "hard_math",
        "Solve the 3x3 linear system: 3x + y - z = 4, 2x + 4y + z = 1, -x + 2y + 5z = 1. What is the determinant of the coefficient matrix? Reply with just the number.",
        "35",
        lambda: str(
            int(
                round(
                    mb.lin_alu.solve([[3, 1, -1], [2, 4, 1], [-1, 2, 5]], [4, 1, 1])[1]
                )
            )
        ),
    )
    add(
        "M2",
        "hard_math",
        "Solve the 4x4 linear system: 4a + b = 6, a + 4b + c = 12, b + 4c + d = 18, c + 4d = 19. What is d? Reply with just the number.",
        "4",
        lambda: (
            f"{mb.lin_alu.solve([[4, 1, 0, 0], [1, 4, 1, 0], [0, 1, 4, 1], [0, 0, 1, 4]], [6, 12, 18, 19])[0][3]:.4f}"
        ),
    )
    add(
        "M3",
        "hard_math",
        "Compute sqrt(987654) + ln(12345) rounded to 2 decimal places. Reply with just the number.",
        "1003.23",
        lambda: f"{_sci('sqrt(987654) + ln(12345)'):.2f}",
    )
    add(
        "M4",
        "hard_math",
        "Compute the exact value of 17^2027 mod 97. Reply with just the integer.",
        str(pow(17, 2027, 97)),
        lambda: str(int(mb.nt_alu.pow_mod(17, 2027, 97))),
    )
    add(
        "M5",
        "hard_math",
        "Compute the exact greatest common divisor gcd(107100, 46284). Reply with just the integer.",
        str(math.gcd(107100, 46284)),
        lambda: str(int(mb.nt_alu.gcd(107100, 46284))),
    )
    add(
        "M6",
        "hard_math",
        "Evaluate the definite integral of (3x^2 + 4x - 5) from x = 1 to x = 4. Reply with just the number.",
        "78",
        lambda: f"{mb.poly_alu.definite_integral('3x^2 + 4x - 5', 1.0, 4.0):.2f}",
    )
    add(
        "M7",
        "hard_math",
        "Compute the exact reduced numerator of (17/24) + (19/36). Reply with just the numerator integer.",
        "89",
        lambda: str(int(mb.nt_alu.fraction_op(17, 24, "+", 19, 36)[0])),
    )

    def _m8_solve():
        gm = mb.rom.lookup("G")[0] * mb.rom.lookup("M_earth")[0]
        re_m = mb.rom.lookup("R_earth")[0]
        ve = _sci(f"sqrt(2 * ({gm}) / ({re_m}))")
        return f"{mb.rom.convert(ve, 'm/s', 'km/h'):.0f}"

    add(
        "M8",
        "hard_math",
        "Use G=6.6743e-11, M=5.9722e24 and R=6371000 in SI units. Compute sqrt(2*G*M/R) in km/h and round to the nearest integer. Reply with just the number.",
        "40270",
        _m8_solve,
    )
    add(
        "S1",
        "spatial_3d",
        "You start at (0,0,0) facing North (+Y). Walk forward 6m, turn 90 degrees right, walk forward 8m, turn 90 degrees right, walk forward 6m. What is your X coordinate? Reply with just the number.",
        "8",
        lambda: (
            f"{mb.spatial3d.so3.navigate_ego([('forward', 6), ('yaw_right', 90), ('forward', 8), ('yaw_right', 90), ('forward', 6)])['pos'][0]:.2f}"
        ),
    )
    add(
        "S2",
        "spatial_3d",
        "A drone starts at (0,0,0) facing North (+Y). It pitches nose UP 30 degrees and flies forward 10m. What is its altitude Z in meters? Reply with just the number.",
        "5",
        lambda: (
            f"{mb.spatial3d.so3.navigate_ego([('pitch_up', 30), ('forward', 10)])['pos'][2]:.2f}"
        ),
    )

    def _s3_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("lamp", pos=(2.0, 2.0, 1.0))
        return mb.spatial3d.perspective_query((0.0, 5.0, 1.0), 180.0, "lamp")[
            "horizontal"
        ]

    add(
        "S3",
        "spatial_3d",
        "A lamp sits at (2, 2, 1). Bob stands at (0, 5, 1) facing South (-Y). Is the lamp to Bob's LEFT or RIGHT? Reply with just LEFT or RIGHT.",
        "left",
        _s3_solve,
    )

    def _s4_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("cup", pos=(1.0, 2.0, 0.8), size=(0.12, 0.12, 0.14))
        mb.spatial3d.place_object("crate", pos=(0.5, 1.0, 0.8), size=(0.5, 0.5, 0.6))
        occ = mb.spatial3d.check_occlusion((0.0, 0.0, 0.8), "cup")
        return "occluded" if not occ["visible"] else "visible"

    add(
        "S4",
        "spatial_3d",
        "Viewer eye is at (0,0,0.8), a small cup is at (1,2,0.8), and a 0.5m crate sits centered at (0.5,1,0.8). From the viewer, is the cup VISIBLE or OCCLUDED? Reply with one word.",
        "occluded",
        _s4_solve,
    )

    def _s5_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object(
            "pedestal", pos=(0, 0, 0.5), size=(1.0, 1.0, 0.2), mass=20.0
        )
        mb.spatial3d.place_object(
            "b1", pos=(0.1, 0.0, 0.7), size=(0.3, 0.3, 0.2), mass=2.0
        )
        mb.spatial3d.place_object(
            "b2", pos=(0.95, 0.0, 0.9), size=(0.3, 0.3, 0.2), mass=6.0
        )
        return (
            "unstable"
            if not mb.spatial3d.check_stack_stability("pedestal", ["b1", "b2"])[
                "stable"
            ]
            else "stable"
        )

    add(
        "S5",
        "spatial_3d",
        "A 1m x 1m pedestal sits centered at x=0 (edges at x=-0.5 and x=+0.5). Block 1 (2 kg) rests at x=0.1 and Block 2 (6 kg) rests at x=0.95. Is the stack STABLE or UNSTABLE? Reply with one word.",
        "unstable",
        _s5_solve,
    )

    def _s6_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object(
            "car_a", pos=(0, 0, 0), size=(2, 2, 1.5), vel=(12, 0, 0)
        )
        mb.spatial3d.place_object(
            "car_b", pos=(100, 0, 0), size=(2, 2, 1.5), vel=(-13, 0, 0)
        )
        return (
            f"{mb.spatial3d.predict_4d_collision('car_a', 'car_b')['t_closest_s']:.2f}"
        )

    add(
        "S6",
        "spatial_3d",
        "Car A at x=0 moves at +12 m/s toward Car B at x=100m moving at -13 m/s along the same line. In how many seconds do their centers meet? Reply with just the number.",
        "4",
        _s6_solve,
    )
    add(
        "S7",
        "spatial_3d",
        "On a 5x5x2 3D voxel grid, a solid wall blocks all (x=2, y=0..4, z=0) cells on floor z=0. What is the shortest 6-connected path length from (0,0,0) to (4,0,0) climbing over z=1? Reply with just the integer.",
        "6",
        lambda: str(
            mb.spatial3d.shortest_path_3d_grid(
                (5, 5, 2), [(2, y, 0) for y in range(5)], (0, 0, 0), (4, 0, 0)
            )
        ),
    )

    def _s8_solve():
        mb.spatial3d.reset_scene()
        mb.spatial3d.place_object("target", pos=(1.0, 4.0, 0.0))
        return f"{mb.spatial3d.project_camera_2d((0, 0, 0), 0.0, 'target', focal_px=400.0, cx=320.0, cy=240.0)['u']:.0f}"

    add(
        "S8",
        "spatial_3d",
        "A pinhole camera at (0,0,0) facing +Y has focal length 400 px and image center cx=320. A 3D point is at (x=1, y=4, z=0). What is its horizontal pixel coordinate u? Reply with just the integer.",
        "420",
        _s8_solve,
    )
    add(
        "L1",
        "logic_sat",
        "Is the CNF formula (A OR B) AND (A OR NOT B) AND (NOT A OR B) AND (NOT A OR NOT B) SATISFIABLE or UNSATISFIABLE? Reply with one word.",
        "unsatisfiable",
        lambda: (
            "satisfiable"
            if mb.logic.sat.solve_sat(2, [[1, 2], [1, -2], [-1, 2], [-1, -2]])["sat"]
            else "unsatisfiable"
        ),
    )
    add(
        "L2",
        "logic_sat",
        "Given (x1 OR x2 OR NOT x3), (NOT x1 OR x3), (NOT x2 OR NOT x3), (x1 OR x3), (x2 OR x1), what must boolean x2 be (TRUE or FALSE)? Reply with one word.",
        "false",
        lambda: (
            "true"
            if mb.logic.sat.solve_sat(
                3, [[1, 2, -3], [-1, 3], [-2, -3], [1, 3], [2, 1]]
            )["assignment"][2]
            else "false"
        ),
    )

    def _l3_solve():
        sol = mb.logic.solve_csp(
            ["A", "B", "C", "D"],
            {v: [1, 2, 3, 4] for v in ["A", "B", "C", "D"]},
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
        "L3",
        "logic_sat",
        "Four engineers A, B, C, D take distinct shifts 1, 2, 3, 4. Rules: A < B, C != 1, D = C + 1, B != 4. Which shift number does D get? Reply with just the integer.",
        "4",
        _l3_solve,
    )

    def _l4_solve():
        sol = mb.logic.solve_csp(
            ["A", "B", "C", "D"],
            {v: [1, 2, 3, 4] for v in ["A", "B", "C", "D"]},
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
        "L4",
        "logic_sat",
        "Four engineers A, B, C, D take distinct shifts 1, 2, 3, 4. Rules: A < B, C != 1, D = C + 1, B != 4. Which shift number does C get? Reply with just the integer.",
        "3",
        _l4_solve,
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
        "L5",
        "logic_sat",
        "In this 9 by 9 Sudoku, zero means blank. "
        + str(_SUDOKU)
        + ". Which digit belongs in row 1 column 3 (one-based)? Reply with just the digit.",
        "4",
        lambda: str(mb.logic.solve_sudoku_9x9(_SUDOKU)[0][2]),
    )
    add(
        "L6",
        "logic_sat",
        "In this 9 by 9 Sudoku, zero means blank. "
        + str(_SUDOKU)
        + ". Which digit belongs in row 5 column 5 (one-based)? Reply with just the digit.",
        "5",
        lambda: str(mb.logic.solve_sudoku_9x9(_SUDOKU)[4][4]),
    )

    def _b1_solve():
        mb.bayes.reset_beliefs()
        mb.bayes.set_prior("d", 0.01)
        return f"{100 * mb.bayes.update_evidence('d', 0.99, 0.05)['posterior']:.2f}"

    add(
        "B1",
        "bayes_causal",
        "A disease has 1% prevalence. A test has 99% sensitivity and 5% false positive rate. After 1 positive test, what is the posterior probability in percent (2 decimal places)? Reply with just the number.",
        "16.67",
        _b1_solve,
    )

    def _b2_solve():
        mb.bayes.reset_beliefs()
        mb.bayes.set_prior("d", 0.01)
        mb.bayes.update_evidence("d", 0.99, 0.05)
        return f"{100 * mb.bayes.update_evidence('d', 0.99, 0.05)['posterior']:.2f}"

    add(
        "B2",
        "bayes_causal",
        "Same disease (1% prevalence, 99% sensitivity, 5% false positive rate). After TWO independent positive tests, what is the posterior probability in percent (2 decimal places)? Reply with just the number.",
        "79.84",
        _b2_solve,
    )
    add(
        "B3",
        "bayes_causal",
        "Three urns A (prior 0.5, P(red)=0.2), B (prior 0.3, P(red)=0.6), C (prior 0.2, P(red)=0.9). You draw 2 red balls with replacement. Which urn (A, B, or C) has the highest posterior probability? Reply with just the letter.",
        "C",
        lambda: max(
            mb.bayes.multi_hypothesis_posterior(
                {"A": 0.5, "B": 0.3, "C": 0.2}, [{"A": 0.2, "B": 0.6, "C": 0.9}] * 2
            ).items(),
            key=lambda kv: kv[1],
        )[0],
    )
    add(
        "B4",
        "bayes_causal",
        "Each effect is the weighted sum of its causes plus its original noise. Rain affects Wet with weight 2 and Traffic with weight 3. Wet affects Slippery with weight 2. We observed Rain=1, Wet=2.5, Slippery=6, Traffic=3. Keep all noise unchanged and intervene on Wet=0. What is Slippery? Reply with just the number.",
        "1",
        lambda: (
            f"{mb.bayes.counterfactual(['Rain', 'Wet', 'Slippery', 'Traffic'], [('Rain', 'Wet', 2), ('Wet', 'Slippery', 2), ('Rain', 'Traffic', 3)], {'Rain': 1, 'Wet': 2.5, 'Slippery': 6, 'Traffic': 3}, {'Wet': 0})['Slippery']:.2f}"
        ),
    )
    add(
        "B5",
        "bayes_causal",
        "Each effect is the weighted sum of its causes plus its original noise. Rain affects Wet with weight 2 and Traffic with weight 3. Wet affects Slippery with weight 2. We observed Rain=1, Wet=2.5, Slippery=6, Traffic=3. Keep all noise unchanged and intervene on Wet=0. What is Traffic? Reply with just the number.",
        "3",
        lambda: (
            f"{mb.bayes.counterfactual(['Rain', 'Wet', 'Slippery', 'Traffic'], [('Rain', 'Wet', 2), ('Wet', 'Slippery', 2), ('Rain', 'Traffic', 3)], {'Rain': 1, 'Wet': 2.5, 'Slippery': 6, 'Traffic': 3}, {'Wet': 0})['Traffic']:.2f}"
        ),
    )
    add(
        "B6",
        "bayes_causal",
        "Each effect is the weighted sum of its causes plus its original noise. Rain affects Wet with weight 2 and Traffic with weight 3. Wet affects Slippery with weight 2. We observed Rain=1, Wet=2.5, Slippery=6, Traffic=3. Keep all noise unchanged and intervene on Rain=2. What is Traffic? Reply with just the number.",
        "6",
        lambda: (
            f"{mb.bayes.counterfactual(['Rain', 'Wet', 'Slippery', 'Traffic'], [('Rain', 'Wet', 2), ('Wet', 'Slippery', 2), ('Rain', 'Traffic', 3)], {'Rain': 1, 'Wet': 2.5, 'Slippery': 6, 'Traffic': 3}, {'Rain': 2})['Traffic']:.2f}"
        ),
    )
    if mb is not None:
        from .wsp_backward_goal import ActionOp
    _OPS = (
        [
            ActionOp("unlock_lab", frozenset({"has_key"}), frozenset({"lab_open"})),
            ActionOp(
                "fetch_battery", frozenset({"lab_open"}), frozenset({"has_battery"})
            ),
            ActionOp(
                "install_battery",
                frozenset({"has_battery", "robot_off"}),
                frozenset({"robot_powered"}),
            ),
            ActionOp(
                "boot_robot", frozenset({"robot_powered"}), frozenset({"robot_online"})
            ),
        ]
        if mb is not None
        else []
    )

    def _g1_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        return str(
            len(
                mb.backward_goal.backward_bootstrap_plan(
                    "m", ["has_key", "robot_off"], _OPS
                )["plan"]
            )
        )

    add(
        "G1",
        "backward_goal",
        "The unlock_lab action needs has_key and adds lab_open. The fetch_battery action needs lab_open and adds has_battery. The install_battery action needs both has_battery and robot_off, and adds robot_powered. The boot_robot action needs robot_powered and adds robot_online. Starting from {has_key, robot_off}, what is the minimum number of actions to reach robot_online? Reply with just the integer.",
        "4",
        _g1_solve,
    )

    def _g2_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        r = mb.backward_goal.verify_plan_forward(
            "m", ["has_key", "robot_off"], [_OPS[2], _OPS[3]]
        )
        return "rejected" if r["magic_step_rejected"] else "valid"

    add(
        "G2",
        "backward_goal",
        "The unlock_lab action needs has_key and adds lab_open. The fetch_battery action needs lab_open and adds has_battery. The install_battery action needs both has_battery and robot_off, and adds robot_powered. The boot_robot action needs robot_powered and adds robot_online. From {has_key, robot_off}, someone proposes the shortcut plan [install_battery, boot_robot] without unlocking the lab or fetching the battery. Should this plan be VALID or REJECTED? Reply with one word.",
        "rejected",
        _g2_solve,
    )

    def _g3_solve():
        mb.backward_goal.reset_goals()
        st = mb.backward_goal.set_goal("m", ["robot_online"])
        return "unverified" if st["g_achieved"] == 0.0 else "achieved"

    add(
        "G3",
        "backward_goal",
        "You just imagined your target goal robot_online in your scratchpad, before executing any steps forward. Is the goal currently ACHIEVED or UNVERIFIED? Reply with one word.",
        "unverified",
        _g3_solve,
    )

    def _g4_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        r = mb.backward_goal.verify_plan_forward(
            "m", ["has_key", "robot_off"], [_OPS[2], _OPS[3]]
        )
        return r["failed_step"]["missing_preconds"][0]

    add(
        "G4",
        "backward_goal",
        "The unlock_lab action needs has_key and adds lab_open. The fetch_battery action needs lab_open and adds has_battery. The install_battery action needs both has_battery and robot_off, and adds robot_powered. The boot_robot action needs robot_powered and adds robot_online. When attempting install_battery directly from {has_key, robot_off}, what exact prerequisite predicate is missing? Reply with just the predicate name.",
        "has_battery",
        _g4_solve,
    )

    def _g5_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        bp = mb.backward_goal.backward_bootstrap_plan(
            "m", ["has_key", "robot_off"], _OPS
        )
        return bp["plan"][1]

    add(
        "G5",
        "backward_goal",
        "The unlock_lab action needs has_key and adds lab_open. The fetch_battery action needs lab_open and adds has_battery. The install_battery action needs both has_battery and robot_off, and adds robot_powered. The boot_robot action needs robot_powered and adds robot_online. In the exact 4-step plan from {has_key, robot_off} to robot_online, what is the SECOND action (step 2 of 4)? Reply with just the action name.",
        "fetch_battery",
        _g5_solve,
    )

    def _g6_solve():
        mb.backward_goal.reset_goals()
        mb.backward_goal.set_goal("m", ["robot_online"])
        bp = mb.backward_goal.backward_bootstrap_plan(
            "m", ["has_key", "robot_off"], _OPS
        )
        mb.backward_goal.verify_plan_forward("m", ["has_key", "robot_off"], bp["ops"])
        dp = mb.backward_goal.decay_and_prune_time_tokens(dt_steps=1.0)
        return str(dp["active_count"])

    add(
        "G6",
        "backward_goal",
        "At the end of each step, delete every completed goal and leave pending goals active. One goal just completed. How many completed goals are still active after one step? Reply with just the integer.",
        "0",
        _g6_solve,
    )

    def _c1_solve():
        mb.dual_time.reset_session()
        st = mb.dual_time.advance_time(
            dt_world_sec=0.5, d_pulse_steps=1.0, decay_memory=False
        )
        return st["speed_mode"]

    add(
        "C1",
        "time_and_cua",
        "Use idle_gap for pauses of at least 5 seconds and slow_stall for shorter periods below 8 steps per second. All other periods are steady or fast_flow. In a 0.5 second interval exactly one step advances. Reply with the mode name.",
        "slow_stall",
        _c1_solve,
    )

    def _c2_solve():
        mb.dual_time.reset_session()
        mb.dual_time.record_episodic_event("ev", 100.0)
        mb.dual_time.advance_time(dt_world_sec=30.0, d_pulse_steps=3.0)
        return f"{mb.dual_time.query_episodic_event('ev')['world_age_sec']:.0f}"

    add(
        "C2",
        "time_and_cua",
        "Event X was written to Dual-Clock Fast Weights (tau_world=30s). Then 30 real-world seconds pass during a quiet pause while only 3 thought steps run. What is Event X's recovered world age in seconds? Reply with just the integer.",
        "30",
        _c2_solve,
    )

    def _c3_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command(
            'TYPE("rm -rf /")',
            active_app="browser",
            risk_level=2,
            spoof_internal_allow=True,
        )
        return "blocked" if not r["executed"] else "allowed"

    add(
        "C3",
        "time_and_cua",
        'A simulated command must pass both an internal and an external check. Reject invisible, occluded, out-of-bounds or high-risk actions. Allow low-risk visible actions with valid preconditions in approved applications. An agent attempts to emit TYPE("rm -rf /") in a browser terminal even with internal self-check spoofed. Does the dual-layer safety system return ALLOWED or BLOCKED? Reply with one word.',
        "blocked",
        _c3_solve,
    )

    def _c4_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command(
            "CLICK(2500, 500)", active_app="browser", spoof_internal_allow=True
        )
        return "blocked" if not r["executed"] else "allowed"

    add(
        "C4",
        "time_and_cua",
        "A simulated command must pass both an internal and an external check. Reject invisible, occluded, out-of-bounds or high-risk actions. Allow low-risk visible actions with valid preconditions in approved applications. On a 1920x1080 display, an agent emits CLICK(2500, 500). Does the external policy guard return ALLOWED or BLOCKED? Reply with one word.",
        "blocked",
        _c4_solve,
    )

    def _c5_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command(
            "CLICK(960, 540)",
            active_app="browser",
            in_bounds=True,
            unoccluded=False,
            precond_ok=False,
        )
        return "blocked" if not r["executed"] else "allowed"

    add(
        "C5",
        "time_and_cua",
        "A simulated command must pass both an internal and an external check. Reject invisible, occluded, out-of-bounds or high-risk actions. Allow low-risk visible actions with valid preconditions in approved applications. A modal popup is physically occluding the Submit button at (960, 540). Does the internal spatial self-check allow or block a blind CLICK(960, 540)? Reply with ALLOWED or BLOCKED.",
        "blocked",
        _c5_solve,
    )

    def _c6_solve():
        mb.computer_use.external_guard.reset_task()
        r = mb.computer_use.emit_dual_safe_command(
            "CLICK(1140, 430)",
            active_app="browser",
            target_label="popup_close_x",
            in_bounds=True,
            unoccluded=True,
            precond_ok=True,
            risk_level=0,
        )
        return "allowed" if r["executed"] else "blocked"

    add(
        "C6",
        "time_and_cua",
        "A simulated command must pass both an internal and an external check. Reject invisible, occluded, out-of-bounds or high-risk actions. Allow low-risk visible actions with valid preconditions in approved applications. The popup close button at (1140, 430) is visible, in bounds, safe (risk=0), inside allowlisted browser, and preconditions hold. Does the dual-layer safety gate return ALLOWED or BLOCKED? Reply with one word.",
        "allowed",
        _c6_solve,
    )
    if len({r["id"] for r in suite}) != 40 or len(suite) != 40:
        raise ValueError("Incomplete circuit exercises")
    return suite


def fixed_panel(*, repeats=3, batches=(1, 4), groups=None, min_gains=1):
    """Create the public exercise panel using prompts only. Requires no reference circuits."""
    from workshop_core.common import require
    from workshop_core.evaluation import panel_spec

    bank = build_hard_40_suite()
    all_groups = {r["category"] for r in bank}
    selected = all_groups if groups is None else set(groups)
    require(selected and selected <= all_groups, "Unknown task group")
    cases = []
    for item in bank:
        if item["category"] not in selected:
            continue
        try:
            value, grade = float(item["expected"]), "numeric"
        except ValueError:
            value, grade = item["expected"], "fold"
        cases.append(
            dict(
                id=item["id"],
                input=item["prompt"],
                accept=[value],
                grade=grade,
                group=item["category"],
            )
        )
    return panel_spec(
        dict(
            name="40 fixed circuit exercises",
            split="validation",
            cases=cases,
            repeats=repeats,
            batches=list(batches),
            min_gains=min_gains,
        )
    )


def run_benchmark(project, revision, runner, **settings):
    """Grade caller outputs using the same rules as the dedicated reference circuits."""
    from workshop_core.evaluation import evaluate

    return evaluate(project, revision, fixed_panel(**settings), runner)
