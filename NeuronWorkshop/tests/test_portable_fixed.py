"""Treat the public forty as validation only. Check correct and misleading outputs."""

import importlib.util, unittest
from workshop_core.evaluation import _grade
from wsp_tools.wsp_bench_hard import (
    fixed_panel,
    build_hard_40_suite,
    _match_token,
    _match_num,
)


class Fixed(unittest.TestCase):
    def test_wrong_and_equivalent(self):
        for text in [
            "not allowed",
            "disallowed",
            "allowed or blocked",
            "blocked allowed",
            None,
        ]:
            self.assertFalse(_match_token(text, "allowed"))
        self.assertTrue(_match_token("  ALLOWED\n", "allowed"))
        for text in [
            "5 or 4",
            "4 not",
            "40.00",
            "not 4",
            "1.4",
            True,
            None,
            "4.0000001",
            "4+2",
            "4E99999",
        ]:
            self.assertFalse(_match_num(text, 4))
        self.assertTrue(_match_num("+04.000", 4))
        self.assertTrue(_match_num("4.01", 4, 0.01))

    def test_whole_bank(self):
        no_solver = build_hard_40_suite()
        self.assertTrue(all(row["solver"] is None for row in no_solver))
        p = fixed_panel()
        self.assertEqual(p["split"], "validation")
        self.assertEqual(len({x["input"] for x in p["cases"]}), 40)
        for row, case in zip(no_solver, p["cases"]):
            self.assertEqual(row["id"], case["id"])
            truth = row["expected"]
            self.assertTrue(_grade(case, truth)[0])
            for false in ["not " + truth, truth + " or none", truth + truth + "?"]:
                self.assertFalse(row["matcher"](false))
                self.assertFalse(_grade(case, false)[0])
        self.assertEqual(len(fixed_panel(groups=["hard_math"])["cases"]), 8)
        with self.assertRaises(ValueError):
            fixed_panel(groups=["missing"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch")
    def test_circuits(self):
        import torch
        from wsp_tools.wsp_motherboard import WSPMotherboard

        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            for size in (512, 768):
                torch.manual_seed(187 + size)
                board = WSPMotherboard(hidden_size=size).eval()
                for task in build_hard_40_suite(board):
                    with self.subTest(width=size, question=task["id"]):
                        answer = task["solver"]()
                        self.assertTrue(task["matcher"](answer), str(answer))
                del board
