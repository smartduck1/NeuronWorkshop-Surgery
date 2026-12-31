import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from neuronkit import conflict_demo as demo
import torch


class TestConflictsDemo(unittest.TestCase):
    def test_small_recount(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            v = demo.run(folder)
            self.assertEqual(v, json.loads((folder / "report.json").read_bytes()))
            self.assertEqual(v["observed"]["summary"]["core"], [0, 1])
            self.assertEqual(v["observed"]["core_passes"], [[False, True], [True, False]])
            self.assertEqual(v["observed"]["summary"]["remaining"], [1, 1])
            self.assertEqual(v["expanded"]["proposal"], [12])
            self.assertEqual(v["expanded"]["total_passed"], [2])
            with self.assertRaises(FileExistsError):
                demo.run(folder)

    def test_complete_grid(self):
        deps = np.ones((2, 1), dtype=bool)
        levels = np.arange(4, dtype=np.int64)[:, None]
        answers = np.array([[True, False], [True, False], [False, True], [False, True]])
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "in.npz"

            def save(x=levels, y=answers):
                np.savez(source, dependencies=deps, settings=x, passed=y)

            save()
            r = demo.run(Path(temp) / "proof", source)
            self.assertEqual(r["observed"]["summary"]["minimum_failures"], 1)
            save(levels[::-1])
            with self.assertRaises(ValueError):
                demo.load(source)
            save(y=answers.astype("int64"))
            with self.assertRaises(ValueError):
                demo.load(source)
            save(y=answers[:-1])
            with self.assertRaises(ValueError):
                demo.load(source)
            save(x=np.zeros_like(levels))
            with self.assertRaises(ValueError):
                demo.load(source)
            with self.assertRaises(ValueError):
                demo.load(source, max_bytes=1)

    def test_choose_best_witness(self):
        g = demo.plan(torch.ones(5, 1, dtype=torch.bool), 4)
        ready = torch.tensor(
            [[1, 0, 0, 1, 0], [1, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 0, 0, 1]], dtype=torch.bool
        )
        solution = demo.explain(g, ready)
        self.assertEqual(solution.cases.tolist(), [0, 1])
        self.assertEqual(solution.witnesses.tolist(), [[2], [1]])
        self.assertEqual(solution.report["remaining"], [1, 1])
