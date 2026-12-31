from pathlib import Path
import unittest, tempfile, json
import torch, numpy as np
from neuronkit import relay_demo as example


class TestRelay(unittest.TestCase):
    def test_different_paths(self):
        d = example.exercise(**example.sample())
        a = d["routes"]
        self.assertTrue(d["self_copy"] and d["restored"])
        self.assertGreater(
            a["joint"]["cross"]["followed_signal"], a["native"]["cross"]["followed_signal"]
        )
        self.assertGreater(a["reader"]["cross"]["changed"], a["reader"]["sham"]["changed"])
        self.assertGreater(d["answers"], 200)

    def test_custom_panel(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            q = example.sample()
            np.savez(p / "test.npz", **{k: v.numpy() for k, v in q.items()})
            r = example.run(p / "trial", p / "test.npz")
            self.assertEqual(r, json.loads((p / "trial/report.json").read_bytes()))
            self.assertEqual(r["routes"], example.exercise(**q)["routes"])
            with self.assertRaises(FileExistsError):
                example.run(p / "trial", p / "test.npz")

    def test_ties_and_bad_shapes(self):
        q = example.sample()
        for field, value in [
            ("target", q["target"] + 10),
            ("columns", q["columns"] - 1),
            ("weight", q["weight"][:2]),
            ("direct", torch.zeros_like(q["direct"])),
        ]:
            with self.assertRaises(ValueError):
                example.exercise(**(q | {field: value}))
