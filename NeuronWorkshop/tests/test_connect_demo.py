import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch
from neuronkit.connect_demo import run, toy, load_panel
from neuronkit.campaign import file_id


class TestCircuit(unittest.TestCase):
    def test_example(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "study"
            report = run(p)
            self.assertTrue(report["test"]["screen_passed"])
            self.assertTrue(report["test"]["restored"])
            self.assertEqual(report["lock"], file_id(p / "locked.json"))
            with self.assertRaises(FileExistsError):
                run(p)
            record = json.loads((p / "locked.json").read_bytes())
            self.assertIn("skipped", record["candidates"]["direct"])
            self.assertEqual(report["selected"], record["selected"])

    def test_real_npz(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "data.npz"
            raw = toy()
            np.savez(p, **{k: t.numpy() for k, t in vars(raw).items()})
            self.assertTrue(torch.equal(raw.source, load_panel(p).source))
            raw.split[0] = 2
            with self.assertRaises(ValueError):
                raw.check()

    def test_hold(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "sample.npz"
            vals = toy()
            vals.source.fill_(1.0)
            np.savez(p, **{k: t.numpy() for k, t in vars(vals).items()})
            z = run(p.parent / "test", p)
            self.assertIsNone(z["test"])
            self.assertIsNone(z["selected"])
