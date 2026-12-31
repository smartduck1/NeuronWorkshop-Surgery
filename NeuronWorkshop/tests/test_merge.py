from importlib.util import find_spec
import unittest
from pathlib import Path
from dataclasses import replace
import tempfile
import numpy as np
import torch
from neuronkit.merge import evaluate, load, demo, propose
from neuronkit.lesson import _model
from wsp_tools.wsp_live_surgery import LiveChain


class Input(unittest.TestCase):
    def test_npz(self):
        p, q = demo()
        with tempfile.TemporaryDirectory() as h:
            f = Path(h) / "inputs.npz"
            data = {k: v.numpy() for k, v in vars(p).items()}
            np.savez(f, **data, candidates=q.numpy())
            panel, bank = load(f)
            self.assertEqual(panel.identity(), p.identity())
            self.assertTrue(torch.equal(bank, q))
            np.savez(f, **data, candidates=q[0].numpy())
            with self.assertRaises(ValueError):
                load(f)


@unittest.skipUnless(find_spec("scipy.optimize") if find_spec("scipy") else False, "optional SciPy")
class MergeTest(unittest.TestCase):
    def test_choose_once(self):
        p, w = demo()
        known = p.split != 2
        q = LiveChain.merge(
            _model(p), p.states[known], w, p.accepted[known], group=p.group[known], margin=0.12
        )
        self.assertTrue((q.coefficients > 0).all())
        with tempfile.TemporaryDirectory() as h:
            root = Path(h)
            a = evaluate(p, w, root / "a")
            self.assertTrue(a["exported"] and a["restored"])
            self.assertEqual(q.coefficients.tolist(), a["selected"])
            test = p.split == 2
            y = p.accepted.clone()
            y[test] = torch.nn.functional.one_hot(
                (p.states[test] @ p.weight.T).argmax(1), len(p.weight)
            ).bool()
            b = evaluate(replace(p, accepted=y), w, root / "b")
            self.assertEqual(b["selected"], a["selected"])
            self.assertEqual(b["share"], a["share"])
            self.assertTrue(b["restored"])
            self.assertFalse(b["exported"])
            self.assertFalse((root / "b/replay/candidate.safetensors").exists())
            with self.assertRaises(FileExistsError):
                evaluate(p, w, root / "b")

    def test_individual_guard(self):
        p, w = demo()
        ids = torch.arange(80) % 40
        ids[0] = ids[2]
        result = propose(_model(p), p.states[:80], w, p.accepted[:80], group=ids)
        self.assertTrue(result.report["extra_protected_rows"])
        self.assertFalse(result.report["protected_lost"])
        for bad in (w[0], w[:1], w.double(), w + float("inf")):
            with self.assertRaises(ValueError):
                propose(_model(p), p.states, bad, p.accepted)
        with self.assertRaises(ValueError):
            propose(_model(p), p.states, w, p.accepted, max_bytes=1)

    def test_impossible(self):
        p, w = demo()
        with tempfile.TemporaryDirectory() as h:
            a = evaluate(p, w, Path(h) / "conflict", margin=999.0)
            self.assertIsNone(a["selected"])
            self.assertFalse(a["exported"])
            self.assertTrue(a["restored"])
