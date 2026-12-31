import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from neuronkit.lesson import load_panel, sample, teach


class LessonTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.trial = self.root / "case"
        self.panel = sample()

    def test_complete(self):
        before = self.panel.identity()
        one = teach(self.panel, self.trial, levels=(0.08,))
        self.assertTrue(one["restored"] and one["exported"])
        self.assertTrue(one["held_out"]["clear"])
        self.assertGreater(len(one["held_out"]["gains"]), 0)
        self.assertEqual(self.panel.identity(), before)
        again = teach(self.panel, self.trial, levels=(0.08,), resume=True)
        self.assertEqual(again["revision"], one["revision"])
        self.assertEqual(again["reused"], one["screened"])
        with self.assertRaises(ValueError):
            teach(self.panel, self.trial, levels=(0.2,), resume=True)
        (self.trial / "candidate.safetensors").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            teach(self.panel, self.trial, levels=(0.08,), resume=True)

    def test_test_isolated(self):
        # A deliberately different last split. It may reject a selected
        # model, but it must not cause a search for a different patch.
        i = self.panel.split == 2
        a = self.panel.accepted.clone()
        old = (self.panel.states[i] @ self.panel.weight.T).argmax(1)
        a[i] = torch.nn.functional.one_hot(old, 5).bool()
        r = teach(replace(self.panel, accepted=a), self.trial, levels=(0.08,))
        self.assertIsNotNone(r["selected"])
        self.assertFalse(r["exported"])
        self.assertTrue(r["held_out"]["missing"])
        self.assertFalse((self.trial / "candidate.safetensors").exists())

    def test_input(self):
        p = self.root / "ok.npz"
        np.savez_compressed(
            p, **{k: getattr(self.panel, k).numpy() for k in self.panel.__dataclass_fields__}
        )
        self.assertEqual(load_panel(p).identity(), self.panel.identity())
        with self.assertRaises(ValueError):
            load_panel(p, limit=1)
        np.savez(
            p,
            **{k: getattr(self.panel, k).numpy() for k in self.panel.__dataclass_fields__},
            objects=[None],
        )
        with self.assertRaises(ValueError):
            load_panel(p)
        states = self.panel.states.clone()
        states[-1] = states[0]
        with self.assertRaises(ValueError):
            replace(self.panel, states=states).validate()
        split = self.panel.split.clone()
        split[-1] = 0
        with self.assertRaises(ValueError):
            replace(self.panel, split=split).validate()
        with self.assertRaises(ValueError):
            replace(self.panel, accepted=self.panel.accepted.int()).validate()

    def test_blend_training_only(self):
        from neuronkit.lesson import _options, _model

        p = self.panel

        def options(q):
            return _options(q, _model(q), 0.08, (0.08, 0.22), 192)

        v, d = options(p)
        self.assertTrue(any("blend" in rec for rec in d.values()))
        y = p.accepted.clone()
        y[p.split == 2] = ~y[p.split == 2]
        w, e = options(replace(p, accepted=y))
        self.assertEqual(d, e)
        self.assertEqual(set(v), set(w))
        for k in v:
            for a, b in zip(v[k]["weight"], w[k]["weight"]):
                self.assertTrue(torch.equal(a, b))
