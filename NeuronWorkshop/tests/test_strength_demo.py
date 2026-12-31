import json, tempfile, unittest
from pathlib import Path
import torch
import numpy as np
from neuronkit.strength import load, study, synthetic, predict
from neuronkit.lesson import _model, Panel
from wsp_tools.wsp_live_surgery import LiveChain


class StrengthTest(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.path = Path(f.name)
        self.panel, self.w = synthetic()

    def test_entire_run(self):
        p, w = self.panel, self.w
        d = self.path / "case"
        q = study(p, w, d, synthetic_data=True)
        self.assertTrue(q["restored"])
        self.assertTrue(q["exported"])
        self.assertTrue(q["check"]["clear"] and q["test"]["clear"])
        self.assertTrue((d / "candidate.safetensors").is_file())
        self.assertTrue((d / "timeline.json").is_file())
        self.assertGreater(q["test"]["after_all"], q["test"]["before_all"])
        with self.assertRaises(FileExistsError):
            study(p, w, d)
        text = (d / "open.html").read_text(encoding="utf8")
        self.assertNotIn("%%EVIDENCE%%", text)
        report = json.loads(
            text.split('id="data" type="application/json">')[1].split("</script>")[0]
        )
        self.assertEqual(report["report"]["identity"], q["identity"])
        self.assertEqual(len(report["panel"]["indices"]), 160)
        self.assertTrue(all(type(k) is str for k in report["panel"]["groups"]["ids"]))

    def test_no_holdout_target_leak(self):
        p, w = self.panel, self.w
        # Give the held-out panel the original predictions as its targets.
        # This changes release eligibility, never the chosen strength.
        y = p.accepted.clone()
        test = p.split == 2
        y[test] = torch.nn.functional.one_hot(
            (p.states[test] @ p.weight.T).argmax(1), len(p.weight)
        ).bool()
        d = self.path / "negative"
        q = study(Panel(p.weight, p.states, y, p.split, p.group), w, d)
        self.assertTrue(q["restored"])
        self.assertFalse(q["exported"])
        self.assertFalse((d / "candidate.safetensors").exists())
        self.assertTrue(q["test"]["missing"])
        a = p.split != 2
        predicted = LiveChain.strengths(_model(p), p.states[a], w, p.accepted[a], group=p.group[a])[
            0
        ]
        self.assertEqual(q["selected"], predicted)

    def test_conflict(self):
        p, w = self.panel, self.w
        q = study(p, w, self.path / "no", margin=900.0)
        self.assertEqual(q["selected"]["status"], "conflict")
        self.assertFalse(q["exported"])
        self.assertTrue(q["restored"])
        self.assertIsNone(q["test"])

    def test_npz(self):
        p, w = self.panel, self.w
        file = self.path / "panel.npz"
        values = {k: v.numpy() for k, v in vars(p).items()}
        np.savez(file, proposed=w.numpy(), **values)
        q, a = load(file)
        self.assertTrue(torch.equal(w, a))
        self.assertEqual(p.identity(), q.identity())
        with self.assertRaises(ValueError):
            predict(_model(p), p.states, w.T, p.accepted)
        with self.assertRaises(ValueError):
            predict(_model(p), p.states, w, p.accepted, margin=-0.02)

    def test_protect_inside_incomplete_group(self):
        from neuronkit.regions import alternatives

        a = torch.tensor([[0.9, 0.1], [0.3, 0.8]])
        b = torch.tensor([[0.2, 0.6], [0.9, 0.1]])
        y = torch.zeros(2, dtype=torch.long)
        groups = alternatives(a, b, y, group=torch.tensor([1, 1]))
        single = alternatives(a, b, y)
        s = groups.best(within=single.protected()["ranges"])
        self.assertTrue(all(single.at(s["strength"])))
        self.assertEqual(groups.best(within=())["status"], "conflict")

    def test_bounded_and_unbounded(self):
        p, w = self.panel, self.w
        layer = _model(p)

        def exam(budget, labels=p.accepted):
            return predict(layer, p.states, w, labels, group=p.group, max_bytes=budget)

        # Single-row batches can change float32 GEMM rounding. The new
        # budget must still protect the same cases in this separated panel.
        for labels in (p.accepted, p.accepted.long().argmax(1)):
            x, a, b = exam(256 * 1024**2, labels)
            y, u, v = exam(4700, labels)
            self.assertEqual(x["status"], y["status"])
            for k in (0.0, 0.1, 0.5, 0.9, 1.0):
                self.assertEqual(a.at(k), u.at(k))
                self.assertEqual(b.at(k), v.at(k))
            if x["status"] == "selected":
                self.assertAlmostEqual(x["strength"], y["strength"], places=5)
        with self.assertRaises(ValueError):
            exam(2500)
        with self.assertRaises(ValueError):
            exam(1 << 20, p.accepted[:-1])
        with self.assertRaises(ValueError):
            exam(1 << 20, torch.ones_like(p.accepted))
