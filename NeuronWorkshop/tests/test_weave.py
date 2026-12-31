import unittest, tempfile, torch, itertools, json, numpy as np
from pathlib import Path
from safetensors.torch import load_file
from neuronkit.weave import demo, choose, load, experiment, evidence, Columns
from neuronkit.lesson import Panel
from neuronkit.readout import fingerprint


class WeaveTrial(unittest.TestCase):
    def test_joint_present(self):
        a = demo()
        b = a.identity()
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            target = p / "trial"
            report = experiment(a, target)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["review"]["test"]["after_all"], 72)
            self.assertEqual(report["review"]["test"]["lost"], [])
            self.assertEqual(report["choice"]["verified_mixtures"], 10)
            self.assertLess(report["choice"]["schedule"]["runs"], 200)
            saved = load_file(target / "columns.safetensors")
            self.assertTrue(torch.equal(a.panel.weight, saved["original"]))
            self.assertTrue(torch.equal(a.materialize(saved["level"]), saved["weight"]))
            self.assertEqual(fingerprint(saved["weight"]), report["choice"]["identity"])
            self.assertEqual(a.identity(), b)
            self.assertEqual(json.loads((target / "report.json").read_bytes()), report)
            with self.assertRaises(FileExistsError):
                experiment(a, target)

    def test_alternatives_and_regression(self):
        from neuronkit.weave import assessment

        x = torch.eye(3)
        # First change is an accepted alternative. Second is wrong.
        # The third is a gain. Aggregate accuracy alone is unchanged.
        y = torch.tensor([[True, True, False], [False, True, False], [True, False, False]])
        v = assessment(x, y, torch.eye(3), torch.eye(3).roll(1, 0), torch.arange(3))
        self.assertEqual(v["before_any"], v["after_all"])
        self.assertEqual(v["also_valid"], [0])
        self.assertEqual(v["lost"], [1])
        self.assertEqual(v["won"], [2])
        self.assertFalse(v["improved"])

    def test_matches_exhaustive(self):
        for seed in (1, 2, 3, 81):
            a = demo(seed, 5)
            p = a.panel
            w, info = choose(a)
            settings = torch.tensor(list(itertools.product(range(4), repeat=5)))
            matrices = torch.stack([a.materialize(s) for s in settings])
            rows = p.split == 0
            data = p.states[rows]
            scores = data @ matrices.mT
            y = scores.argmax(-1)
            ok = p.accepted[rows][torch.arange(len(data)), y]
            protected = (ok[0] & ~ok).any(1)
            gains = ok.sum(1) * 6 - settings.ne(0).sum(1)
            net = info["cost"]["net"]
            self.assertEqual(net, int(gains[~protected].max()))
            before = evidence(data, p.accepted[rows], p.weight)
            after = evidence(data, p.accepted[rows], w)
            self.assertFalse((before["correct"] & ~after["correct"]).any())

    def test_guards_and_no_tuning(self):
        a = demo()
        p = a.panel
        after = choose(a)[1]
        result = evidence(p.states, p.accepted, p.weight)
        alt = p.accepted.clone()
        late = p.split == 2
        alt[late] = torch.nn.functional.one_hot(result["answer"][late], len(p.weight)).bool()
        data = Columns(Panel(p.weight, p.states, alt, p.split, p.group), a.options)
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "withheld"
            receipt = experiment(data, target)
            self.assertEqual(receipt["choice"], after)
            self.assertEqual(receipt["status"], "withheld at test")
            self.assertTrue(receipt["review"]["test"]["lost"])
            self.assertFalse((target / "columns.safetensors").exists())
            file = Path(root) / "x.npz"
            np.savez(
                file,
                **{k: getattr(p, k).numpy() for k in Panel.__dataclass_fields__},
                options=a.options.numpy(),
            )
            self.assertEqual(load(file).identity(), a.identity())

    def test_malformed_rejected(self):
        a = demo()
        with self.assertRaises(ValueError):
            choose(a, checks=0)
        with self.assertRaises(ValueError):
            choose(a, max_runs=1)
        with self.assertRaises(ValueError):
            choose(Columns(a.panel, a.options.double()))
        with self.assertRaises(ValueError):
            a.materialize(torch.full((24,), -1))
        a.options[0, 0, 0] = torch.inf
        with self.assertRaises(ValueError):
            choose(a)
