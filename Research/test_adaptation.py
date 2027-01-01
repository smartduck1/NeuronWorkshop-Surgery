"""Regression and failure-mode tests for self-repair, causal traces, model handoffs and evidence."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from coherence import Coherent
from healing import contact, group, install, ungroup
from recovery import summarize, total
from relay import dispatch, grade, train
from research import ROOT, read
from study import restore


@unittest.skipUnless((ROOT / "sample/models.json").is_file(), "Requires optional experiment files under sample")
class Repairs(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(351)
        self.folder = ROOT / "sample"
        self.manifest = read(self.folder / "models.json")
        self.x = torch.randint(0, 128, (260, 16))

    def model(self, name="protected"):
        return restore(self.folder, self.manifest[name])

    @torch.no_grad()
    def test_physical_repair_and_persistence(self):
        m = self.model()
        expected = m(self.x)
        original = contact(m)
        w = original.clone()
        w[::32] *= -1
        install(m, w)
        self.assertFalse(torch.equal(expected, m.b(m.hidden(self.x))))
        result = m(self.x)
        self.assertTrue(torch.equal(result.argmax(1), expected.argmax(1)))
        self.assertTrue(torch.allclose(contact(m), original, atol=1e-5, rtol=0))
        self.assertGreater(m.last["corrected"], 0)
        self.assertTrue(torch.equal(m(self.x), result))
        self.assertEqual(m.last["observed"], 0)

    @torch.no_grad()
    def test_intentional_revision(self):
        m = self.model()
        m.a.weight[0].mul_(-1)
        m.commit()
        changed = contact(m)
        m(self.x)
        self.assertTrue(torch.equal(contact(m), changed))

    def test_forbid_learning_mode(self):
        with self.assertRaises(RuntimeError):
            self.model()(self.x)
        with torch.no_grad(), self.assertRaises(RuntimeError):
            self.model().train()(self.x)

    @torch.no_grad()
    def test_dense_damage_and_nonfinite(self):
        m = self.model()
        m.a.weight.add_(torch.randn_like(m.a.weight) * 0.01)
        changed = contact(m)
        m(self.x)
        self.assertTrue(torch.equal(contact(m), changed))
        self.assertGreater(m.last["abstained"], 0)
        m.a.weight[3, 7] = float("nan")
        with self.assertRaises(ValueError):
            m(self.x)

    @torch.no_grad()
    def test_shared_direction(self):
        m = self.model()
        rule = Coherent().eval()
        rule.load_state_dict(m.rule.state_dict())
        m.rule = rule
        clean = contact(m)
        perturbed = group(clean).clone()
        perturbed[:, [0, 9, 31]] += torch.randn(len(perturbed), 1, 385) * 0.01
        install(m, ungroup(perturbed))
        m(self.x)
        self.assertTrue(torch.allclose(contact(m), clean, atol=1e-5, rtol=0))

    @torch.no_grad()
    def test_only_limit_boost(self):
        m = self.model("inhibit")
        x = torch.cat([self.x, self.x], 1)
        b, d, _ = m.signals(x)
        v = m(x)
        self.assertTrue(bool(((b <= v) & (v <= b + d)).all()))
        self.assertTrue(torch.equal(b[d == 0], v[d == 0]))

    @torch.no_grad()
    def test_reader_causal(self):
        m = self.model("transfer")
        tokens = torch.cat([self.x, self.x], 1)
        out = m.reader.stream(tokens)
        tokens[:, 16:] = 0
        self.assertTrue(torch.equal(m.reader.stream(tokens)[:, :16], out[:, :16]))

    @unittest.skipUnless((ROOT / "evidence/selfrepair/157/fitting.json").is_file(), "Requires optional experiment files under evidence")
    def test_evidence(self):
        report = summarize(ROOT / "evidence")
        self.assertEqual((report["wins"], report["losses"]), (47, 37))
        row = read(ROOT / "evidence/selfrepair/157/fitting.json")["shared"]["known"][0]
        with self.assertRaises(ValueError):
            total([{**row, "wins": row["wins"] + 1}])


class Handoff(unittest.TestCase):
    def test_callback_return_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = train(Path(tmp))
            paths = [["north", "east", "north"], ["east", "west"], ["core"]]
            x = [np.ones((len(p), 6)) for p in paths]
            v = dispatch(models, paths, x, "high")
            self.assertEqual(grade(v, paths, x)["complete"], 3)
            self.assertEqual([m[:-1] for m, _ in v["draft"][0]], paths[0])
            self.assertEqual(v["preview"][0], v["draft"][0][:1])
            self.assertEqual(
                v["draft"], dispatch(models, paths, x, "high", False)["draft"]
            )
            self.assertEqual(
                dispatch(models, paths, x, "high", limit=2)["unresolved"],
                [[0, "depth limit"]],
            )

    def test_missing_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = train(Path(tmp))
            p = [["west", "absent"]]
            x = [np.ones((2, 6))]
            d = dispatch(models, p, x, "low")
            self.assertEqual(d["spent"], 1)
            self.assertEqual(d["unresolved"], [[0, "absent"]])
            self.assertEqual(len(d["draft"][0]), 1)
            self.assertEqual(dispatch([], p, x)["draft"], [[]])


if __name__ == "__main__":
    unittest.main()
