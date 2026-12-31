import unittest, tempfile
from pathlib import Path
import torch
from torch import nn
from neuronkit.gradual import gradual, interpolate
from neuronkit.gradual_demo import demo
from neuronkit.graft import Surgery


class GradualTests(unittest.TestCase):
    def setUp(self):
        self.m = nn.Sequential(nn.Linear(3, 3, bias=False)).eval()
        self.m[0].weight.data.zero_()
        self.plan = Surgery(self.m).stage("0.weight", 0, [0, 1, 2], torch.eye(3))

    def test_demo_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = demo(Path(tmp) / "run")
            self.assertTrue(
                any(
                    "shared negative" in row["joint_only"]
                    for row in result["interactions"]
                )
            )
            self.assertFalse(result["complete"])
            self.assertFalse(result["lost"])

    def test_record_audit(self):
        from neuronkit.audit import audit

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial"
            demo(path)
            info = audit(path, "shared negative")
            self.assertTrue(info["verified"])
            self.assertEqual(info["first_loss"]["level"], 0.75)
            (path / "step-0001.safetensors").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                audit(path)

    def test_later_regression(self):
        from neuronkit.replay import replay_steps

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history"
            gradual(self.plan, lambda m: {"initial": True}, folder=path)

            def later(m):
                v = m[0].weight[0, 0].item()
                return {"late": v <= 0.5, "recovers": v != 0.25}

            result = replay_steps(self.m, path, later, output=path / "extra.json")
            self.assertEqual(result["first_loss"], {"late": 3, "recovers": 1})
            self.assertEqual(result["net_lost"], ["late"])
            self.assertTrue(result["rollback"])
            self.assertFalse(self.m[0].weight.any())

    def test_isolation_and_replay(self):
        def measure(m):
            v = m[0].weight.diag()
            return {
                "old": v[1].item() < 0.6,
                "new": v[0].item() > 0.8,
                "another": v[2].item() > 0.8,
            }

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "case"
            result, h = gradual(self.plan, measure, folder=p)
            self.assertEqual(list(h["levels"].values()), [1.0, 0.5, 1.0])
            self.assertEqual(h["gained"], ["another", "new"])
            self.assertFalse(h["lost"])
            self.assertTrue(h["rollback"])
            self.assertTrue((self.m[0].weight == 0).all())
            for row in h["attempts"]:
                if row["accepted"]:
                    with Surgery.load(self.m, p / row["file"]).trial() as m:
                        self.assertTrue(measure(m)["old"])
            with result.trial() as m:
                self.assertEqual(measure(m), h["final"])
            with self.assertRaises(FileExistsError):
                gradual(self.plan, measure, folder=p)

    def test_cooperation(self):
        def score(m):
            d = m[0].weight.diag()
            return {"tie": bool(d[0] == d[1]), "gain": bool(d[0] > 0.9)}

        _, r = gradual(self.plan, score, group_size=1, pair_budget=6)
        self.assertTrue(r["complete"])
        self.assertIn("paired retry", [a["kind"] for a in r["attempts"]])

    def test_subsequent_gain_protected(self):
        def score(m):
            d = m[0].weight.diag()
            return {"temporary": bool(0.2 < d[0] < 0.8)}

        _, h = gradual(self.plan, score)
        self.assertTrue(h["final"]["temporary"])
        self.assertEqual(next(iter(h["levels"].values())), 0.75)

    def test_rollback_exception(self):
        def fail(m):
            if m[0].weight.any():
                raise RuntimeError("probe failed")
            return {"ok": True}

        with self.assertRaises(RuntimeError):
            gradual(self.plan, fail)
        self.assertFalse(self.m[0].weight.any())

    def test_bad_probes(self):
        with self.assertRaises(ValueError):
            gradual(self.plan, lambda m: {str(bool(m[0].weight.any())): True})
        with self.assertRaises(ValueError):
            gradual(self.plan, lambda m: {"a": 1})
        with self.assertRaises(ValueError):
            gradual(self.plan, lambda m: {"a": True}, groups=[["unknown"]])

    def test_retry_after_peer(self):
        def score(m):
            d = m[0].weight.diag()
            return {"prior": bool(d[0] == 0 or d[1] > 0.7)}

        _, r = gradual(self.plan, score, group_size=1, pair_budget=0)
        self.assertTrue(r["complete"])
        self.assertEqual(
            [a["level"] for a in r["attempts"] if a["kind"] == "after peers"],
            [0.25, 0.5, 0.75, 1.0],
        )

    def test_whole_bank(self):
        tie = {"0.weight": ["group"] * 3}
        _, r = gradual(
            self.plan,
            lambda m: {"prior": bool(m[0].weight.diag().unique().numel() == 1)},
            tie=tie,
        )
        self.assertTrue(r["complete"])
        self.assertEqual(len(r["attempts"]), 4)

    def test_bad_ramps(self):
        for levels in [(1,), (0.25, 0.25, 1), (0.8, 0.5, 1), (0.25, 0.5), (-0.1, 1)]:
            with self.assertRaises(ValueError):
                gradual(self.plan, lambda m: {"a": True}, steps=levels)

    def test_bound(self):
        p, r = gradual(
            self.plan, lambda m: {"ok": not bool(m[0].weight.any())}, budget=1
        )
        self.assertTrue(r["exhausted"])
        self.assertIsNone(p)
        self.assertEqual(len(r["attempts"]), 1)

    def test_tied(self):
        m = nn.Sequential(
            nn.Linear(1, 2, bias=False), nn.Linear(2, 1, bias=False)
        ).eval()
        for w in m.parameters():
            w.data.zero_()
        plan = (
            Surgery(m)
            .stage("0.weight", 0, [0, 1], torch.ones(2, 1))
            .stage("1.weight", 1, [0, 1], 2 * torch.ones(1, 2))
        )
        labels = {"0.weight": ["a", "b"], "1.weight": ["a", "b"]}
        trial = interpolate(plan, {"b": 0.25}, tie=labels)
        with trial.trial() as live:
            self.assertEqual(live(torch.ones(1)).item(), 0.125)
        with self.assertRaises(ValueError):
            interpolate(plan, {"x": 0.25}, tie=labels)

    def test_drift(self):
        self.m[0].weight.data.fill_(2.0)
        with self.assertRaises(ValueError):
            gradual(self.plan, lambda m: {"ok": True})
