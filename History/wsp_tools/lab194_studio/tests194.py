"""Fast graph invariants and evidence checks. No writing to a source checkpoint."""

from base194 import *
from pair194 import compare, pairs, protect
from scene194 import Canvas
from music194 import conditions, torch, compress, listen
from hear194 import calibrate, corrected
from model193 import validate
from experiment193 import parse
import unittest


class Tests(unittest.TestCase):
    def test_projection(self):
        x = torch.eye(6)
        y = torch.tensor([0, 1, 1, 0, 0, 1])
        score = torch.tensor(
            [[0.0, 2.0], [2.0, 0.0], [1.0, 3.0], [2.0, 1.0], [3.0, 1.0], [0.0, 3.0]]
        )
        step, _ = protect(x, score, y, torch.ones(6, dtype=torch.bool))
        self.assertTrue(torch.equal((score + x @ step).argmax(1), y))
        self.assertEqual(float(step[2:].abs().max()), 0.0)

    def test_interaction(self):
        a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        b = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        y = torch.zeros(2, dtype=torch.long)
        q = compare(a, y, b, a, p)
        self.assertEqual(q["rescued_first"], [0])
        self.assertEqual(q["unique"], [1])
        with self.assertRaises(ValueError):
            pairs(a, y, dict(a=a, b=b * float("nan")))

    @unittest.skipUnless((LAB / "approved/freeze.json").exists(), "Requires optional experiment input approved/freeze.json")
    def test_budget(self):
        r = read(LAB / "approved/freeze.json")
        for i in [3, 4]:
            plan = parse(
                PLAN
                + ","
                + ",".join(
                    f"{k}>answer@{v}" for k, v in r["trials"][i]["blend"].items()
                )
            )
            w = {e.source + ".A": True for e in plan}
            if i == 4:
                with self.assertRaises(ValueError):
                    validate(plan, w)
            else:
                validate(plan, w)

    @unittest.skipUnless((PRE / "photos.npz").exists(), "Requires optional experiment input photos.npz")
    def test_no_panel_leak(self):
        import numpy as np

        d = np.load(PRE / "photos.npz")
        a = set(d["index"][d["split"] == 3])
        for p in [
            PRE / "replica/replica.npz",
            PRE / "prospect/replica.npz",
            LAB / "reserved.npz",
        ]:
            b = set(np.load(p)["index"])
            self.assertFalse(a & b)
            a.update(b)
        self.assertEqual(len(a), 6200)
        g = read(LAB / "recordings/lock.json")
        self.assertFalse(set(g["train"]) & set(g["test"]))

    @unittest.skipUnless((PRE / "paint/paint.safetensors").exists(), "Requires optional experiment input paint/paint.safetensors")
    def test_scenes(self):
        c = Canvas.cached("cpu")
        d = read(LAB / "orbit.json")
        self.assertTrue(torch.allclose(c.latent(d, 0), c.latent(d, 1), atol=1e-5))
        self.assertGreater(
            float((c.latent(d, 0.25) - c.latent(d, 0)).abs().max()), 0.01
        )
        with self.assertRaises(ValueError):
            c.plan(
                dict(
                    canvas=[256, 256],
                    items=[dict(at=[100, 100], size=90, text="X!", color="blue")],
                )
            )

    @unittest.skipUnless((LAB / "approved/live.json").exists(), "Requires optional experiment input approved/live.json")
    def test_score(self):
        cal = calibrate(torch.eye(10).repeat(5, 1))
        p = torch.randperm(10)
        self.assertTrue(torch.equal(corrected(torch.eye(10)[p], cal).argmax(1), p))
        prior = read(LAB / "approved/live.json")["results"]["known"]["pred"]
        scores = read(PRE / "prospect/result.json")
        self.assertTrue(
            all(
                prior[i] == scores["truth"][i]
                for i in scores["wins"] + scores["losses"]
            )
        )


if __name__ == "__main__":
    unittest.main()
