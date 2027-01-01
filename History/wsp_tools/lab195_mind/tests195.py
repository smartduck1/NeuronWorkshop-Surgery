"""Offline regression checks for recurrent placement, intervention controls, artifact isolation and evidence."""

from base195 import *
from inner195 import Inner, get_network, load_file, torch, nn
import unittest, numpy as np
from measure195 import margins
from trace195 import crossings
from mind195 import DoryMind
from repair195 import solve


class Tests(unittest.TestCase):
    def test_masks(self):
        x = np.zeros([80, 100, 3], dtype=np.uint8)
        self.assertIsNone(margins(x))
        x[24:42, 33:53] = 200
        x[0, 0] = 250
        self.assertEqual(margins(x), [33, 47, 24, 38])

    def test_threshold_crossing(self):
        points = crossings(np.array([3.0, 2.0, 0.0]), np.array([0.0, 2.0, 3.0]))
        self.assertEqual([r["id"] for r in points], [0, 1, 2])
        self.assertAlmostEqual(points[1]["start"], 1 / 3)

    def test_budget(self):
        with self.assertRaises(ValueError):
            DoryMind.imagine(None, "brief", [{}] * 3, steps=3)
        with self.assertRaises(ValueError):
            DoryMind.imagine(
                None, "brief", [{"color": "red", "shape": "moon", "at": [8, 9]}] * 3
            )

    @unittest.skipUnless((WORK / "run2/inner.safetensors").exists(), "Requires optional experiment input run2/inner.safetensors")
    def test_inference(self):
        # Small deterministic linear stand-in tests dataflow only. The real checkpoint is tested by verify.
        torch.manual_seed(77)
        net = get_network(load_file(WORK / "run2/inner.safetensors"))

        class Identity(nn.Module):
            def __init__(self):
                super().__init__()
                self.up_proj = nn.Linear(1, 1)

            def forward(self, x):
                return x

        block = Identity()
        source = torch.randn(3, 10240)
        contents = torch.rand(3, 3, 4, 16, 16)
        size = torch.ones(3, 3)
        env = torch.zeros(3, 1, 2)
        with torch.no_grad():
            states, fields, _ = net(block, source, contents, size, env)
            hidden, _, _ = net(block, source, contents, size, env + 0.18)
            wrong, _, _ = net(block, source, contents, size, env, mode="blank")
            wrong2, _, _ = net(block, source, contents, size, env + 0.18, mode="blank")
            self.assertTrue(torch.equal(wrong, wrong2))
            self.assertTrue(torch.equal(hidden[:, 0], states[:, 0]))
            self.assertFalse(torch.equal(hidden[:, 1], states[:, 1]))
            self.assertEqual(list(fields[2].shape), [3, 4, 48, 64])
            self.assertTrue(
                torch.isfinite(states).all() and (states.abs() <= 1.0).all()
            )

    def test_projection(self):
        y = torch.tensor([1, 0, 1])
        x = torch.eye(3)
        start = torch.tensor([[2.0, 1.0], [3.0, 1.0], [1.0, 4.0]])
        delta, h = solve(x, start, y, torch.ones_like(y, dtype=torch.bool), 1.0, 1.0)
        self.assertTrue(torch.equal((start + x @ delta).argmax(1), y))
        self.assertTrue(torch.equal(delta[1:], torch.zeros_like(delta[1:])))

    @unittest.skipUnless((WORK / "checks/photos/known.json").exists(), "Requires optional experiment input checks/photos/known.json")
    def test_preservation(self):
        for key, a, b in [("known", 51, 16), ("recent", 59, 9)]:
            r = read(WORK / "checks/photos" / (key + ".json"))
            self.assertEqual(
                (r["preserved"], r["restored"], len(r["losses"])), (a, b, 0)
            )

    @unittest.skipUnless((WORK / "checks/photos/known.json").exists(), "Requires optional experiment input checks/photos/known.json")
    def test_no_overlap(self):
        used = set()
        for key in ("known", "recent", "fresh"):
            ix = read(WORK / "checks/photos" / (key + ".json"))["indices"]
            self.assertFalse(used.intersection(ix))
            used.update(ix)
        self.assertEqual(len(used), 7000)
        rows = read(WORK / "augmented/phrases.json")
        words = [t["text"].strip().lower() for data in rows for t in data]
        self.assertEqual(len(words), len(set(words)))
        self.assertEqual(sha(WORK / "corpus/new.npz"), sha(WORK / "augmented/new.npz"))
        d = np.load(WORK / "augmented/new.npz")
        self.assertTrue((((d["color"] - 3 * d["shape"]) % 4) == 1).all())

    @unittest.skipUnless((WORK / "DoryMind/experiment.json").exists(), "Requires optional experiment input DoryMind/experiment.json")
    def test_compilation(self):
        manifest = read(WORK / "DoryMind/experiment.json")
        self.assertEqual(manifest["studio"], read(PARENT / "experiment.json")["model"])
        self.assertEqual(
            manifest["model"], read(WORK / "checks/photos/report.json")["model"]
        )
        self.assertEqual(
            manifest["model"], read(WORK / "checks/imagine/complete.json")["model"]
        )
        self.assertEqual(manifest["imagination"], sha(WORK / "run3/inner.safetensors"))

    @unittest.skipUnless((WORK / "checks/crossings.json").exists(), "Requires optional experiment input checks/crossings.json")
    def test_evidence(self):
        rows = read(WORK / "checks/crossings.json")["traces"]
        self.assertTrue(rows and all(r["decomposition_error"] < 0.002 for r in rows))
        q = read(WORK / "checks/measured/spatial.json")["answers"]
        self.assertTrue(all(v["valid"]["n"] == 960 for v in q.values()))
        for r in read(WORK / "checks/challenge/before_pixels.json"):
            x = np.array(r["positions"]).mean(2)
            self.assertTrue(np.allclose(x[0], x[1]))

    @unittest.skipUnless((WORK / "checks/imagine/layout.json").exists(), "Requires optional experiment input checks/imagine/layout.json")
    def test_paired_layout(self):
        table = read(WORK / "checks/imagine/layout.json")
        for key in ["steady", "drift"]:
            first = np.array(table[key + "_live"]["positions"])[:, 0]
            for k in ["shuffled", "blank"]:
                np.testing.assert_array_equal(
                    first, np.array(table[key + "_" + k]["positions"])[:, 0]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
