import unittest
import torch
from neuronkit.continuation import targets, summarize, compare


class TestText(unittest.TestCase):
    def test_mask(self):
        x = torch.tensor([[9, 0, 1, 2], [8, 1, 0, 3]])
        start = torch.tensor([[0, 0, 0, 1], [0, 0, 1, 0]]).bool()
        valid = x <= 3
        self.assertEqual(
            targets(x, start=start, valid=valid).tolist(), [[-1, 1, -1, -1], [-1, -1, 3, -1]]
        )
        with self.assertRaises(ValueError):
            targets(x, start=x)

    def test_drift(self):
        y = torch.tensor([[1, 0, -1], [2, 3, -1]])
        x = torch.randn(6, 4, dtype=torch.double, generator=torch.Generator().manual_seed(7))
        x[0, 1] = 15.0
        x[1, 1] = 11.0
        x[2, 0] = 12.0
        z = x.clone()
        z[0, 0] = 16.0
        z[1, 0] = 20.0
        z[2, 1] = 15.0

        def read(a):
            return {k: t.view_as(y) for k, t in summarize(a, y.flatten()).items()}

        a, b = read(x), read(z)
        s = compare(a, b)
        self.assertEqual(s["changed"], 2)
        self.assertEqual(s["ignored_changes"], 1)
        self.assertEqual(s["impact"]["gained"], [[0, 1]])
        self.assertEqual(s["impact"]["lost"], [[0, 0]])
        self.assertAlmostEqual(
            s["reference"]["nll"],
            float(torch.nn.functional.cross_entropy(x, y.flatten(), ignore_index=-1)),
            places=10,
        )
        with self.assertRaises(ValueError):
            summarize(z, y.flatten(), max_bytes=1)
        with self.assertRaises(ValueError):
            summarize(z * torch.inf, y.flatten())
        b["truth"][0, 0] = 0
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_large_tie(self):
        y = torch.tensor([1])
        r = summarize(torch.tensor([[1.0e25, 1.0e25]]), y)
        self.assertAlmostEqual(float(r["loss"][0]), 0.6931472, places=6)
        self.assertEqual(int(r["rank"][0]), 1)
