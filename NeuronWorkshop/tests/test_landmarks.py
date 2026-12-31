import unittest
import torch
from itertools import product
from neuronkit.landmarks import align, examples


def panel():
    factors = torch.tensor(list(product([0, 1], repeat=3)) * 2)
    ids = torch.tensor(
        [[70 + int(a), 200 + int(b), 1, 19 + int(c), 3, q] for q, (a, b, c) in enumerate(factors)]
    )
    return ids, torch.full((16,), 4), factors, torch.zeros(16, dtype=torch.long)


class Discovery(unittest.TestCase):
    def test_pairs(self):
        ids, end, fam, group = panel()
        a = align(ids, end, fam, group)
        self.assertEqual(a.first.tolist(), list(range(8)))
        self.assertEqual(a.sites.tolist(), [[0, 1, 3]] * 16)
        self.assertEqual(a.summary["unique_events"], 14)
        for j, idx in enumerate(a.twins.T):
            self.assertTrue(torch.equal(fam[idx, j], 1 - fam[:, j]))

    def test_phrases(self):
        ids = torch.tensor([[1, 0, 7, 11, 9], [1, 0, 7, 12, 9], [1, 6, 8, 7, 11], [1, 6, 8, 7, 12]])
        end = torch.tensor([3, 3, 4, 4])
        factors = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
        a = align(ids, end, factors, torch.zeros(4, dtype=torch.long))
        self.assertEqual(a.sites.tolist(), [[1, 3], [1, 3], [1, 4], [1, 4]])
        stream = torch.arange(20).view(4, 5, 1).float()
        batch = dict(examples(stream, end, a.sites, 2 * factors - 1))
        x, y = batch["events"]
        self.assertEqual(x[:, 0].tolist(), [1, 3, 6, 8, 11, 14, 16, 19])
        self.assertEqual(y[:2].tolist(), [[1.0, 0.0, -1.0, 0.0, 1.0], [0.0, 1.0, 0.0, -1.0, 1.0]])
        self.assertEqual(batch["context"][0].size(0), 10)

    def test_missing_twins_and_prefixes(self):
        ids, end, attr, g = panel()
        with self.assertRaisesRegex(ValueError, "lacks"):
            align(ids[:7], end[:7], attr[:7], g[:7])
        with self.assertRaisesRegex(ValueError, "not identifiable"):
            align(ids, end.clamp_max(2), attr, g)
        ids[-1, 3] += 1
        with self.assertRaisesRegex(ValueError, "unregistered"):
            align(ids, end, attr, g)

    def test_ambiguity(self):
        ids, end, attr, g = panel()
        g[8:] = 1
        attr[8:, 1] = 1 - attr[8:, 1]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            align(ids, end, attr, g)
        ids[:, 0] = torch.arange(16)
        with self.assertRaisesRegex(ValueError, "same position"):
            align(ids[:8], end[:8], attr[:8], g[:8])

    def test_arguments(self):
        ids, end, attr, g = panel()
        with self.assertRaises(ValueError):
            align(ids, end, attr, g, max_bytes=12)
        with self.assertRaises(ValueError):
            align(ids, end, attr + 1, g)
        with self.assertRaises(ValueError):
            list(examples(ids[:, :, None].float(), end, attr, attr))
