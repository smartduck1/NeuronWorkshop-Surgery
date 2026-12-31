import unittest
import torch

from neuronkit.selective import fit, summary
from neuronkit.intent_cases import cases, protocol


class TestSelective(unittest.TestCase):
    def test_families_not_questions(self):
        rng = torch.Generator().manual_seed(7321)
        x = torch.randn(17, 2, 9, dtype=torch.double, generator=rng)
        aux = torch.randn(5, 9, dtype=torch.double, generator=rng)
        g = torch.arange(len(x)) % 5 - 2
        for s in (0.1, 1.0, 4.0):
            result = fit(x[:, 0], x[:, 1], g, ridge=0.75, shared=s, rehearsal=aux, influence=0.4)
            all_rows = x + (s**0.5 - 1.0) * x.mean(1, keepdim=True)
            for k in torch.unique(g):
                h = torch.cat((all_rows[g != k].flatten(0, 1), aux * 0.4**0.5))
                y = torch.cat(
                    (
                        x.new_tensor([1.0, -1.0]).repeat(int((g != k).sum())),
                        x.new_full((len(aux),), 0.4**0.5),
                    )
                )
                w = torch.linalg.solve(h.T @ h + 0.75 * torch.eye(9, dtype=torch.double), h.T @ y)
                torch.testing.assert_close(
                    (x[g == k] @ w).flatten(),
                    result.held[result.groups == k],
                    atol=1.0e-11,
                    rtol=1.0e-11,
                )
            _, report = result.calibrate()
            self.assertEqual(report["held"]["risk"], 0)
            self.assertEqual(report["fitted"]["risk"], 0)

    def test_examples_and_coverage(self):
        p = protocol()
        self.assertEqual(p["challenge"]["n"], 512)
        for name in p:
            data = cases(name)
            self.assertEqual(len(data), p[name]["n"])
            self.assertEqual(len({q["expression"] for q in data}), len(data) // 2)
            for a, b in zip(data[::2], data[1::2]):
                self.assertEqual(a["expression"], b["expression"])
                self.assertNotEqual(a["query"], b["query"])
                self.assertIsNone(b["answer"])
        x = torch.tensor([1.0, 0.0, -1.0, 0.1, 0.2, 0.3])
        y = torch.tensor([True, False, True, False, True, False])
        stats = summary(x, y, 0.05, 0.3)
        self.assertEqual([stats[k] for k in ("whole", "partial", "missed", "risk")], [1, 1, 1, 2])
        with self.assertRaises(ValueError):
            fit(x[:, None], x[:, None], torch.ones(6, dtype=torch.long))
