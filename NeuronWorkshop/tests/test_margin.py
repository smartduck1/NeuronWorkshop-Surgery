import unittest
import torch
from neuronkit.margin import disjoint_directions, certify, margins


class MarginTests(unittest.TestCase):
    def test_keys_and_pins(self):
        h = torch.tensor([[1.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, -1.0]])
        silent = torch.tensor([[1.0, 0.0, 0.5, 0.0]])
        bank, d = disjoint_directions(h, torch.eye(4), pins=silent)
        self.assertTrue(torch.allclose(h @ bank, torch.eye(2), atol=1e-6))
        self.assertLess(float((silent @ bank).abs().max()), 1.0e-6)
        self.assertEqual(d["targets"], 2)

    def test_incompatible(self):
        with self.assertRaises(ValueError):
            disjoint_directions(
                torch.tensor([[1.0, 0.0]]),
                torch.eye(2),
                pins=torch.tensor([[1.0, 0.0]]),
            )

    def test_bad_inputs(self):
        for x in (
            torch.ones(1, 2),
            torch.eye(3) * torch.nan,
            torch.ones(2, 3, dtype=torch.long),
        ):
            with self.assertRaises(ValueError):
                disjoint_directions(torch.eye(3), x)

    def test_signed(self):
        q = torch.tensor([[4.0, 7.0, 6.0], [2.0, 3.0, 4.0], [1.0, 1.0, 1.0]])
        self.assertEqual(margins(q, [1, 0, 1]).tolist(), [1.0, -2.0, 0.0])

    def test_invalid_labels(self):
        for y in ([0], [-1, 2], [0.0, 1.0], [0, 2]):
            with self.assertRaises(ValueError):
                margins(torch.eye(2), y)

    def test_single_weak_view(self):
        result = certify(
            {"full": {"a": 0.3, "b": 1.0}, "single": {"a": 0.02, "b": 1.0}}
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["cases"]["a"]["weakest"], "single")

    def test_missing_or_nonfinite(self):
        with self.assertRaises(ValueError):
            certify({"a": {"x": 0.4}, "b": {}})
        with self.assertRaises(ValueError):
            certify({"x": {"z": float("nan")}})
        with self.assertRaises(ValueError):
            certify({}, minimum=0.0)
