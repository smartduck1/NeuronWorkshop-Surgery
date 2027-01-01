"""Rounding and rollback arithmetic in small controlled residual layers."""

import unittest

import torch
from precision_guard import rescue, rounded, selective


class ExportTest(unittest.TestCase):
    def test_zero_and_signed_rows(self):
        x = torch.tensor([[0.0, 0.0, 0.0], [-2.0, 0.00001, 2.0]])
        for method in ("float16", "bfloat16", "int4", "int8"):
            y = rounded(x, method)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(y[1, 0], -2.0)
            self.assertEqual(y[1, 2], 2.0)
            self.assertTrue(torch.equal(x[0], y[0]))

    def test_pair_recovery(self):
        w = {
            "wi": torch.tensor([[1.0, 0.06], [1.0, 0.0]]),
            "wo": torch.eye(2),
            "head": torch.eye(2),
        }
        d = {"h": torch.tensor([[0.0, 0.02]]), "x": torch.tensor([[0.0, 1.0]])}
        ids, history = rescue(d, w, "int4", torch.tensor([0]), limit=2)
        self.assertEqual(ids, [0])
        self.assertEqual(history, [1, 0])
        a, b = selective(w, "int4", ids)
        self.assertTrue(
            torch.equal(a[0], w["wi"][0]) and torch.equal(b[:, 0], w["wo"][:, 0])
        )

    def test_limit_prevents_false_success(self):
        w = {
            "wi": torch.tensor([[1.0, 0.06], [1.0, 0.0]]),
            "wo": torch.eye(2),
            "head": torch.eye(2),
        }
        d = {"h": torch.tensor([[0.0, 0.02]]), "x": torch.tensor([[0.0, 1.0]])}
        ids, history = rescue(d, w, "int4", torch.tensor([0]), limit=0)
        self.assertFalse(ids)
        self.assertEqual(history, [1])

    def test_nibble_roundtrip(self):
        from precision_bridge import four, unpack

        x = torch.tensor([[0.0, 0.0, 0.0, 0.0], [-2.0, 0.173, 2.0, 0.48]])
        data, s = four(x)
        self.assertEqual(data.numel() * 2, x.numel())
        torch.testing.assert_close(unpack(data, s), rounded(x, "int4"))

    def test_bad_nibble(self):
        from precision_bridge import unpack

        with self.assertRaises(ValueError):
            unpack(torch.tensor([[255]], dtype=torch.uint8), torch.ones(1, 1))

    def test_pack_with_correction(self):
        from joint_fit import IN, OUT
        from precision_bridge import compress, decode

        w = {"wi": torch.eye(6), "wo": torch.eye(6)}
        change = torch.ones(6, 6) * 0.25
        packed = compress(w, change, rank=1)
        mat = decode(packed)
        torch.testing.assert_close(mat[IN], w["wi"])
        torch.testing.assert_close(mat[OUT], w["wo"] + change)

    def test_restore_without_mutation(self):
        from cycle_hotspots import undo

        base = {
            "wi": torch.arange(6.0).reshape(3, 2),
            "wo": torch.arange(6.0).reshape(2, 3),
        }
        new = {k: v + 10 for k, v in base.items()}
        wi, wo = undo(base, new, [1])
        torch.testing.assert_close(
            wi, torch.tensor([[10.0, 11.0], [2.0, 3.0], [14.0, 15.0]])
        )
        torch.testing.assert_close(
            wo, torch.tensor([[10.0, 1.0, 12.0], [13.0, 4.0, 15.0]])
        )
        wi.fill_(100)
        wo.fill_(100)
        torch.testing.assert_close(new["wi"], base["wi"] + 10)
        torch.testing.assert_close(new["wo"], base["wo"] + 10)

    def test_invalid_pair(self):
        from cycle_hotspots import undo

        w = {"wi": torch.eye(4), "wo": torch.eye(4)}
        for ids in ([-1], [4], [True], [0, 0]):
            with self.assertRaises(ValueError):
                undo(w, w, ids)
        with self.assertRaises(ValueError):
            undo(w, {**w, "wi": torch.eye(5)}, [2])

    def test_two_innocuous_changes_can_interact(self):
        from cycle_hotspots import undo
        from pair_trace import direct

        d = {"h": torch.tensor([[0.0, 1.2]]), "x": torch.ones(1, 2)}
        base = {"wi": torch.eye(2) * 0.3, "wo": torch.tensor([[1.0, 1.0], [0.0, 0.0]])}
        new = {**base, "wi": torch.eye(2), "head": torch.eye(2)}
        self.assertEqual(
            [
                int(direct(d, new, *undo(base, new, ids)).argmax())
                for ids in ([], [0], [1], [0, 1])
            ],
            [0, 0, 0, 1],
        )
