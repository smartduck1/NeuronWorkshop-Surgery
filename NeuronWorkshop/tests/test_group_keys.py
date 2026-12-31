import unittest
import torch
from neuronkit.group_keys import GroupSweep


class TestGrouped(unittest.TestCase):
    def test_direct_reference(self):
        g = torch.Generator().manual_seed(11)

        def rand(*size):
            return torch.randn(*size, dtype=torch.double, generator=g)

        z = rand(11, 41) * 3
        z[:, :4] = -torch.inf
        v = rand(11, 41, 10)
        edits = rand(117, 7) * 10
        rows = torch.randint(11, (117,), generator=g)
        ids = torch.randint(7, (11, 41), generator=g)
        add = rand(117, 7, 10)
        edits[::4, :2] = -torch.inf
        for shared in (False, True):
            x = v[:1].expand_as(v) if shared else v
            h = ids[:1].expand_as(ids) if shared else ids
            plan = GroupSweep(z, x[0] if shared else x, h[0] if shared else h, 7)
            for a in (None, add):
                out = plan.evaluate(rows, edits, add=a)
                raw = z[rows] + edits.gather(1, h[rows])
                p = raw.softmax(1)
                q = x[rows]
                if a is not None:
                    q = q + a.gather(1, h[rows, :, None].expand(-1, -1, q.size(2)))
                direct = (p[:, :, None] * q).sum(1)
                group = torch.zeros_like(out.probability).scatter_add_(1, h[rows], p)
                torch.testing.assert_close(out.values, direct, rtol=1.0e-11, atol=1.0e-11)
                torch.testing.assert_close(out.probability, group, rtol=1.0e-11, atol=1.0e-11)

    def test_extreme(self):
        z = torch.tensor(
            [[1.0e22, 1.0e22, -90.0, -90.0], [3.0, -torch.inf, -torch.inf, -torch.inf]],
            dtype=torch.double,
        )
        v = torch.tensor([[100.0], [20.0], [7.0], [1.0]])
        part = torch.tensor([0, 1, 2, 2])
        q = GroupSweep(z, v, part, 4)
        t = q.evaluate(
            torch.tensor([0, 0, 1]),
            torch.tensor(
                [[-torch.inf, -torch.inf, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 3.0, 100.0]]
            ),
        )
        self.assertEqual(float(t.values[0]), 4.0)
        self.assertAlmostEqual(float(t.probability[1, 1]), 0.7310585786)
        self.assertEqual(float(t.values[2]), 100.0)
        with self.assertRaises(ValueError):
            q.evaluate(torch.tensor([1]), torch.tensor([[-torch.inf, 0.0, 0.0, 0.0]]))
        q._peak.zero_()
        with self.assertRaises(ValueError):
            q.evaluate(torch.tensor([0]), torch.zeros(1, 4))

    def test_validation(self):
        z = torch.zeros((1, 2))
        v = torch.ones((2, 3))
        ids = torch.tensor([0, 1])
        for g in (ids.float(), ids - 1, ids[None, None], ids + 1):
            with self.assertRaises(ValueError):
                GroupSweep(z, v, g, 2)
        with self.assertRaises(ValueError):
            GroupSweep(z, v, ids, 2, max_bytes=1)
        with self.assertRaises(ValueError):
            GroupSweep(z - torch.inf, v, ids, 2)
        q = GroupSweep(z, v, ids, 2)
        with self.assertRaises(ValueError):
            q.evaluate(ids[:1], torch.ones(1, 2) * torch.inf)
        with self.assertRaises(ValueError):
            q.evaluate(ids[:1], torch.zeros(1, 2), add=v)
        with self.assertRaises(ValueError):
            q.evaluate(ids, torch.zeros(2, 2))


if __name__ == "__main__":
    unittest.main()
