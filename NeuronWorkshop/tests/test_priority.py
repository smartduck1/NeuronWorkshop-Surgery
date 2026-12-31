import unittest
import torch
from neuronkit.priority import reader, examples
from neuronkit.travel import interval


class TestOrdered(unittest.TestCase):
    def test_priority(self):
        # rank1 and rank2 appear together in one input. The other has only
        # rank1. Reuse the same first state. Hide a suffix from attention.
        x = torch.tensor(
            [
                [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, -1.0, 1.0]],
                [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, -1.0, 1.0]],
            ]
        )
        q = reader(torch.eye(4), [0.25, 2.0])
        vote, alpha = q.predict(x, torch.tensor([0, 1]), 40.0)
        torch.testing.assert_close(vote[:, 0], torch.tensor([1.0, -1.0]))
        self.assertEqual(float(alpha[0, 1, 0]), 0.0)
        with self.assertRaises(ValueError):
            q.predict(x, torch.tensor([0, 2]), 1.0)
        with self.assertRaises(ValueError):
            q.predict(x, torch.tensor([1, 1]), 1.0, max_bytes=1)
        with self.assertRaises(ValueError):
            reader(torch.eye(4), [1.0, 1.0])
        stages = torch.tensor([[1, 0], [1, 2]])
        labels = torch.tensor([[[1.0], [0.0]], [[1.0], [-1.0]]])
        rows = dict(examples(x, stages, labels, torch.tensor([1, 1]), 2))
        self.assertTrue(torch.equal(rows["events"][0], rows["events"][1]))
        self.assertEqual(rows["context"][1].tolist(), [[0.0, 0.0, 0.0, 1.0]])
        for l, v, t in (
            (torch.tensor([[2, 0], [1, 2]]), labels, [0, 1]),
            (stages, labels, [1, 0]),
            (stages, labels + 1, [1, 1]),
        ):
            with self.assertRaises(ValueError):
                list(examples(x, l, v, torch.tensor(t), 2))

    def test_path(self):
        z = torch.tensor([[1.0, 3.0], [1.0, 0.0], [1.0, 1.0]])
        a = torch.tensor([[1.0, 1.0], [1.0, 0.0], [3.0, 1.0]])
        w = torch.eye(2)
        s = interval(w, z, a, 0.5, 2.0)
        self.assertEqual(s.initial.tolist(), [False, False, True])
        self.assertEqual(s.final.tolist(), [True, False, False])
        self.assertFalse(s.covers().any())
        self.assertTrue(s.covers(0.5, 0.5)[0])
        self.assertTrue(s.covers(-0.01, 0.5)[2])
        self.assertEqual(float(s.upper[2]), 0.5)
        self.assertEqual(s.exit[2], 0)

    def test_ellipsoid(self):
        w = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
        x = torch.tensor([[1.0, 3.0], [1.0, 3.0]])
        y = torch.tensor([[0.75, 3.0], [0.75, 3.0]])
        b = torch.tensor([[0.5, 0.0]])
        r = interval(w, x, y, 1.0, 4.0, radius=torch.tensor([0.3, 0.6]), basis=b)
        self.assertEqual(r.covers().tolist(), [True, False])
        torch.testing.assert_close(r.radius, torch.full((2,), 0.5, dtype=torch.double))
        s = interval(w, x, y, 1.0, 4.0, radius=0.2)
        torch.testing.assert_close(s.radius, torch.full((2,), 0.25, dtype=torch.double))
        for opt in (
            dict(radius=-1),
            dict(radius=torch.ones(2, 2)),
            dict(max_bytes=5),
            dict(basis=b.T),
        ):
            with self.assertRaises(ValueError):
                interval(w, x, y, 1.0, 4.0, **opt)


if __name__ == "__main__":
    unittest.main()
