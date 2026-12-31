import unittest, torch
from neuronkit.retain import protect, drive_step, fold_repair


class Retain(unittest.TestCase):
    def test_distill(self):
        truth = torch.tensor([0, 1, 1])
        a = torch.tensor([0, 0, 0])
        b = torch.tensor([1, 1, 0])
        p = protect(truth, a, b)
        self.assertEqual(p.tolist(), [True, True, False])
        x = torch.eye(3)
        z = torch.tensor([[-0.6, 0.6], [0.0, 1.0], [1.0, 0.0]])
        off = drive_step(lambda u: z[:1] + u, truth[:1], 2)
        mat, r = fold_repair(x, p, torch.tensor([-1.2, 1.0, -1.0]), off)
        y = z + x @ mat.T
        self.assertEqual(y.argmax(1).tolist(), [0, 1, 0])
        self.assertEqual(r["pins"], 1)
        self.assertTrue(torch.equal(z[1:], y[1:]))

    def test_conflict(self):
        with self.assertRaises(ValueError):
            fold_repair(
                torch.ones(2, 3),
                torch.ones(2, dtype=torch.bool),
                torch.zeros(2),
                torch.ones(2, 1),
            )
