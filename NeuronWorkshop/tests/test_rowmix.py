from neuronkit.rowmix import row_mix
import unittest, torch


class Mixing(unittest.TestCase):
    def setUp(self):
        self.start = torch.tensor([[0.0, 0.0, -50.0], [0.0, 0.0, -50.0]])
        self.a = torch.tensor([[20.0, 0.0, 0.0], [0.0, 0.0, -30.0]])
        self.b = torch.tensor([[0.0, 0.0, -10.0], [0.0, 18.0, -45.0]])
        self.x = torch.eye(3)[:2].repeat(2, 1, 1)
        self.q = torch.eye(3)[2:]

    def test_pick_independent_rows(self):
        a, r = row_mix(
            self.start, [self.a, self.b], self.q, self.x, torch.tensor([0, 1])
        )
        self.assertEqual([v["candidate"] for v in r], [0, 1])
        self.assertTrue((self.q @ a.T <= -16).all())
        self.assertTrue((a[:, :2].diag() >= 9).all())

    def test_weak_second_view(self):
        self.x[1, 0] = 0.0
        a, r = row_mix(self.start, [self.a], self.q, self.x, torch.tensor([0, 1]))
        self.assertTrue(torch.equal(a, self.start))

    def test_unsafe_fallback(self):
        with self.assertRaises(ValueError):
            row_mix(
                self.start,
                [self.b],
                self.q,
                self.x,
                torch.tensor([0, 1]),
                ceiling=-75.0,
            )

    def test_no_class(self):
        a, r = row_mix(self.start, [self.a], self.q, self.x, torch.tensor([0, 0]))
        self.assertEqual(r[1]["candidate"], -1)
