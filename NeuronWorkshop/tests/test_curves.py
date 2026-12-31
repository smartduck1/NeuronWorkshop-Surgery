import unittest
import random
import math
import torch
from neuronkit.norm_path import NormPath
from neuronkit.curves import Line, _crossing


class Curved(unittest.TestCase):
    def test_back_and_forth(self):
        # The right choice at both ends is wrong in the middle.
        raw = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.double)
        q = torch.tensor([[0.26, -0.50, 1.0]] * 2, dtype=torch.double)
        t = Line(raw, -0.25 * raw, raw * 0, q, raw.new_ones(2))
        r = t.scan(torch.zeros(2, dtype=torch.long), steps=100)
        self.assertEqual(r.stats["disjoint"], 1)
        self.assertEqual(r.at(0), (True, False))
        self.assertEqual(r.at(100), (True, False))
        self.assertEqual(r.at(50), (False, True))
        self.assertEqual(r.best()["successes"], 1)
        self.assertEqual(
            t.scan(
                torch.zeros(2, dtype=torch.long),
                required=torch.ones(2, dtype=torch.bool),
                steps=100,
            ).best()["status"],
            "blocked",
        )

    def test_mixed_answers(self):
        gen = torch.Generator().manual_seed(148)

        def draw(*s):
            return torch.randn(*s, generator=gen, dtype=torch.double)

        x, z, p, w, r, read, send = (
            draw(72, 27),
            draw(72, 27),
            draw(72),
            draw(72, 5),
            draw(27),
            draw(27, 8),
            draw(27, 5),
        )
        power = p.square() + w.square().sum(1)
        obj = NormPath(x, z, power, w, r, read, send, inner=0.3, post=0.5, final=0.7)
        start = draw(72, 5)
        end = draw(72, 5) * 5
        path = obj.line(end, start=start)
        torch.testing.assert_close(path.relative(0.0), obj.scores(start))
        good = torch.zeros(72, 8, dtype=torch.bool)
        good[torch.arange(72), torch.arange(72) % 8] = True
        good[::2, 3:6] = True
        groups = torch.arange(72) // 3
        groups[groups == 1] = -91
        for margin in (0.0, 0.12):
            trial = path.scan(good, group=groups, margin=margin, steps=219)
            sweep = {t: (ok, lost) for a, b, ok, lost in trial.segments() for t in range(a, b + 1)}
            self.assertEqual(len(sweep), 220)
            for i in range(220):
                alpha = i / 219
                q = path.relative(alpha)
                raw = obj.scores(torch.lerp(start, end, alpha))
                self.assertTrue(torch.equal(q.argmax(1), raw.argmax(1)))
                passed = (
                    q.masked_fill(~good, -torch.inf).amax(1)
                    - q.masked_fill(good, -torch.inf).amax(1)
                ) >= margin
                answer = tuple(bool(passed[groups == j].all()) for j in trial.groups)
                self.assertEqual(trial.at(i), answer)
                self.assertEqual(
                    sweep[i], (sum(answer), sum(t and not a for a, t in zip(answer, trial.must)))
                )

    def test_ties(self):
        a = torch.ones(3, 2, dtype=torch.double)
        q = torch.tensor([[1.0, 0.0, 0.0]] * 3, dtype=torch.double)
        t = Line(a, a * 0, a * 0, q, a[:, 0])
        s = t.scan(torch.tensor([1, 0, 1]), steps=1000000)
        self.assertEqual(s.at(0), (False, True, False))
        self.assertEqual(s.at(556), (False, True, False))
        self.assertEqual(list(s.segments()), [(0, 1000000, 1, 0)])
        self.assertEqual(_crossing(-0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 100, True), ((51, 100),))
        self.assertEqual(_crossing(-0.5, 1.0, 0.0, 1.0, 0.0, 0.0, 100, False), ((50, 100),))

    def test_exhaust_small_grids(self):
        rng = random.Random(6392)
        for count in (1, 2, 7, 64, 273):
            for _ in range(150):
                a, b, c = [rng.uniform(-2.0, 2.0) for _ in range(3)]
                g = rng.uniform(-3.0, 3.0)
                h = rng.uniform(0.001, 5.0)
                q = g * g / h + rng.uniform(0.001, 2.0)
                spans = _crossing(a, b, c, q, g, h, count, False)
                p = {j for i, k in spans for j in range(i, k + 1)}
                expected = {
                    j
                    for j in range(count + 1)
                    for t in [j / count]
                    if a + b * t + c * math.sqrt(q + t * (2 * g + t * h)) >= 0
                }
                self.assertEqual(p, expected)

    def test_invalid(self):
        m = torch.eye(2, dtype=torch.double)
        with self.assertRaises(ValueError):
            Line(m, m, m, m.new_tensor([[1.0, -2.0, 1.0]] * 2), m[:, 0] + 1)
        l = Line(m, m, m, m.new_tensor([[1.0, 0.0, 0.0]] * 2), m[:, 0] + 1)
        for config in (
            dict(steps=0),
            dict(steps=True),
            dict(required=m),
            dict(group=m),
            dict(max_bytes=3),
            dict(margin=-0.1),
            dict(steps=10**11),
        ):
            with self.assertRaises(ValueError):
                l.scan(torch.arange(2), **config)
