import unittest
import torch
from neuronkit.bilateral import Transition
from neuronkit.contraction import Bounded
from neuronkit.waypoints import Schedule
from neuronkit.chord import Chord, Linked
from neuronkit.optic import Lens
from neuronkit.photorelay import Contrast
from neuronkit.shutters import protocol, cases, witness


class WaypointsTest(unittest.TestCase):
    def test_events(self):
        g = torch.Generator().manual_seed(2369)
        rand = lambda *a: torch.rand(*a, generator=g)
        for n, t, k in [(1, 1, 1), (2, 12, 1), (18, 39, 5)]:
            left = torch.linalg.qr(rand(k, 6, 6)).Q
            right = torch.linalg.qr(rand(k, 4, 4)).Q
            cell = Transition(left, right)
            v = (rand(n, t, k) - 0.9) * 7
            e = (rand(n, t, 1) - 0.8) * 9
            x = rand(n, t, 6, 4)
            init = rand(n, 6, 4)
            e[0, 0] = 1.0e-10
            v[0, 0] = 0.0
            ref = cell(x, e, v, initial=init)
            plan = Schedule(e, v)
            v.zero_()
            e.zero_()
            a = plan.run(cell, x, initial=init)
            b = plan.run(cell, x[plan.locations], initial=init)
            self.assertGreaterEqual(plan.count, 1)
            rows = torch.arange(n)[:, None].expand(n, t)
            times = torch.arange(t).expand(n, t)
            for r in (a, b):
                torch.testing.assert_close(r.gather(rows, times), ref)
                torch.testing.assert_close(r.last(), ref[:, -1])
                self.assertEqual(r.dense_bytes, ref.numel() * ref.element_size())
                with self.assertRaises(ValueError):
                    r.gather(rows - 1, times)
                with self.assertRaises(ValueError):
                    r.gather(rows, times, max_bytes=1)
            with self.assertRaises(ValueError):
                plan.run(cell, x, max_bytes=1)
            with (
                cell.events.register_forward_hook(lambda m, a, v: v),
                self.assertRaises(ValueError),
            ):
                plan.run(cell, x)

    def test_missing(self):
        e = torch.zeros(6, 24, 1)
        eye = torch.eye(3)[None]
        unit = Bounded(eye * 0.3, eye)
        plan = Schedule(e, e)
        v = torch.ones(6, 3, 3)
        t = plan.run(unit, v[:0], initial=v)
        self.assertEqual(t.bytes, 6 * 3 * 3 * 4)
        self.assertTrue(torch.equal(t.last(), v))
        e[0, 11] = 1.0
        u = Schedule(torch.zeros_like(e), e)
        last = u.run(unit, v[:0], initial=v).last()
        self.assertTrue(torch.equal(last[1:], v[1:]))
        torch.testing.assert_close(last[0], v[0] * 0.3)
        with self.assertRaises(ValueError):
            u.run(unit, v)
        with self.assertRaises(ValueError):
            Schedule(e, e + float("nan"))

    def test_link(self):
        g = torch.Generator().manual_seed(421)
        motor = Chord(
            torch.eye(4),
            torch.tensor([[0.0, 1.0]]).repeat(4, 1),
            [[(0, 0), (1, 2)], [(2, 0), (3, 1)]],
        )
        controls = torch.rand(3, 27, 4, generator=g)
        v, state = motor(controls)
        self.assertFalse(v[:, 0].any())
        self.assertFalse(v[:, 1, 0].any())
        torch.testing.assert_close(v[:, 2:, 0], controls[:, 2:, 0] * controls[:, :-2, 1])
        torch.testing.assert_close(v[:, 1:, 1], controls[:, 1:, 2] * controls[:, :-1, 3])
        self.assertEqual(state.shape, (3, 1, 8))
        eye = torch.eye(4)
        sensor = Lens(torch.ones(1, 1, 1, 1), torch.zeros(1), torch.ones(1, 1))
        cell = Bounded(torch.stack([eye.roll(1, 0), eye.roll(2, 0)]), torch.ones(2, 1, 1))
        beam = Linked(
            sensor, cell, Contrast(eye), motor, torch.ones(2), torch.tensor([0.5, 0.9, 1.0])
        )
        x = torch.zeros(3, 27, 6)
        x[:, 0] = beam.encode(eye[:3].view(3, 1, 2, 2))
        y = torch.randn(3, 27, 4, generator=g)
        all_at_once, final = beam(x, controls, y)
        earlier = None
        parts = []
        for s in (slice(0, 1), slice(1, 2), slice(2, 7), slice(7, 27)):
            z, earlier = beam(x[:, s], controls[:, s], y[:, s], prior=earlier)
            parts.append(z)
        torch.testing.assert_close(torch.cat(parts, 1), all_at_once)
        torch.testing.assert_close(earlier, final)
        self.assertEqual(earlier.size(-1), 13)
        instant = Chord(torch.eye(2), torch.tensor([[0.0, 1.0]]).repeat(2, 1), [[(0, 0)]])
        z, no_prior = instant(controls[:, :, :2])
        self.assertEqual(no_prior.shape, (3, 1, 0))
        with self.assertRaises(ValueError):
            Chord(torch.eye(1), torch.tensor([[0.0, 1.0]]), [[(0, -1)]])

    def test_design(self):
        self.assertEqual(len(protocol()), 12)
        for order in ("cover", "before", "after", "sandwich"):
            scenes = cases("test", order)
            self.assertTrue(
                all(r["independent"] != s["independent"] for r, s in zip(scenes[::2], scenes[1::2]))
            )
            for row in scenes:
                who, xy = witness(row["pair"], row["turns"])
                self.assertEqual((row["final_x"], row["final_y"]), xy)
                self.assertEqual(row["survivor"], who)
