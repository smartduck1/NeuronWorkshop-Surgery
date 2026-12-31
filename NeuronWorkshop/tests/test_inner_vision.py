import unittest
from types import SimpleNamespace
import torch
from torch import nn
from neuronkit.inner_vision import Forecast, connect
from neuronkit.optic import Lens
from neuronkit.bilateral import Transition
from neuronkit.photorelay import Contrast, align
from neuronkit.surround import learn, Residual


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Identity()
        self.op = nn.Identity()
        self.cells = nn.Identity()
        self.skip = False
        self.eval()

    def forward(self, v, *, cache=None):
        x = self.input(v)
        self.op(x[..., :2])
        y = x[..., 3:7]
        if not self.skip:
            y = self.cells(y)
        if cache is not None:
            cache.n += x.size(1)
        return SimpleNamespace(out=y, cache=cache)


class Cache:
    def __init__(self, n=0):
        self.n = n

    def get_seq_length(self):
        return self.n


def fixture(skip=False):
    kernel = torch.ones(1, 1, 1, 1)
    camera = Lens(kernel, torch.zeros(1), torch.ones(1, 1))
    eye = torch.eye(4)
    motion = Transition(torch.stack([eye.roll(1, 0), eye.roll(2, 0)]), torch.ones(2, 1, 1))
    unit = Forecast(
        camera,
        motion,
        Contrast(eye),
        torch.eye(2),
        torch.ones(3),
        torch.tensor([0.65, 0.95, 0.5, 0.95, 1.0]),
        skip_idle=skip,
    )
    data = torch.zeros(2, 6, 7)
    data[:, 1] = unit.encode(torch.eye(4)[[0, 2]].reshape(2, 1, 2, 2))
    data[:, 3, 0] = 1
    data[:, 4, 1] = 1
    return unit, data


class VisualTest(unittest.TestCase):
    def test_sensor(self):
        unit, data = fixture()
        root = Toy()
        old = root(data).out
        with connect(root, root.input, root.op, root.cells, unit, binding="pilot"):
            self.assertIn("cells.visual_path.pilot", root.state_dict())
            v = root(data).out
            torch.testing.assert_close(v[:, 1], torch.eye(4)[[0, 2]])
            torch.testing.assert_close(v[:, 3], torch.eye(4)[[1, 3]])
            torch.testing.assert_close(v[:, 4], torch.eye(4)[[3, 1]])
            torch.testing.assert_close(v[:, 5], old[:, 5])
            root.skip = True
            with self.assertRaises(ValueError):
                root(data)
            root.skip = False
            torch.testing.assert_close(root(data).out, v)
        torch.testing.assert_close(root(data).out, old)
        self.assertFalse(root.state_dict())

    def test_caching(self):
        unit, data = fixture(True)
        root = Toy()
        cache = Cache()
        with connect(root, root.input, root.op, root.cells, unit, binding="sensor") as session:
            all_at_once = root(data).out
            a = root(data[:, :1], cache=cache)
            b = root(data[:, 1:3], cache=cache)
            torch.testing.assert_close(torch.cat([a.out, b.out], 1), all_at_once[:, :3])
            order = torch.tensor([1, 1, 0])
            target = Cache(3)
            session.select(cache, order, copy_to=target)
            c = root(data[order, 3:], cache=target)
            self.assertTrue(torch.equal(c.out, all_at_once[order, 3:]))
            self.assertEqual(session.current(target).trace.length, 6)
            self.assertEqual(session.current(cache).trace.length, 3)
            with self.assertRaises(ValueError):
                root(data, cache=Cache(4))
        with self.assertRaises(ValueError):
            session.current(cache)

    def test_idle(self):
        g = torch.Generator().manual_seed(973)
        for skip in (False, True):
            unit, data = fixture(skip)
            x = torch.randn(*data.shape, generator=g) * 0.01
            y = torch.randn(2, 6, 4, generator=g).half()
            v, state = unit(x, data[:, :, :2], y)
            self.assertTrue(torch.equal(y, v))
            self.assertEqual(state.shape, (2, 1, 5))
            self.assertFalse(state.any())
            with self.assertRaises(ValueError):
                unit(x, data[:, :, :2], y, prior=state[:, :0])
            with self.assertRaises(ValueError):
                unit(x, data[:, :, :3], y)
            root = Toy()
            with (
                self.assertRaises(ValueError),
                connect(root, root.op, root.op, root.cells, unit, binding="same"),
            ):
                pass

    def test_anticipation(self):
        unit, data = fixture()
        x = data.clone().requires_grad_(True)
        y, _ = unit(x, data[:, :, :2], torch.zeros(2, 6, 4))
        # Substitute a different frame after the observation. Earlier outputs must not change.
        z = data.clone()
        z[:, 5] = z.flip(0)[:, 1]
        v, _ = unit(z, data[:, :, :2], torch.zeros(2, 6, 4))
        self.assertTrue(torch.equal(y[:, :5], v[:, :5]))
        self.assertTrue(torch.equal(v[:, 5], v[:, 1].flip(0)))
        altered = data.clone()
        altered[:, 1, -3:] *= -1
        v, _ = unit(altered, data[:, :, :2], torch.zeros(2, 6, 4))
        self.assertFalse(v.any())
        with self.assertRaises(ValueError):
            unit(data, data[:, :, :2], torch.zeros(2, 6, 4), max_bytes=1)

    def test_contrast(self):
        g = torch.Generator().manual_seed(871)
        n = 8
        x = torch.eye(n)[:, :, None] * torch.randn(n, 1, 16, generator=g)
        y = torch.randn(n, 6, generator=g)
        result = align(x, y, ridge=0.0001)
        self.assertEqual(result.report["rank"], n)
        self.assertLess(result.report["relative"], 0.0002)
        reader = result.module
        self.assertFalse(reader(x * 0.0 + 0.8).any())
        torch.testing.assert_close(reader(x + 1.0), reader(x))
        torch.testing.assert_close(reader(x * 5.0), reader(x))
        with self.assertRaises(ValueError):
            align(x * 0.0, y)
        with self.assertRaises(ValueError):
            align(x[:1].expand_as(x), y)
        with self.assertRaises(ValueError):
            align(x, y, max_bytes=20)
        with self.assertRaises(ValueError):
            Contrast(torch.eye(2))
        with self.assertRaises(ValueError):
            Contrast(torch.eye(6), band=(1.0, 1.0))

    def test_nuisance(self):
        g = torch.Generator().manual_seed(942)
        a = torch.randn(3, 2, 8, generator=g)
        b = torch.linspace(-1, 1, 25)
        scenes = a[:, :1] + b[:, None] * a[:, 1:]
        result = learn(scenes, 2, steps=3)
        self.assertAlmostEqual(result.report["share"], 1.0)
        layer = result.transform
        self.assertLess(float(layer(scenes).abs().max()), 1.0e-6)
        changed = scenes.clone()
        changed[:, 3] += 5
        self.assertGreater(float(layer(changed)[:, 3].min()), 4.8)
        with self.assertRaises(ValueError):
            learn(scenes, 3)
        with self.assertRaises(ValueError):
            learn(scenes, 1, max_bytes=1)
        with self.assertRaises(ValueError):
            Residual(torch.ones(2, 4))
