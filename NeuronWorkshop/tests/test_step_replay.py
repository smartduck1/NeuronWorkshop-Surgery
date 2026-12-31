import unittest
import torch
from torch import nn
from neuronkit.step_replay import capture, capture_many


class Layer:
    def __init__(self):
        self.is_initialized = True
        self.n = 0
        self.values = torch.zeros(4, 3)

    def update(self, k, v):
        self.values.add_(v)
        self.n += 1
        return k, self.values * self.n


class Cache:
    def __init__(self):
        self.layers = [Layer(), Layer()]

    def update(self, key, value, index):
        return self.layers[index].update(key, value)


class Model(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.d = nn.Linear(3, 3)
        self.eval()

    def forward(self, x, *, cache=None, state=None):
        if cache is not None:
            x = cache.update(x, x, self.i)[1] + x
        if state is not None:
            x = x + state[0]["offset"]
        return self.d(x)


class Replay(unittest.TestCase):
    def test_many(self):
        a, b = Model(0), Model(1)
        cache = Cache()
        data = torch.randn(6, 4, 3)
        with capture_many([a, b], visits=(4, 0, 2), cache_slots={"cache": [0, 1]}) as frames:
            self.assertEqual(list(frames), [0, 2, 4])
            with self.assertRaises(TypeError):
                frames[1] = None
            out = [b(a(x, cache=cache), cache=cache) for x in data]
        for i in reversed(frames):
            self.assertTrue(torch.equal(out[i], frames[i].verify()))
        self.assertEqual(cache.layers[0].n, 6)
        size = sum(s.bytes for s in frames.values())
        for cap in (size, size - 1):
            with self.subTest(cap=cap):

                def run():
                    with capture_many(
                        [a, b], visits=[0, 2, 4], max_bytes=cap, cache_slots={"cache": [0, 1]}
                    ):
                        for x in data:
                            b(a(x, cache=cache), cache=cache)

                if cap == size:
                    run()
                else:
                    with self.assertRaisesRegex(ValueError, "budget"):
                        run()
        for visits in ([], [0, 1, 0], [True], [-1], [0, 5]):
            with self.assertRaises(ValueError):
                with capture_many([a], visits=visits):
                    a(data[0])
        self.assertFalse(a._forward_hooks or b._forward_pre_hooks)

    def test_step(self):
        a, b = Model(0), Model(1)
        w = torch.randn(4, 3)
        cache = Cache()
        aux = torch.randn(4, 3)
        with (
            capture([a, b], visit=2, cache_slots={"cache": [0, 1]}) as step,
            torch.inference_mode(),
        ):
            states = []
            for _ in range(6):
                h = a(w, cache=cache)
                states.append(b(h, cache=cache, state=({"offset": aux},)))
        self.assertFalse(a._forward_hooks or b._forward_pre_hooks)
        with self.assertRaises(ValueError):
            step.replay()
        aux.add_(10.0)
        self.assertTrue(torch.equal(step.verify(), states[2]))
        save = b.d.weight.detach().clone()
        with torch.no_grad():
            b.d.weight.mul_(0)
        self.assertFalse(torch.equal(step.replay(), states[2]))
        with torch.no_grad():
            b.d.weight.copy_(save)
        self.assertTrue(torch.equal(step.replay(), states[2]))
        self.assertEqual(cache.layers[1].n, 6)
        self.assertEqual(cache.layers[0].n, 6)

    def test_drift(self):
        p = nn.Linear(3, 3).eval()
        m = nn.Linear(3, 3).eval()
        x = torch.ones(1, 3)
        with capture([m], upstream=[p]) as step:
            y = m(p(x))
        self.assertTrue(torch.equal(step.verify(), y))
        with torch.no_grad():
            p.bias.zero_()
        with self.assertRaises(ValueError):
            step.replay()
        with capture([m]) as step:
            m(x)
        with torch.no_grad():
            m.bias.add_(1)
        with self.assertRaises(ValueError):
            step.verify()

    def test_rejections(self):
        m = Model(0)
        n = Model(1)
        x = torch.randn(4, 3)
        with self.assertRaises(ValueError):
            with capture([m, n]):
                n(m(x) + 3)
        with self.assertRaises(ValueError):
            with capture([m, n]):
                m(x)
        with self.assertRaises(ValueError):
            with capture([m, n], visit=1):
                n(m(x))
        with self.assertRaises(ValueError):
            with capture([m], max_bytes=2):
                m(x)
        with self.assertRaises(ValueError):
            with capture([m]):
                m(x, cache=Cache())
        with self.assertRaises(ValueError):
            with capture([m], upstream=[m.d]):
                pass
        with self.assertRaises(ValueError):
            with capture([m, m]):
                pass
        self.assertFalse(m._forward_hooks or n._forward_pre_hooks)

    def test_hidden_state(self):
        class Volatile(nn.Module):
            def __init__(self):
                super().__init__()
                self.n = 0

            def forward(self, x):
                self.n += 1
                return x + self.n

        v = Volatile().eval()
        with capture([v]) as step:
            v(torch.ones(4, 2))
        with self.assertRaisesRegex(ValueError, "reproduce"):
            step.verify()
        with self.assertRaises(ValueError):
            step.replay()
