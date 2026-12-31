import unittest
import torch
from torch.nn import functional as F
from neuronkit.optic import learn, Lens
from neuronkit.bilateral import learn as train


class CameraTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(23889)
        self.x = torch.randn(64, 2, 12, 15, generator=g)
        self.kernel = torch.randn(29, 2, 3, 3, generator=g)

    def test_compiled_projection(self):
        for goal in ("feature", "image"):
            with self.subTest(goal=goal):
                result = learn(self.x[:40], self.kernel, 18, goal=goal, batch=11)
                layer = result.lens
                x = self.x[40:].requires_grad_()
                bank = F.conv2d(x - layer.center[:, None, None], self.kernel, stride=3)
                external = bank.flatten(2).transpose(1, 2).double() @ result.mixing.T
                compact = layer(x)
                torch.testing.assert_close(compact, external.float(), atol=2.0e-5, rtol=2.0e-5)
                restore = layer.restore(compact, 4)
                self.assertEqual(list(compact.shape), [24, 20, 18])
                self.assertLess(float((restore - x).detach().abs().max()), 2.0e-5)
                (restore**2).mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm() > 0)
                self.assertTrue(all(not v.requires_grad for v in layer.buffers()))

    def test_partial(self):
        layer = learn(self.x, self.kernel, 5)
        self.assertEqual(layer.report["patches"], 64 * 20)
        cam = layer.lens
        actual = (cam.restore(cam(self.x), 4) - self.x).double().norm()
        centered = (self.x.double() - self.x.double().mean((0, 2, 3))[:, None, None]).norm()
        self.assertAlmostEqual(float(actual / centered), layer.report["relative_rms"], places=6)
        with self.assertRaises(ValueError):
            cam(self.x[:, :, :11])
        with self.assertRaises(ValueError):
            cam.restore(cam(self.x), 6)
        with self.assertRaises(ValueError):
            cam.restore(cam(self.x).half(), 4)

    def test_guard(self):
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel, 7, max_bytes=1)
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel, 19)
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel[:1] * 0.0, 1)
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel, 8, goal="identity")
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel, 8, equalize=float("nan"))
        with self.assertRaises(ValueError):
            learn(self.x, self.kernel, 8, ridge=0.0)
        with self.assertRaises(ValueError):
            Lens(self.kernel, torch.ones(2), torch.ones(29, 12))

    def test_gram(self):
        g = torch.Generator().manual_seed(139)

        def sample(*a):
            return torch.randn(*a, dtype=torch.double, generator=g)

        for p, q in [(5, 11), (14, 3), (1, 4), (6, 6)]:
            x = sample(65, p, q)
            y = torch.linalg.qr(sample(p, p)).Q @ x @ torch.linalg.qr(sample(q, q)).Q
            out = train(
                x[:48],
                torch.zeros(48, dtype=torch.long),
                y[:48],
                steps=1,
                restarts=1,
                storage=torch.double,
                gram=True,
            )
            proposal = out.left[0] @ x[48:] @ out.right[0]
            torch.testing.assert_close(proposal, y[48:], atol=1.0e-10, rtol=1.0e-10)
        with self.assertRaises(ValueError):
            train(x, torch.zeros(65, dtype=torch.long), y, gram=1)
