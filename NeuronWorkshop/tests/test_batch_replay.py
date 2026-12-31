import unittest
import torch
from neuronkit.batch_replay import calibrate, fingerprint


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(22).view(-1, 2).float()
        self.calls = []

    def direct(self, s):
        self.calls.append(s)
        return {"x": self.x[s]}

    def test_replay(self):
        bad = self.x.clone()
        bad[2, 0] *= 0.995
        plan, d = calibrate("frozen", {"x": self.x}, {"x": bad}, 4)
        self.assertEqual(d["x"]["rows"], [2])
        self.assertEqual(plan.unsafe, (0,))

        def fast(s):
            return {"x": bad[s]}

        r, stats = plan.run("frozen", fast, self.direct, verify_all=False)
        self.assertTrue(torch.equal(r["x"], self.x))
        self.assertEqual(stats["provisional_rows"], 7)
        self.assertEqual(self.calls, [slice(0, 4)])
        bad[10].fill_(99.0)
        z, stats = plan.run("frozen", fast, self.direct, verify_all=False, audit=[2])
        self.assertEqual(stats["forced"], [0, 1, 2])
        self.assertTrue(stats["verified"])
        self.assertTrue(torch.equal(z["x"], self.x))
        self.assertEqual(stats["disagreement"][2]["x"]["rows"], [2])
        _, stats = plan.run("frozen", fast, self.direct)
        self.assertTrue(stats["verified"])
        self.assertEqual(stats["provisional_rows"], 0)
        with self.assertRaises(ValueError):
            plan.run("drift", fast, self.direct)

    def test_signed_zero(self):
        y = self.x.clone()
        y[0, 0] = -0.0
        for v in [y, y[:, 0], y[:, 0:1]]:
            z = v.clone()
            z.view(-1)[0] = 0.0
            p, info = calibrate("c", {"a": v}, {"a": z}, 5)
            self.assertEqual(p.unsafe, (0,))
            self.assertEqual(info["a"]["maximum"], 0.0)
        y.fill_(float("nan"))
        with self.assertRaises(ValueError):
            calibrate("c", {"x": self.x}, {"x": y}, 1)

    def test_id(self):
        x = self.x
        f = lambda v: fingerprint(b"study", {"x": v})
        self.assertEqual(f(x), f(x.clone()))
        for v in (x.T.contiguous().T, x.reshape(22), x.int(), x.flip(0), x[:, 0], x.reshape(2, 11)):
            self.assertNotEqual(f(x), f(v))
        self.assertNotEqual(f(x), fingerprint(b"2", {"x": x}))

    def test_signature(self):
        p, _ = calibrate("test", {"x": self.x}, {"x": self.x}, 8)
        with self.assertRaises(ValueError):
            p.run("test", self.direct, lambda s: {"x": self.x[s].double()})
        with self.assertRaises(ValueError):
            p.run("test", self.direct, self.direct, audit=[-1])
        with self.assertRaises(ValueError):
            calibrate("a", {"x": self.x}, {"x": self.x.T}, 8)
        with self.assertRaises(ValueError):
            calibrate("a", {"x": self.x}, {"x": self.x}, 0)
