import torch, unittest
from neuronkit.storage_audit import inspect


class Transfer(unittest.TestCase):
    def test_packet(self):
        x = torch.rand(11, 49, 48)
        scale = 0.015506525
        written = (x * scale).half()
        actual = written.float() / scale
        r = inspect(x, actual, storage=torch.float16, scale=scale, packet=written)
        self.assertTrue(r.bits_equal.all())
        self.assertTrue(r.matching_packet.all())
        self.assertEqual(r.summary()["other_elements"], 0)
        actual[2, 3, 4] += 0.01
        r = inspect(x, actual, storage=torch.float16, scale=scale)
        self.assertEqual(r.summary()["accounted"], 10)
        self.assertEqual(r.summary()["other_elements"], 1)
        self.assertGreater(r.summary()["residual"], 0.009)
        self.assertIsNone(r.matching_packet)

    def test_sign(self):
        x = torch.tensor([[-0.0, 0.0]])
        y = torch.tensor([[0.0, 0.0]])
        r = inspect(x, y, storage=torch.float16)
        self.assertTrue(r.decoded_equal[0])
        self.assertFalse(r.bits_equal[0])
        r = inspect(
            x, y, storage=torch.float16, endpoint=torch.ones_like(x), endpoint_formula="subtract"
        )
        self.assertTrue(r.bits_equal[0])

    def test_passthrough(self):
        f = torch.tensor([[0.0, -0.0, 0.25]]).half()
        v = torch.tensor([[-0.0, 0.0, 0.2]]).float()
        want = f.clone()
        want[0, 2] = 0.2
        r = inspect(v, want.float(), storage=torch.float16, packet=want, previous=f)
        self.assertTrue(bool(r.bits_equal and r.matching_packet))

    def test_bad(self):
        a = torch.ones(3, 4)
        for cfg in [
            dict(max_bytes=10),
            dict(scale=0.0),
            dict(scale=1.0e-90),
            dict(scale=1.0e40),
            dict(packet=a),
            dict(previous=a),
            dict(endpoint_formula="subtract"),
            dict(endpoint=3),
        ]:
            with self.assertRaises(ValueError):
                inspect(a, a, storage=torch.float16, **cfg)
