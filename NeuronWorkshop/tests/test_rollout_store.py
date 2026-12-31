from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import torch
from neuronkit.branches import capture, Rollout
from neuronkit.rollout_store import identity
from neuronkit.object_store import Objects


class TestStore(unittest.TestCase):
    def setUp(self):
        z = TemporaryDirectory()
        self.addCleanup(z.cleanup)
        self.root = Path(z.name) / "saved"
        self.m = torch.nn.Linear(4, 4, bias=True).eval()
        self.m.requires_grad_(False)
        self.m.bias.zero_()
        self.m.weight.copy_(torch.eye(4))
        self.x = torch.eye(4)
        self.settings = dict(model="v1", tokenizer="basic", settings=dict(width=4, greedy=True))
        self.binding = identity({"x": self.x}, **self.settings)
        with capture(self.m, [1, 2], stops=[3]) as log:
            self.y = torch.stack([self.m(self.x).argmax(1), self.m(self.x.flip(0)).argmax(1)], 1)
        self.tape = log.close(self.y)

    def test_roundtrip(self):
        stamp = self.tape.store(self.root, binding=self.binding)
        with torch.inference_mode():
            g = Rollout.restore(self.m, self.root, receipt=stamp, binding=self.binding)
        for key, t in self.tape.data.items():
            self.assertTrue(torch.equal(t, g.data[key]))
        self.assertEqual(g.calibration()["changed"], 0)
        q = g.weight[None].repeat(2, 1, 1)
        q[1, 0, 0] = 1.3
        edits = g.scan(q)
        self.assertEqual(edits.step.tolist(), [[-1, -1, -1, -1], [0, -1, -1, -1]])
        self.assertTrue(g.compare(edits, 0, self.y)["matched"])
        self.assertFalse(g.compare(edits, 1, self.y)["earliest_matched"])
        newer = self.y.clone()
        newer[0, 0] = 1
        newer[3, 1] = 1
        self.assertTrue(g.compare(edits, 1, newer)["matched"])
        choice = torch.ones(4, dtype=torch.bool)
        profile = g.limits(q, choice)
        self.assertEqual(profile.stream.tolist(), [-1, 0])
        stored, s, _ = g.constrain(q, choice)
        self.assertTrue((g.scan(stored).step == -1).all())
        with self.assertRaises(FileExistsError):
            g.store(self.root, binding=self.binding)
        with self.assertRaises(ValueError):
            g.compare(edits, 1, newer[:-1])

    def test_mismatch(self):
        stamp = self.tape.store(self.root, binding=self.binding)
        options = dict(binding=self.binding, receipt=stamp)
        for key in (
            identity({"x": self.x.flip(0)}, **self.settings),
            identity({"x": self.x}, **(self.settings | dict(model="v2"))),
            identity({"x": self.x}, **(self.settings | dict(settings=dict(width=5)))),
        ):
            with self.assertRaises(ValueError):
                Rollout.restore(self.m, self.root, receipt=stamp, binding=key)
        with self.assertRaises(ValueError):
            Rollout.restore(self.m, self.root, receipt=self.binding, binding=self.binding)
        with self.assertRaises(ValueError):
            Rollout.restore(self.m, self.root, **options, max_bytes=256)
        self.m.weight[0].neg_()
        with self.assertRaises(ValueError):
            Rollout.restore(self.m, self.root, **options)
        self.m.weight[0].neg_()
        db = Objects(self.root)
        file = db.file(db.record(stamp)["data"])
        file.write_bytes(file.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            Rollout.restore(self.m, self.root, **options)

    def test_checked(self):
        with self.assertRaises(ValueError):
            identity({"x": self.x}, **(self.settings | dict(settings={1: "a"})))
        with self.assertRaises(ValueError):
            self.tape.store(self.root, binding=self.binding, max_bytes=211)
        self.tape.data["hidden"].zero_()
        with self.assertRaises(ValueError):
            self.tape.store(self.root, binding=self.binding)
        self.assertFalse(self.root.exists())
