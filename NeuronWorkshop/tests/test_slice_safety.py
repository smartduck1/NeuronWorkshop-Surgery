import tempfile
from pathlib import Path
import unittest
import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import save_file
from neuronkit.graft import Surgery


class Safety(unittest.TestCase):
    def plan(self):
        net = nn.Linear(5, 4)
        return net, Surgery(net).stage("weight", 0, [0], torch.ones(1, 5)).stage(
            "bias", 0, [0], torch.zeros(1)
        )

    def test_rollback_uses_private_snapshot(self):
        m, p = self.plan()
        before = m.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "staged"):
            with p.trial():
                p.edits[0].old.add_(7)
                p.edits[0].ids.fill_(3)
        self.assertTrue(torch.equal(m.weight, before))
        self.assertFalse(p.active)
        with self.assertRaises(ValueError):
            with p.trial():
                pass

    def test_replacement_is_not_overwritten(self):
        m, p = self.plan()
        original = m.weight
        x = original.detach().clone()
        bias = m.bias.detach().clone()
        other = nn.Parameter(torch.full_like(original, 7.0))
        with self.assertRaisesRegex(ValueError, "restoration"):
            with p.trial():
                m.weight = other
        self.assertIs(m.weight, other)
        self.assertTrue((other == 7).all())
        self.assertTrue(torch.equal(original, x))
        self.assertTrue(torch.equal(bias, m.bias))
        self.assertFalse(p.active)

    def test_alias(self):
        m, p = self.plan()
        m.register_buffer("alias", m.weight.detach()[1:], persistent=False)
        with self.assertRaisesRegex(ValueError, "shared"):
            with p.trial():
                pass
        with self.assertRaises(ValueError):
            Surgery(m).stage("bias", 0, [True, 2], torch.zeros(2))

    def test_formats_and_external_digest(self):
        m, p = self.plan()
        with tempfile.TemporaryDirectory() as d:
            for old in (True, False):
                path = Path(d) / str(old)
                ref = p.save(path, legacy=old)
                with Surgery.load(m, path, sha256=ref).trial():
                    self.assertTrue((m.weight[0] == 1).all())
                with self.assertRaisesRegex(ValueError, "digest"):
                    Surgery.load(m, path, sha256="0" * 64)
            with safe_open(path, framework="pt") as f:
                tensors = {k: f.get_tensor(k).clone() for k in f.keys()}
                meta = f.metadata()
            tensors["0.value"].zero_()
            modified = Path(d) / "tampered"
            save_file(tensors, modified, metadata=meta)
            with self.assertRaisesRegex(ValueError, "content"):
                Surgery.load(m, modified)
