import unittest
import torch
from neuronkit.gqa import compile_group
from neuronkit.value_path import connect


class TestValuePath(unittest.TestCase):
    def test_joint(self):
        u = torch.eye(9)
        b = compile_group(
            u[:, :2],
            u[:, 2:4],
            u[:, 4],
            u[:, 5],
            u[:, 6:8],
            head_dim=8,
            queries=4,
            sqk_scale=100.0,
            s_gate_scale=20.0,
        )
        old = b.payload()
        d = connect(b, u[:, 6], u[:, 1], 2, amplitude=0.25)
        self.assertTrue(torch.equal(d.q_proj, b.q_proj) and torch.equal(d.k_proj, b.k_proj))
        self.assertFalse(b.v_proj[2].any())
        self.assertTrue(torch.equal(d.v_proj[2], u[:, 6] * 0.25))
        self.assertTrue(torch.equal(d.o_proj[:, 2::8], u[:, 1, None].expand(-1, 4)))
        self.assertTrue(all(torch.equal(p, old[k]) for k, p in b.payload().items()))
        for j in (0, 1, 8, -1):
            with self.assertRaises(ValueError):
                connect(b, u[:, 6], u[:, 1], j)
        for kw in (
            dict(shares=torch.zeros(4)),
            dict(shares=torch.ones(3)),
            dict(amplitude=1.0e150),
        ):
            with self.assertRaises(ValueError):
                connect(b, u[:, 6], u[:, 1], 2, **kw)
        with self.assertRaises(ValueError):
            connect(d, u[:, 6], u[:, 1], 2)
        r = connect(b, u[:, 6], u[:, 1], 7, shares=torch.tensor([1.0, -1.0, 0.0, 0.0]))
        self.assertTrue(torch.equal(r.o_proj[:, 7], -r.o_proj[:, 15]))
