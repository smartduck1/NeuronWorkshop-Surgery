from unittest import TestCase
from torch import nn
import torch
from neuronkit.graph_watch import capture, unchanged
from neuronkit.campaign import restored


class GraphWatch(TestCase):
    def test_hook_order_and_cleanup(self):
        layer = nn.Sequential(nn.Linear(4, 3), nn.ReLU()).eval()

        def first(m, inputs, z):
            return z + 1

        def second(m, inputs, z):
            return z * 2

        h = layer[0].register_forward_hook(first)
        k = layer[0].register_forward_hook(second)
        with restored(layer):
            use = layer[0].register_forward_hook(first, always_call=True)
            use.remove()
        with self.assertRaisesRegex(ValueError, "forward_hooks"):
            with restored(layer):
                layer[0]._forward_hooks.move_to_end(h.id)
        h.remove()
        k.remove()
        with self.assertRaisesRegex(ValueError, "pre_hooks"):
            with restored(layer):
                h = layer.register_forward_pre_hook(lambda m, a: a)
        h.remove()

    def test_forward_and_persistence(self):
        a = nn.Linear(3, 2).eval()
        a.register_buffer("store", torch.ones(2))
        trace = capture(a)
        a.forward = lambda x: x
        self.assertEqual(trace.compare(a), {"<root>": ["forward"]})
        del a.forward
        trace.require_same(a)
        with self.assertRaisesRegex(ValueError, "buffer persistence"):
            with unchanged(a):
                a._non_persistent_buffers_set.add("store")
        with self.assertRaisesRegex(ValueError, "training"):
            with unchanged(a):
                a.train()

    def test_ties_registration_and_cycles(self):
        block = nn.Linear(2, 2).eval()
        net = nn.Sequential(block, block)
        snap = capture(net)
        net[1] = nn.Linear(2, 2).eval()
        self.assertIn("module", snap.compare(net)["1"])
        with self.assertRaisesRegex(ValueError, "limit"):
            capture(net, limit=1)
        with self.assertRaisesRegex(ValueError, "cycle"):
            z = nn.Module()
            z.loop = z
            capture(z)

    def test_failed_inner_preserves_outer_receipt(self):
        m = nn.Sequential(nn.Linear(3, 2)).eval()
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with unchanged(m):
                h = m[0].register_forward_hook(lambda m, a, z: z)
                try:
                    raise RuntimeError("intentional")
                finally:
                    h.remove()
