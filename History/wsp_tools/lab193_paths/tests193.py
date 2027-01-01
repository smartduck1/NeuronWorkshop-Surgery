"""Regression suite for graph constraints, cached branches, rollback and inference. No checkpoint files required."""

from paths193 import *
import unittest
from types import SimpleNamespace
from torch import nn


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.95), requires_grad=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(2560, 1, bias=False)

    def forward(self, h, **kwargs):
        return h * self.scale + self.mlp.down_proj(h)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(3, 2560)
        self.norm = nn.Identity()
        self.layers = nn.ModuleList([Block() for _ in range(36)])

    def forward(self, inputs_embeds, use_cache=False):
        h = inputs_embeds
        for k, l in enumerate(VISITS):
            if k == 8:
                anchor = h
            if k in [8, 28]:
                h = h + anchor
            h = self.layers[l](h, cache=None)
        return h


class Host(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = SimpleNamespace(
            encode=lambda *args, **kwargs: SimpleNamespace(ids=[1])
        )
        self.model = Net()
        self.lm_head = nn.Linear(2560, 10, bias=False)
        self.lm_head.logit_scale = torch.ones(10)
        self.lm_head.logit_scale_factor = 1.0
        self.requires_grad_(False).eval()


def demo(p=()):
    torch.manual_seed(77)
    w = {
        "write": torch.randn(10, 2560),
        "ids": torch.arange(10),
        "photo_center": torch.zeros(1024),
    }
    for a in ["eye", "h03", "h07", "h33", "h55"]:
        n = 1024 if a == "eye" else 2560
        w[a + ".center"] = torch.zeros(n)
        w[a + ".A"] = torch.randn(n, 10)
    return Replay(Host(), w, dict(eye=torch.randn(2, 1024)), p)


class Tests(unittest.TestCase):
    def test_guardrails(self):
        for code in [
            "h33>h33@0.1",
            "h52>h01@0.1",
            "h56>answer@1",
            "eye>h55@nan",
            "eye>h55@-1.1",
            "eye>h55@0",
            "eye>p5@.1",
            "eye>hxx@.2",
        ]:
            with self.assertRaises(ValueError):
                Edge.parse(code)
        for code in [
            "35,0,0,.1",
            "2,-1,0,.2",
            "2,1,1,nan",
            "13,2560,0,.03",
            "9,8,7168,.1",
        ]:
            with self.assertRaises(ValueError):
                WeightEdit.parse(code)
        e = Edge.parse("eye>h03@.4")
        with self.assertRaises(ValueError):
            validate([e, e], {"eye.A": None})
        with self.assertRaises(ValueError):
            validate([e], {})

    def test_restore(self):
        p = [Edge.parse(c) for c in ["eye>h07@.21", "h07>h33@.14", "h33>answer@.1"]]
        r = demo(p)
        for q, n in [
            (p, 0),
            (p[:2], 0),
            (p[:1], 22),
            ([], 48),
            ([Edge.parse("eye>h00@.06")], 55),
        ]:
            a, b, count = r.replay(q)
            self.assertEqual(count, n)
            parity(a, b, *r.full(q))

    def test_cache_guard(self):
        for attack in (
            lambda r: r.source["eye"].add_(1),
            lambda r: r.w["write"].zero_(),
            lambda r: r.history[5].zero_(),
            lambda r: r.kw[8].update(cache=True),
            lambda r: r.m.train(),
            lambda r: r.m.model.layers[4].scale.add_(1),
            lambda r: r.base.update(h00=torch.zeros_like(r.base["h00"])),
        ):
            r = demo()
            attack(r)
            with self.assertRaisesRegex(ValueError, "stale"):
                r.replay([])

    def test_matrix(self):
        r = demo()
        w = r.m.model.layers[13].mlp.down_proj.weight
        edit = WeightEdit.parse("13,0,2,.14")
        r.calibrate(["h07", "h33"], [13])
        self.assertTrue(torch.isfinite(r.predict_weight(edit)).all())
        _, _, n, proof = r.surgery(edit, [])
        self.assertEqual(n, 43)
        self.assertIs(w, r.m.model.layers[13].mlp.down_proj.weight)
        self.assertEqual(proof["logit_error"], 0)
        from unittest.mock import patch

        with patch.object(r, "_suffix", side_effect=RuntimeError("abort")):
            with self.assertRaises(RuntimeError):
                r.surgery(edit, [])
        self.assertIs(w, r.m.model.layers[13].mlp.down_proj.weight)
        r.check()

    def test_gradient(self):
        r = demo()
        r.calibrate(["h07", "h33"])
        p = [Edge.parse("h07>h33@.0001")]
        first, _ = r.predict([p])
        _, z, _ = r.replay(p)
        self.assertLess(float((first[0] - z).abs().max()), 1.0e-4)
        with self.assertRaises(ValueError):
            r.predict([[Edge.parse("h03>h19@.12")]])


if __name__ == "__main__":
    unittest.main()
