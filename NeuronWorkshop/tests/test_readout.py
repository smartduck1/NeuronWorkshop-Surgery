import unittest
import torch
from torch import nn
from neuronkit.readout import Readout, Decisions
from neuronkit.margin import margins


class TestReadout(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(911)

    def rand(self, *s):
        return torch.randn(*s, generator=self.rng, dtype=torch.float64)

    def problem(self, rows, bias=True, zero=False):
        m = nn.Linear(12, 23, bias=bias, dtype=torch.float64).eval()
        h = self.rand(41, 12)
        y = torch.arange(41) % 23
        w = self.rand(7, len(rows), 12)
        b = self.rand(7, len(rows)) if bias else None
        if zero:
            with torch.no_grad():
                m.weight.zero_()
                if bias:
                    m.bias.zero_()
            w.zero_()
            if b is not None:
                b.zero_()
        r = Readout(m, h, y, rows, chunk=3)
        z = r.score(w, b)
        for j in range(len(w)):
            trial = r.plan(m, "", w[j], None if b is None else b[j])
            with trial.trial() as layer:
                logits = layer(h)
                self.assertTrue(torch.equal(z.winner[j], logits.argmax(1)))
                torch.testing.assert_close(
                    z.margin[j], margins(logits, y).double(), rtol=0.00001, atol=0.000005
                )
                torch.testing.assert_close(
                    z.loss[j], torch.nn.functional.cross_entropy(logits, y, reduction="none")
                )
                top = logits.topk(2, dim=1).values
                torch.testing.assert_close(z.top_gap[j], top[:, 0] - top[:, 1])
        self.assertTrue(torch.equal(m(h).argmax(1), r.baseline))
        self.assertTrue(r.check_source(m, h, y))
        pieces = list(r.batches(w, b, batch=4))
        self.assertEqual([i for i, _ in pieces], [0, 4])
        torch.testing.assert_close(torch.cat([x.margin for i, x in pieces]), z.margin)
        stat = z.summarize(y, reference=r.baseline)
        self.assertTrue(torch.equal(stat["correct"], (z.winner == y).sum(1)))
        self.assertTrue(
            torch.equal(stat["correct"], int((r.baseline == y).sum()) + stat["won"] - stat["lost"])
        )

    def test_panel(self):
        for ids in ([0], [18], [0, 1, 2, 20], list(range(1, 23))):
            for bias in (True, False):
                self.problem(ids, bias)

    def test_tie(self):
        self.problem([0, 2, 15], True, True)
        self.problem([4, 7, 14], False, True)

    def test_rank_one(self):
        layer = nn.Linear(12, 23, bias=True, dtype=torch.float64).eval()
        h = self.rand(53, 12)
        r = Readout(layer, h, torch.arange(len(h)) % 23, [2, 3, 10, 11])
        u, v = self.rand(31, 4), self.rand(31, 12)
        dense = r.weight + u[:, :, None] * v[:, None, :]
        a = r.score(dense)
        b = r.rank_one(u, v)
        self.assertTrue(torch.equal(a.winner, b.winner))
        for k in ("margin", "loss", "top_gap"):
            torch.testing.assert_close(getattr(a, k), getattr(b, k))

    def test_stale(self):
        m = nn.Linear(3, 7, bias=False).eval()
        h = self.rand(8, 3).float()
        y = torch.arange(8) % 7
        r = Readout(m, h, y, [1, 5], identity="block")
        with self.assertRaises(ValueError):
            r.check_source(m)
        with self.assertRaises(ValueError):
            r.check_source(m, h + 1.0, y, identity="block")
        with self.assertRaises(ValueError):
            r.check_source(m, h, y.flip(0), identity="block")
        with torch.no_grad():
            m.weight[-1, 0] += 1.0
        with self.assertRaises(ValueError):
            r.plan(m, "", r.weight, identity="block")

    def test_nonfinite_and_bad(self):
        m = nn.Linear(3, 7, bias=False).eval()
        h = self.rand(8, 3).float()
        y = torch.arange(8) % 7
        for rows in ([1, 3, 2], [1, 1], [7], list(range(7))):
            with self.assertRaises(ValueError):
                Readout(m, h, y, rows)
        with self.assertRaises(ValueError):
            Readout(m, h * torch.nan, y, [1])
        r = Readout(m, h, y, [1], loss=False)
        self.assertIsNone(r.score(r.weight[None]).loss)
        with self.assertRaises(ValueError):
            r.score(r.weight[None] * torch.inf)
        with self.assertRaises(ValueError):
            r.score(r.weight[None], torch.ones(1, 1))
        m.register_forward_hook(lambda layer, x, out: out + 1.0)
        with self.assertRaises(ValueError):
            Readout(m, h, y, [1])

    def test_alias_and_copy(self):
        m = nn.Sequential(nn.Linear(3, 7, bias=False)).eval()
        h = self.rand(8, 3).float()
        y = torch.arange(8) % 7
        r = Readout(m[0], h, y, [1])
        self.assertTrue(torch.equal(h, r.hidden))
        h.zero_()
        self.assertNotEqual(float(r.hidden.abs().sum()), 0.0)
        r.hidden[0] = 1.0
        with self.assertRaises(ValueError):
            r.check_source(m[0])

    def test_close(self):
        rows = Decisions(
            torch.tensor([[0, 2], [0, 1], [0, 2]]),
            torch.ones(3, 2),
            None,
            torch.tensor([[0.01, 2.0], [0.2, 0.3], [1.0, 2.0]]),
        )
        q = rows.summarize(torch.tensor([0, 2]), reference=torch.tensor([0, 1]), min_gap=0.1)
        self.assertEqual(q["eligible"].tolist(), [False, False, True])

    def test_scaled(self):
        class Scaled(nn.Linear):
            def __init__(self):
                super().__init__(10, 17, bias=False)
                self.logit_scale = nn.Parameter(torch.linspace(-2.0, 2.0, 17))
                self.logit_scale_factor = 4.0

            def forward(self, h):
                return super().forward(h).float() * (
                    self.logit_scale.float() * self.logit_scale_factor
                )

        class Wrong(Scaled):
            def forward(self, h):
                return super().forward(h) + 1.0

        m = Scaled().eval()
        x = self.rand(18, 10).float()
        y = torch.arange(len(x)) % 17
        r = Readout(m, x, y, [0, 16], token_scale=True)
        z = r.score(r.weight[None])
        self.assertTrue(torch.equal(z.winner[0], m(x).argmax(1)))
        with self.assertRaises(ValueError):
            Readout(Wrong().eval(), x, y, [0, 16], token_scale=True)
        with torch.no_grad():
            m.logit_scale[9] += 1
        with self.assertRaisesRegex(ValueError, "stale"):
            r.check_source(m)

    def test_batch_groups_and_source(self):
        m = nn.Linear(13, 17, bias=True, dtype=torch.float64).eval()
        h = self.rand(23, 13)
        y = torch.arange(23) % 17
        rows = [0, 2, 4, 13]
        dense = self.rand(13, 4, 13)
        bias = self.rand(13, 4)
        plain = Readout(m, h, y, rows, group=0)
        expected = plain.score(dense, bias)
        for k in (1, 3, 8, 16, 64):
            plan = Readout(m, h, y, rows, proof="copy", group=k)
            got = plan.score(dense, bias)
            self.assertLess(plan.calibration_error, 1e-12)
            self.assertTrue(plan.check_source(m, h, y))
            self.assertTrue(torch.equal(got.winner, expected.winner))
            for key in ("margin", "loss", "top_gap"):
                torch.testing.assert_close(getattr(got, key), getattr(expected, key))
        with torch.no_grad():
            m.weight[12, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.check_source(m)
        for opts in (dict(proof=""), dict(group=-1), dict(group=1.5)):
            with self.assertRaises(ValueError):
                Readout(m, h, y, rows, **opts)

    def test_selection_requires_correctness(self):
        # Changed wrong answers are changes only. A protected win is never
        # replaced by wins on unrelated examples.
        a = Decisions(
            torch.tensor([[1, 0, 2], [1, 1, 1], [2, 1, 2]]),
            torch.ones(3, 3),
            None,
            torch.ones(3, 3),
        )
        got = a.summarize(torch.tensor([1, 1, 2]), reference=torch.tensor([1, 2, 0]))
        self.assertEqual(got["won"].tolist(), [1, 1, 2])
        self.assertEqual(got["lost"].tolist(), [0, 0, 1])
        self.assertEqual(got["eligible"].tolist(), [True, True, False])
