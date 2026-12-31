import unittest
import tempfile
from pathlib import Path
import torch
from torch import nn
from neuronkit.campaign import Campaign
from wsp_tools.wsp_live_surgery import LiveChain


def grade(v):
    k = int(v > 0)
    return [
        dict(
            id="row",
            context="x",
            tokenizer="fixture",
            rubric="positive",
            prompt_ids=[3],
            free=True,
            answer=str(k),
            ids=[k],
            ok=bool(k),
            stop="stop",
        )
    ]


def patch(v):
    return {"weight": ([0], torch.tensor([float(v)]))}


class LiveTrials(unittest.TestCase):
    def setUp(self):
        self.base = nn.Linear(2, 1, bias=False).eval()
        with torch.no_grad():
            self.base.weight[0].fill_(-1.0)
        self.log = []

        def check(m):
            value = float(m.weight[0, 0])
            self.log.append(value)
            return grade(value)

        self.obs = check
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        p = Path(self.folder.name)
        self.db = Campaign(p / "trials", dict(v=7), create=True)
        self.session = LiveChain(check).journal(self.base, p / "journal", identity="net")
        self.group = {"one": patch(1), "two": patch(2), "blocked": patch(-2)}
        self.opt = dict(campaign=self.db, protocol=dict(prompt=73))

    def test_one_baseline_and_reopen(self):
        t = self.session.sweep(self.group, **self.opt)
        self.assertEqual(self.log, [-1.0, -1.0, 1.0, 1.0, 2.0, 2.0, -2.0, -2.0])
        self.assertFalse(t["blocked"].passed)
        self.assertTrue(t["one"].passed)
        self.assertEqual(t["two"].public()["gained"], 1)
        self.assertFalse(t["two"].cached)
        self.assertTrue(torch.equal(self.base.weight, -torch.ones(1, 2)))
        again = self.session.sweep(self.group, **self.opt)
        self.assertEqual(len(self.log), 10)
        self.assertTrue(all(row.cached for row in again.values()))
        self.assertEqual(self.db.audit()["steps"], 4)
        self.session.confirm(again["one"], patch(1))
        self.assertEqual(len(self.log), 14)
        with self.assertRaises(ValueError):
            self.session.confirm(again["two"], patch(2))
        self.assertTrue(self.session.ledger.verify())
        self.session.ledger.rollback()
        self.assertTrue(torch.equal(self.base.weight, -torch.ones(1, 2)))

    def test_cache_invalidation(self):
        self.session.sweep(self.group, **self.opt)
        one = self.session.sweep(dict(one=patch(2)), **self.opt)["one"]
        self.assertFalse(one.cached)
        self.session.chain.require_gain = False
        v = self.session.sweep(self.group, **self.opt)
        self.assertTrue(all(not row.cached for row in v.values()))
        v = self.session.sweep(self.group, campaign=self.db, protocol=dict(prompt=77))
        self.assertTrue(all(not row.cached for row in v.values()))
        with self.assertRaises(ValueError):
            self.session.confirm(one, patch(3))
        one.patch["weight"] = "bad"
        with self.assertRaises(ValueError):
            self.session.confirm(one, patch(2))
        with self.assertRaises(ValueError):
            self.session.sweep(self.group, campaign=self.db)
        with self.assertRaises(ValueError):
            self.session.sweep(self.group, audit="endpoints", **self.opt)

    def test_omissions_and_errors(self):
        s = self.session
        with self.assertRaises(ValueError):
            s.sweep(self.group, limit=1)
        with self.assertRaises(ValueError):
            s.sweep([])
        with self.assertRaises(ValueError):
            s.sweep([("same", patch(1)), ("same", patch(2))])
        v = s.sweep(self.group, audit="endpoints")
        self.assertTrue(v["one"].passed)
        with self.assertRaises(ValueError):
            s.confirm(v["blocked"], patch(-2))

        def bad(m):
            if float(m.weight[0, 0]) > 0:
                raise ArithmeticError("bad measurement")
            return self.obs(m)

        s.chain.observe = bad
        with self.assertRaises(ArithmeticError):
            s.sweep(self.group, **self.opt)
        self.assertTrue(s.ledger.verify())
        self.assertTrue(torch.equal(self.base.weight, -torch.ones(1, 2)))
        self.assertEqual(self.db.audit()["steps"], 1)

    def test_schedules(self):
        chain = LiveChain.scheduled({"a": self.obs, "b": self.obs}, repeats=3)
        s = self.session.ledger.guarded(chain)
        proposals = s.sweep(self.group, **self.opt)
        self.assertEqual(len(self.log), 6 * 4)
        s.confirm(proposals["one"], patch(1))
        self.assertEqual(len(self.log), 6 * 6)
        self.assertEqual(len(s.timeline()["runs"]), 6)
