import unittest, tempfile, copy, torch
from pathlib import Path
from neuronkit.ledger import Ledger
from wsp_tools.wsp_live_surgery import survival, LiveChain, compare_schedules


def row(name, n, correct, tests=None):
    z = dict(
        id=name,
        context="base",
        tokenizer="int",
        rubric="unit",
        prompt_ids=[1],
        ids=[1, n],
        answer=str(n),
        free=True,
        ok=correct,
        stop="stop",
    )
    if tests is not None:
        z["checks"] = tests
    return z


def grid(cases):
    return {k: [copy.deepcopy(cases) for _ in range(2)] for k in ("solo", "batch")}


class Schedules(unittest.TestCase):
    def test_survival(self):
        a = {"1": {"x": True, "y": False}, "2": {"x": False, "y": False}}
        b = {"1": {"x": False, "y": True}, "2": {"x": True, "y": True}}
        r = survival(a, b)
        self.assertEqual(r["before_all"], 0)
        self.assertEqual(r["after_all"], 1)
        self.assertEqual(r["gains"], ["y"])
        self.assertEqual(r["missing"], ["x"])
        self.assertFalse(r["clear"])
        b["1"]["x"] = True
        r = survival(a, b)
        self.assertTrue(r["clear"])
        self.assertEqual(r["stabilized"], ["x"])
        b["1"]["x"] = None
        self.assertEqual(survival(a, b)["pending"], ["x"])
        for bad in ({}, {"1": {"x": True}}, {"1": {"x": 1, "y": True}, "2": b["2"]}):
            with self.assertRaises(ValueError):
                survival(a, bad)

    def test_strict_union_and_semantics(self):
        a = grid([row("k", 1, True), row("u", 0, False)])
        b = grid([row("k", 2, True), row("u", 4, True)])
        b["batch"][1][0] = row("k", 6, True)
        r = compare_schedules(a, b)
        self.assertTrue(r["eligible"])
        self.assertEqual(r["rewritten"], ["k"])
        self.assertEqual(r["forks"]["2/batch"]["k"]["first"], 1)
        b["batch"][1][0] = row("k", 7, False)
        v = compare_schedules(a, b)
        self.assertEqual(v["missing"], ["k"])
        self.assertEqual(v["consistent_losses"], ["k"])
        self.assertFalse(v["eligible"])
        b["batch"][1][0] = row("k", 2, False)
        with self.assertRaisesRegex(ValueError, "grader"):
            compare_schedules(a, b)
        b["batch"].pop()
        with self.assertRaises(ValueError):
            compare_schedules(a, b)

    def test_partial_function(self):
        a = grid([row("f", 20, False, [False, False]), row("q", 2, False)])
        a["solo"][1][0] = row("f", 21, False, [True, False])
        b = grid([row("f", 22, False, [False, True]), row("q", 3, True)])
        r = compare_schedules(a, b)
        self.assertTrue(r["clear"])
        self.assertEqual(r["input_cases"]["missing"], ["0/f"])
        self.assertFalse(r["eligible"])
        b["solo"][0][1]["prompt_ids"] = [4]
        with self.assertRaisesRegex(ValueError, "prompt"):
            compare_schedules(a, b)

    def test_unknown_and_truncated(self):
        a = grid([row("s", 3, False), row("u", 1, False)])
        b = grid([row("s", 5, None), row("u", 2, True)])
        self.assertFalse(compare_schedules(a, b)["eligible"])
        b = grid([row("s", 5, False), row("u", 2, True)])
        b["solo"][1][0]["stop"] = "length"
        self.assertEqual(compare_schedules(a, b)["pending"], ["s"])


class Connected(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.net = torch.nn.Linear(2, 2, bias=False).eval()
        with torch.no_grad():
            self.net.weight.fill_(-1)
        self.net.register_buffer("count", torch.tensor(0))
        self.original = copy.deepcopy(self.net)
        self.path = Path(self.temp.name)

        def observe(net):
            n = int(net.weight[0, 0].item() > 0)
            return [row("value", n, bool(n))]

        self.chain = LiveChain.scheduled(
            {"solo": observe, "batch": observe}, repeats=3, directory=self.path / "evidence"
        )
        self.session = self.chain.journal(self.net, self.path / "e", identity="v1")
        self.db = self.session.ledger

    def edit(self, x):
        return {"weight": ([0], torch.tensor([float(x)]))}

    def test_end_to_end(self):
        v = self.session.preview(self.edit(1.0), "good")
        self.assertTrue(v["accepted"])
        self.assertEqual(v["runs"], 6)
        self.assertEqual(self.db.head_id, self.db.root_id)
        self.assertEqual(self.net.weight[0, 0], -1.0)
        a = self.session.commit(self.edit(1), "one")
        self.assertFalse(self.session.preview(self.edit(-2), "bad")["accepted"])
        with self.assertRaisesRegex(ValueError, "rejected"):
            self.session.commit(self.edit(-2), "bad")
        self.assertEqual(self.db.head_id, a)
        bad = self.db.commit(self.edit(-2), "diagnostic", unchecked=True)
        fixed = self.session.commit(self.edit(2), "fixed")
        report = self.session.timeline(strict=False)
        self.assertEqual(len(report["runs"]), 6)
        path = report["runs"]["3/solo"]
        self.assertEqual(path[-1]["restored"][0]["first_observed_bad"], bad)
        self.assertEqual(path[-2]["events"][0]["first"], 1)
        self.assertEqual(self.db.head_id, fixed)
        self.assertEqual(self.net.weight[0, 0], 2.0)
        self.assertTrue(self.db.verify())
        saved = self.chain.journal(self.original, self.path / "e", identity="v1", resume=True)
        self.assertEqual(saved.ledger.head_id, fixed)
        self.assertEqual(saved.timeline(), report)

    def test_live_chain(self):
        simple = LiveChain(self.chain.observers["solo"])
        w = self.db.guarded(simple)
        w.commit(self.edit(1), "pass")
        self.assertEqual(len(w.timeline()["runs"]), 2)

    def test_failed_observer_is_quarantined(self):
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            with self.db.trial(self.edit(0.1), audit=False) as net:
                net.count.add_(1)
                raise RuntimeError("observer failed")
        self.assertEqual(self.net.weight[0, 0], -1)
        with self.assertRaisesRegex(ValueError, "invalid"):
            self.db.verify()
        self.assertTrue(Ledger.open(self.original, self.path / "e", identity="v1").verify())

    def test_history_cleanup(self):
        rev = self.session.commit(self.edit(1), "one")

        def fail(model):
            if model.weight[0, 0] > 0:
                raise LookupError("halt")
            return "start"

        with self.assertRaises(LookupError):
            self.db.walk(fail)
        self.assertEqual(self.db.head_id, rev)
        self.assertTrue(self.db.verify())
        self.assertEqual(self.net.weight[0, 0], 1.0)


class Impact(unittest.TestCase):
    def test_groups(self):
        a = grid([row("x", 0, False), row("y", 1, True), row("z", 3, False)])
        b = grid([row("x", 1, True), row("y", 1, True), row("z", 2, False)])
        c = {"x": "p", "y": "p", "z": "q"}
        done = compare_schedules(a, b, clusters=c)
        self.assertEqual(done["cluster_impact"]["paired"]["gained"], ["x"])
        self.assertEqual(done["cluster_impact"]["paired"]["groups"], 2)
        self.assertTrue(done["eligible"])
        b["batch"][0][0] = row("x", 3, None)
        report = compare_schedules(a, b, clusters=c)
        self.assertFalse(report["eligible"])
        u = report["cluster_impact"]
        self.assertEqual(u["status"], "unresolved")
        self.assertEqual(u["lower"]["points"], 0.0)
        self.assertEqual(u["upper"]["gained"], ["x"])
        for z in ({}, {"x": "a"}, {"x": "a", "y": "a", "z": "a"}):
            with self.assertRaises(ValueError):
                compare_schedules(a, b, clusters=z)
