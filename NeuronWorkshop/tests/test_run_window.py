import unittest, tempfile, subprocess, os, sys
from pathlib import Path
from neuronkit.campaign import Campaign
from neuronkit.run_window import Step, advance, demo


class Window(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "trials"
        self.journal = Campaign(self.root, {"seed": 115}, create=True)

    def test_stops_before_work_reopens_and_keeps_parent(self):
        t = [0.0]

        def trial():
            t[0] += 5.0
            return {"key": 3}, {"a": b"abc"}

        def follow(item):
            return {"total": item.metrics["key"] + 4}

        todo = [Step("one", {}, trial, 5), Step("two", {}, follow, 3, consume=True)]
        state = advance(self.journal, todo, seconds=9, reserve=2, chain=True, clock=lambda: t[0])
        self.assertEqual(state.next_index, 1)
        self.assertEqual(state.reason, "time reserve")
        self.assertEqual(t[0], 5.0)
        cache = Campaign(self.root, {"seed": 115})
        ok = advance(cache, todo, seconds=9, reserve=2, chain=True, clock=lambda: t[0])
        self.assertEqual(t[0], 5.0)
        self.assertEqual(ok.report()["hits"], 1)
        self.assertEqual(ok.results[-1].metrics, {"total": 7})
        self.assertEqual(len(cache.lineage(ok.head)), 2)
        prior = advance(cache, todo, seconds=9, reserve=2, max_new=0, chain=True)
        self.assertTrue(prior.report()["complete"])
        self.assertEqual(prior.report()["hits"], 2)

    def test_keyboard_interrupt_and_errors(self):
        ot = self.journal.db.head()

        def stop():
            raise KeyboardInterrupt()

        steps = [Step("bad", {}, stop, 1)]
        with self.assertRaises(KeyboardInterrupt):
            advance(self.journal, steps, seconds=20)
        self.assertEqual(self.journal.db.head(), ot)
        for args in [
            dict(seconds=float("nan")),
            dict(seconds=4, max_new=-1),
            dict(seconds=4, reserve=-1),
            dict(seconds=3, cancelled=lambda: 1),
        ]:
            with self.assertRaises(ValueError):
                advance(self.journal, steps, **args)
        self.assertEqual(advance(self.journal, steps, seconds=1).next_index, 0)
        self.assertEqual(
            advance(self.journal, steps, seconds=12, cancelled=lambda: True).reason, "cancelled"
        )
        self.assertEqual(
            advance(self.journal, steps, seconds=12, max_new=0).reason, "new step limit"
        )
        bad = [Step("read", {}, lambda h: {}, 1.0, consume=True)]
        with self.assertRaises(ValueError):
            advance(self.journal, bad, seconds=8, chain=True)
        vals = iter([5.0, 4.0])
        with self.assertRaises(ValueError):
            advance(self.journal, steps, clock=lambda: next(vals), seconds=10)
        self.assertEqual(self.journal.audit()["steps"], 0)

    def test_process_loss_before_or_after_publication(self):
        # Only the disposable child exits abruptly. The parent, real model,
        # package and user files are never edited. Run in an empty directory.
        child = """
import os,sys
from neuronkit.campaign import Campaign
db=Campaign(sys.argv[1],{'seed':115})
publish=db.db.publish
def cut(key,previous):
    if sys.argv[2]=='after':publish(key,previous)
    os._exit(28)
db.db.publish=cut
db.execute('test',{'trial':1},lambda:({'points':31},{'attachment':b'ok'}))
"""
        start = self.journal.db.head()
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        for how in ("before", "after"):
            r = subprocess.run(
                [sys.executable, "-B", "-c", child, str(self.root), how],
                cwd=self.tmp.name,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                timeout=120,
            )
            self.assertEqual(r.returncode, 28, msg=r.stderr.decode(errors="replace")[:200])
            again = Campaign(self.root, {"seed": 115})
            self.assertEqual(again.audit()["steps"], int(how == "after"))
            self.assertEqual(again.db.head() == start, how == "before")
            with again.db.exclusive():
                pass
        z = again.execute("test", {"trial": 1}, lambda: self.fail("replayed committed work"))
        self.assertEqual(z.metrics["points"], 31)
        self.assertEqual(again.read(z, "attachment"), b"ok")

    def test_session_joins_real_choices(self):
        d = self.root.parent / "demo"
        a = demo(d, max_new=1, seconds=48)
        self.assertEqual(a.report()["fresh"], 1)
        b = demo(d, resume=True, seconds=48)
        self.assertTrue(b.report()["complete"])
        self.assertEqual(b.report()["hits"], 1)
        self.assertEqual(b.report()["fresh"], 5)
        again = demo(d, resume=True, seconds=48, max_new=0)
        self.assertEqual(again.report()["hits"], 6)
        self.assertEqual(b.head, again.head)
