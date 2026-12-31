import tempfile
import unittest
from pathlib import Path
from contextlib import contextmanager
import torch
from torch import nn
from neuronkit.campaign import Campaign, restored, file_id
from neuronkit.graft import Surgery


class DurableTrials(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.root = Path(f.name) / "study"
        self.config = dict(model="private-copy", precision=32, revision="201")
        self.db = Campaign(self.root, self.config, create=True)

    def test_dependency_cache(self):
        count = []

        def sample():
            count.append(1)
            return {"n": 2}, {"numbers": b"ok"}

        a = self.db.execute("prefix", dict(train=1), sample)
        b = self.db.execute("suffix", dict(seed=4), sample, parents={"item": a})
        self.assertFalse(b.cached)
        other = Campaign(self.root, self.config)
        out = other.execute("suffix", dict(seed=4), sample, parents={"item": a})
        self.assertTrue(out.cached)
        self.assertEqual(out.revision, b.revision)
        self.assertEqual(len(count), 2)
        self.assertEqual(other.read(out, "numbers"), b"ok")
        c = other.execute("prefix", dict(train=2), sample)
        next_run = self.db.execute("suffix", dict(seed=4), sample, parents={"item": c})
        self.assertFalse(next_run.cached)
        self.assertEqual(
            [x["revision"] for x in self.db.lineage(next_run.revision)],
            [c.revision, next_run.revision],
        )
        self.assertEqual(self.db.result(a.revision).files, a.files)
        self.assertEqual(len(count), 4)
        self.assertEqual(self.db.audit()["attachments"], 1)
        self.assertEqual(self.db.audit()["steps"], 4)
        with self.assertRaises(ValueError):
            Campaign(self.root, dict(self.config, precision=16))
        with self.assertRaises(ValueError):
            self.db.execute("prefix", dict(train=2), sample, verify=lambda _: False)
        c.metrics["n"] = 4
        with self.assertRaises(ValueError):
            self.db.execute("another", {}, sample, parents={"x": c})

    def test_reject_drift_after_callback_return(self):
        model = nn.Linear(4, 2).eval()

        def bad():
            with restored(model):
                # Correct bytes, wrong variable. Still invalid.
                model.weight = nn.Parameter(model.weight.detach().clone())
                return dict(ok=True)

        with self.assertRaisesRegex(ValueError, "unrestored"):
            self.db.execute("measure", {}, bad)
        self.assertEqual(self.db.audit()["steps"], 0)

        def good():
            with restored(model), Surgery(model).stage("weight", 0, [1], torch.ones(1, 4)).trial():
                return {"ok": True}

        self.assertFalse(self.db.execute("measure", {}, good).cached)
        self.assertEqual(self.db.audit()["steps"], 1)
        with self.assertRaises(ValueError):
            with restored(model):
                model.train()
        model.eval()
        with self.assertRaises(ValueError):
            with restored(model):
                model.weight.detach().zero_()
        with self.assertRaises(ValueError):
            with restored(model, ["absent"]):
                pass

    def test_corruption_and_reject_invalid(self):
        db = self.db
        with self.assertRaises(ValueError):
            db.execute("work", dict(n=float("inf")), lambda: {})
        with self.assertRaises(ValueError):
            db.execute("work", {}, lambda: ({}, dict(empty=b"")))
        with self.assertRaises(ValueError):
            db.execute("work", {}, lambda: db.execute("inner", {}, lambda: {}))
        with self.assertRaises(ValueError):
            db.execute("work", {}, lambda: {"n": 0}, verify=lambda r: r["n"] > 0)
        a = db.execute("work", {}, lambda: ({}, {"a": b"hello"}))
        p = db.db.file(a.files["a"])
        self.assertEqual(a.files["a"], file_id(p))
        p.write_bytes(b"stale")
        with self.assertRaises(ValueError):
            db.read(a, "a")
        with self.assertRaises(ValueError):
            db.audit()
        with self.assertRaises(ValueError):
            db.execute("work", {}, lambda: {})

    def test_cleanup_interruption_and_head(self):
        db = self.db
        prior = db.db.head()

        @contextmanager
        def fault():
            yield
            raise RuntimeError("outer cleanup")

        def measure():
            with fault():
                return {"success": True}

        with self.assertRaisesRegex(RuntimeError, "outer"):
            db.execute("trial", {}, measure)
        self.assertEqual(db.db.head(), prior)
        result = db.execute("trial", {}, lambda: {"success": True})
        self.assertNotEqual(prior, result.revision)
        (self.root / "HEAD").write_text(prior, encoding="ascii")
        with self.assertRaises(ValueError):
            db.refresh()
