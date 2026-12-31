from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from neuronkit.ledger import Ledger


class Index(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        m = nn.Linear(6, 3).eval()
        with torch.no_grad():
            m.weight.zero_()
        self.net = m
        self.db = Ledger.create(m, Path(d.name) / "journal", identity="fixture")

    def add(self, cells, values):
        return self.db.commit(
            {"weight": (cells, torch.tensor(values, dtype=torch.float32))}, "try", unchecked=True
        )

    def test_paths(self):
        d = self.db
        a = self.add([0, 1, 2], [1.0, 1.0, 1.0])
        b = self.add([0, 1], [0.0, -0.0])
        d.rollback()
        c = self.add([0, 2], [3.0, 4.0])
        expected = self.net.weight.detach().clone()
        index = d.index(revision=b, names=["weight", "bias"])
        self.assertEqual(index.total, 5)
        self.assertEqual(index.reversals("weight"), [0])
        self.assertEqual(index.revision, b)
        self.assertEqual(
            index.trace_many("weight", range(18)),
            [d.trace("weight", i, revision=b) for i in range(18)],
        )
        self.assertEqual(index.trace_many("bias", [2, 2]), [[], []])
        window = index.narrow(dict(last_good=d.root_id, first_observed_bad=b))
        self.assertEqual(window["counts"], [3, 2])
        self.assertFalse(window["adjacent"])
        self.assertEqual(window["window"][0]["revision"], a)
        self.assertTrue(torch.equal(self.net.weight, expected))
        self.assertEqual(d.head_id, c)
        with self.assertRaises(ValueError):
            index.between(b, c)
        with self.assertRaises(ValueError):
            index.trace("weight", True)
        with self.assertRaises(ValueError):
            d.index(revision=b, max_events=6)
        with self.assertRaises(TypeError):
            index.sizes["weight"] = 6
        d.checkout(b)
        self.add([0], [9.0])
        self.assertEqual(len(index.trace("weight", 0)), 2)
        self.assertEqual(len(d.index().trace("weight", 0)), 3)

    def test_touched_bytes_even_without_full_digest(self):
        d = self.db
        self.add([1, 2], [1.0, 2.0])
        self.net.weight.data[0, 1] = 3.0
        with self.assertRaisesRegex(ValueError, "bytes"):
            d.index(audit=False)
        with self.assertRaises(ValueError):
            d.index()

    def test_alias_with_different_storage(self):
        import numpy as np

        arr = np.ones(16, dtype=np.float32)
        model = nn.Linear(4, 2, bias=False).eval()
        model.weight = nn.Parameter(torch.from_numpy(arr[2:10]).view(2, 4))
        model.register_buffer("overlap", torch.from_numpy(arr[7:]))
        with tempfile.TemporaryDirectory() as d:
            db = Ledger.create(model, Path(d) / "test", identity="overlap")
            with self.assertRaisesRegex(ValueError, "shared"):
                db.index(names=["weight"])
