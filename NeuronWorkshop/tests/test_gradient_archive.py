from pathlib import Path
import tempfile
import unittest
import torch
from torch import nn
from neuronkit.tailgrad import checked
from neuronkit.ledger import Ledger
from neuronkit.gradient_archive import identity, remember, reopen, patch


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.m = nn.Linear(7, 4, bias=False).half().eval()
        self.x = torch.randint(1, 5, (12, 1, 7)).half() / 8
        self.l = Ledger.create(self.m, Path(tmp.name) / "bank", identity="study")
        self.ctx = identity(dict(logit=2), self.x)
        self.rev = self.l.head_id
        self.bank, self.info = checked(self.m, lambda: self.m(self.x), lambda y: y[:, 0, 2:3])

    def save(self):
        return remember(
            self.l,
            "weight",
            self.bank,
            torch.ones(12),
            parent=self.rev,
            context=self.ctx,
            audit=self.info,
        )

    def book(self):
        return reopen(self.l, self.save(), context=self.ctx)

    def test_reconstruct(self):
        b = self.book()
        self.assertTrue(torch.equal(b.margins, self.bank.scores[:, 0]))
        self.assertTrue(torch.equal(b.audit.scale, self.info.scale))
        self.assertTrue(b.finder.matches(self.m.weight))
        self.assertEqual(self.save(), b.key)
        for i in [0, 4, 11]:
            (w,) = torch.autograd.grad(self.m(self.x[i])[0, 2], self.m.weight)
            self.assertTrue(torch.equal(w, b.reconstruct(i)))
        with self.assertRaises(ValueError):
            b.reconstruct(1, max_bytes=10)

    def test_whole_chain(self):
        old = self.m.weight.detach().clone()
        b = self.book()
        cert = b.propose(self.l, [1, 2], radius=0.125, k=3)
        patchdata, notes = patch(self.l, cert, context=self.ctx, rank=1)
        before = self.m(self.x).detach().clone()
        with self.l.trial(patchdata):
            self.assertEqual(int((old != self.m.weight).sum()), 1)
            self.assertTrue((self.m(self.x)[:, 0, 2] > before[:, 0, 2]).all())
        self.assertTrue(torch.equal(old, self.m.weight))
        self.assertEqual(self.l.head_id, self.rev)
        self.assertEqual(notes["proposal"], cert)
        self.l.commit(patchdata, "test ledger rollback only", unchecked=True, notes=notes)
        with self.assertRaises(ValueError):
            patch(self.l, cert, context=self.ctx)
        with self.assertRaises(ValueError):
            b.propose(self.l, [1], radius=0.125)
        self.l.rollback()
        self.assertEqual(self.l.head_id, self.rev)
        again, _ = patch(self.l, cert, context=self.ctx, rank=1)
        self.assertTrue(torch.equal(again["weight"][1], patchdata["weight"][1]))

    def test_stale(self):
        b = self.book()
        with self.assertRaises(ValueError):
            reopen(self.l, b.key, context=identity(dict(logit=1), self.x))
        with self.assertRaises(ValueError):
            reopen(self.l, b.key, context=self.ctx, max_bytes=100)
        with self.assertRaises(ValueError):
            b.propose(self.l, [1], radius=0.1, engine=self.book().finder)
        with self.assertRaises(ValueError):
            remember(self.l, "weight", self.bank, torch.ones(12), context=self.ctx, parent=b.key)
        with self.assertRaises(ValueError):
            remember(
                self.l,
                "weight",
                self.bank,
                torch.ones(12),
                context=self.ctx,
                parent=self.rev,
                max_bytes=20,
            )
        with self.assertRaises(ValueError):
            remember(
                self.l, "weight", self.bank, -torch.ones(12), context=self.ctx, parent=self.rev
            )
        with torch.no_grad():
            self.m.weight[0, 0] += 2.0
        with self.assertRaises(ValueError):
            reopen(self.l, b.key, context=self.ctx)

    def test_content(self):
        b = self.book()
        saved = self.l.store.record(b.key)
        # Corrupt one factor. HEAD itself is unchanged.
        self.l.store.file(saved["objects"]["source"]).write_bytes(b"stale")
        with self.assertRaises(ValueError):
            reopen(self.l, b.key, context=self.ctx)
        self.assertTrue(self.l.verify())
