import copy, torch, unittest, tempfile
from unittest.mock import patch
from pathlib import Path
from torch import nn
from neuronkit.ledger import Ledger, rows
from wsp_tools.wsp_live_surgery import LiveChain


def observe(net):
    t = int(net[0].weight[0, 0] > 0)
    return [
        dict(
            id="value",
            context="frozen",
            tokenizer="test",
            rubric="sign",
            prompt_ids=[1],
            ids=[t, 2],
            ok=bool(t),
            answer=str(t),
            free=True,
            stop="stop",
        )
    ]


def exact(a, b):
    return all(
        torch.equal(
            t.reshape(-1).view(torch.uint8), b.state_dict()[name].reshape(-1).view(torch.uint8)
        )
        for name, t in a.state_dict().items()
    )


class SparseLedger(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = nn.Sequential(nn.Linear(5, 7), nn.Linear(7, 3)).eval()
        self.base.register_buffer("clock", torch.tensor(0))
        with torch.no_grad():
            self.base[0].weight[0, 0] = -1.0
        self.net = copy.deepcopy(self.base)
        self.disk = Path(self.temp.name) / "archive"
        self.db = Ledger.create(self.net, self.disk, identity="frozen")

    def change(self, t):
        return {"0.weight": ([0], torch.tensor([float(t)]))}

    def commit(self, t):
        return self.db.commit(self.change(t), "point " + str(t), unchecked=True)

    def test_reopen_two_branches(self):
        left = self.commit(0.25)
        c = rows(self.net[0].weight, [0, 2], torch.ones(2, 5))
        d = rows(self.net[1].weight, [4, 1], torch.full((2, 3), 0.05), axis=1)
        right = self.db.commit({"0.weight": c, "1.weight": d}, "depth", unchecked=True)
        changed = copy.deepcopy(self.net)
        self.assertEqual(self.db.rollback(), left)
        self.assertEqual(self.net[0].weight[0, 0], 0.25)
        alternative = self.commit(-0.25)
        self.assertEqual(set(self.db.branches()), {right, alternative})
        self.assertEqual(self.db.trace("0.weight", 0)[1]["before"], 0.25)
        self.assertEqual(
            [v["after"] for v in self.db.trace("0.weight", 0, revision=right)], [0.25, 1.0]
        )
        third = copy.deepcopy(self.base)
        other = Ledger.open(third, self.disk, identity="frozen")
        self.assertTrue(exact(third, self.net))
        with self.assertRaises(KeyError):
            with other.view(right):
                self.assertTrue(exact(third, changed))
                raise KeyError()
        self.assertTrue(exact(third, self.net))
        other.checkout(right)
        self.assertTrue(exact(third, changed))
        with self.assertRaisesRegex(ValueError, "stale writer"):
            self.commit(0.4)
        other.checkout(other.root_id)
        self.assertTrue(exact(third, self.base))
        self.assertTrue(other.verify())

    def test_grades(self):
        a = self.db.commit(self.change(2), "improved", chain=LiveChain(observe))
        with self.assertRaisesRegex(ValueError, "rejected"):
            self.db.commit(self.change(-2), "loss", chain=LiveChain(observe))
        self.assertEqual(self.db.head_id, a)
        self.assertEqual(float(self.net[0].weight.detach()[0, 0]), 2.0)
        self.assertTrue(self.db.history()[0]["evidence"]["accepted"])
        self.assertTrue(self.db.verify())

    def test_rollback_fault(self):
        with self.assertRaises(RuntimeError):
            with self.db.trial(self.change(5)):
                with self.assertRaises(ValueError):
                    self.commit(3)
                raise RuntimeError()
        self.assertTrue(exact(self.net, self.base))
        self.assertTrue(self.db.verify())
        with patch.object(self.db.store, "publish", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError):
                self.commit(2)
        self.assertTrue(exact(self.net, self.base))
        self.assertTrue(self.db.verify())
        self.assertEqual(self.db.head_id, self.db.root_id)

    def test_corruption(self):
        rev = self.commit(0.125)
        obj = self.db.history()[0]["parts"]["0.weight"]
        path = self.db.store.file(obj)
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        clone = copy.deepcopy(self.net)
        with self.assertRaisesRegex(ValueError, "corrupt"):
            self.db.rollback()
        self.assertTrue(exact(clone, self.net))
        self.assertEqual(self.db.head_id, rev)
        third = copy.deepcopy(self.base)
        with self.assertRaises(ValueError):
            Ledger.open(third, self.disk, identity="frozen")
        self.assertTrue(exact(self.base, third))
        path.write_bytes(raw)
        self.assertTrue(self.db.verify())

    def test_untracked(self):
        self.commit(0.5)
        self.net[1].bias.data.add_(1.0)
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            self.db.rollback()
        with torch.no_grad():
            self.net[0].weight[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "modified"):
            self.db.checkout(self.db.root_id)
        with self.assertRaises(ValueError):
            Ledger.open(copy.deepcopy(self.base), self.disk, identity="unexpected")
        with self.assertRaises(ValueError):
            Ledger.open(copy.deepcopy(self.net), self.disk, identity="frozen")

    def test_malformed(self):
        for edit in (
            self.change(-1),
            self.change(float("nan")),
            {},
            {"0.weight": ([1, 1], torch.ones(2))},
        ):
            with self.assertRaises(ValueError):
                self.db.commit(edit, "x", unchecked=True)
        with self.assertRaises(ValueError):
            self.db.commit(self.change(2), "no review")
        with self.assertRaises(ValueError):
            self.db.checkout("../../none")
        self.assertTrue(self.db.verify())

    def test_alias(self):
        x = copy.deepcopy(self.base)
        x[0].register_buffer("shadow", x[0].weight.detach()[0])
        db = Ledger.create(x, self.disk.parent / "other", identity="test")
        with self.assertRaisesRegex(ValueError, "shared"):
            db.commit(self.change(0.5), "x", unchecked=True)

    def test_negative_zero(self):
        x = self.change(-0.0)
        self.db.commit(x, "negative zero", unchecked=True)
        self.assertTrue(torch.signbit(self.net[0].weight[0, 0]))
        self.commit(0.0)
        self.assertFalse(torch.signbit(self.net[0].weight[0, 0]))
        self.db.rollback()
        self.assertTrue(torch.signbit(self.net[0].weight[0, 0]))
