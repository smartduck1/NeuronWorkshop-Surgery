"""Isolate retrieval interventions from model generation."""

import unittest
import torch
from neuronkit import reveal


class MemoryExchange(unittest.TestCase):
    def test_rotating_axes(self):
        for label in ("fit", "tune", "reserved", "negation"):
            for depth, seq in enumerate(("plain", "turn", "two")):
                rows = reveal.cases(label, seq)
                self.assertEqual(len(rows) % 8, 0)
                for i, r in enumerate(rows):
                    other = rows[r["peer"]]
                    self.assertEqual(
                        (r["prefix"], r["suffix"], r["concealed"], i),
                        (other["prefix"], other["suffix"], other["concealed"], other["peer"]),
                    )
                    axis = r["mask"] // 2
                    self.assertEqual(r["concealed"], (r["x"], r["y"])[axis] == r["mask"] % 2)
                    self.assertEqual(r["different"], r["axis"] == (axis + 1 + depth) % 2)
                    self.assertEqual(r["truth"] == r["alternate"], not r["different"])
                    self.assertEqual(r["frame"] // 4, other["frame"] // 4)
                    self.assertNotEqual(r["frame"], other["frame"])

    def test_equivariant_index(self):
        rows = reveal.cases("tune", subjects=2)
        index = torch.randperm(len(rows), generator=torch.Generator().manual_seed(12))
        ix = reveal.local(rows, index)
        self.assertEqual(index[ix].tolist(), [rows[i]["peer"] for i in index])
        with self.assertRaises(ValueError):
            reveal.local(rows, index[1:])
        with self.assertRaises(ValueError):
            reveal.local(rows, torch.tensor([2, 2]))
        with self.assertRaises(ValueError):
            reveal.local(rows, index - 1)

    def test_intervention(self):
        x = torch.arange(24).view(4, 2, 3)
        order = torch.tensor([1, 0, 3, 2])
        move = torch.nn.Identity().eval()
        for copy in (True, False):
            with reveal.exchange(move, order, copy=copy) as q:
                for i in range(5):
                    y = move(x + i)
                    self.assertTrue(torch.equal(y, (x if copy else x[order]) + i))
                self.assertEqual(q["calls"], 5)
            self.assertIs(move(x), x)
        with self.assertRaises(ValueError):
            with reveal.exchange(move, order):
                pass
        with self.assertRaises(ValueError):
            with reveal.exchange(move, order):
                move(x[:2])
        self.assertFalse(move._forward_hooks)

    def test_strict_groups(self):
        rows = reveal.cases("tune", "turn")
        yes = [r["truth"] for r in rows]
        alt = [r["alternate"] for r in rows]
        report = reveal.audit(rows, yes, yes, alt, remove=alt)
        for v in report.values():
            self.assertEqual(v["groups"], len(rows) // 8)
            self.assertEqual(v["groups"], v["both_directions"])
            self.assertEqual(v["dependent"], v["groups"])
            self.assertEqual(v["removed"], v["total"] // 2)
        sham = yes.copy()
        j = next(i for i, r in enumerate(rows) if r["concealed"])
        sham[j] = "wrong"
        v = reveal.audit(rows, yes, sham, alt)["hidden"]
        self.assertEqual(v["eligible_groups"], v["groups"] - 1)
        self.assertEqual(v["both_directions"], v["groups"] - 1)
        self.assertEqual(v["copied_changes"], 1)
        a = reveal.audit(rows, yes, yes, yes)
        for v in a.values():
            self.assertEqual(v["both_directions"], 0)
        with self.assertRaises(ValueError):
            reveal.audit(rows, yes, yes, alt[:8])
        rows[j]["peer"] = j
        with self.assertRaises(ValueError):
            reveal.audit(rows, yes, yes, alt)
