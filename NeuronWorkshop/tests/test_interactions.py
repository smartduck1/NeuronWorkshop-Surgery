"""Real add/undo operations on CPU tensors. Each trial uses two complete observer passes."""

import unittest, tempfile, json
from pathlib import Path
from test_live import sample
from test_tx import (
    model,
    values,
    same,
    score,
    delta,
    WeightVersionTree,
    CandidateDirection,
    logits,
)
from wsp_tools.wsp_live_surgery import LiveChain, prefix_leads, decision


def observe(m):
    w = score(m)
    return [
        sample("old", 1 if w < 1.2 else 3, w < 1.2),
        sample("new", 4 if w > 0.7 else 5, w > 0.7),
    ]


def parts(names, amounts):
    return [CandidateDirection(n, [delta(amplitude=x)]) for n, x in zip(names, amounts)]


class Effects(unittest.TestCase):
    def setUp(self):
        self.model = model()
        self.initial = values(self.model)
        self.tree = WeightVersionTree(self.model, chain=LiveChain(observe))

    def test_interaction(self):
        candidates = parts(["a", "b", "c"], [1.0, 1.0, 5.0])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "evidence.json"
            r, fix = self.tree.isolate_edits(candidates, destination=dest)
            self.assertEqual(r, json.loads(dest.read_bytes()))
        self.assertEqual(self.tree.head_id, "c0_base")
        self.assertTrue(r["exhaustive"])
        self.assertEqual(r["tested"], 7)
        self.assertEqual(r["winner"]["parts"], ["a", "b"])
        self.assertIn(["a", "b"], r["interactions"]["new"][0]["minimal_observed"])
        self.assertEqual(r["interactions"]["old"][0]["minimal_observed"], [["c"]])
        self.assertTrue(same(self.model, self.initial))
        self.assertEqual(fix[0].lora_A.shape, (2, 2))
        self.tree.commit_deltas("recovered", fix)
        self.assertTrue(all(r["ok"] for r in observe(self.model)))
        self.tree.rollback()
        self.assertTrue(same(self.model, self.initial))

    def test_harmful(self):
        r, fix = self.tree.isolate_edits(parts(["broken"], [9.0]))
        self.assertIsNone(fix)
        self.assertTrue(same(self.model, self.initial))

    def test_kl(self):
        r, fix = self.tree.isolate_edits(
            parts(["change"], [2.0]), anchor_fn=logits, max_kl=0.0
        )
        self.assertIsNone(fix)
        self.assertGreater(r["trials"][0]["guard"]["peak"], 0.0)

    def test_budget(self):
        r, fix = self.tree.isolate_edits(
            parts("abcd", [1.0] * 4), scales=(1.0, 0.5), budget=4
        )
        self.assertEqual(r["tested"], 4)
        self.assertFalse(r["exhaustive"])
        self.assertTrue(same(self.model, self.initial))

    def test_abort(self):
        def crash(m):
            if score(m) > 0.3:
                raise RuntimeError("fault")
            return observe(m)

        self.tree.chain = LiveChain(crash)
        with self.assertRaises(RuntimeError):
            self.tree.isolate_edits(parts(["bad"], [2.0]))
        self.assertTrue(same(self.model, self.initial))

    def test_invalid(self):
        for labels in ("aa", ""):
            with self.assertRaises(ValueError):
                self.tree.isolate_edits(parts(labels, [1.0, 1.0]))
        self.tree.chain = None
        with self.assertRaises(ValueError):
            self.tree.isolate_edits(parts("a", [1.0]))

    def test_no_full_union(self):
        def exclusive(m):
            w = score(m)
            return [sample("p", int(w > 0.6), w > 0.6), sample("q", int(w < 0), w < 0)]

        self.tree.chain = LiveChain(exclusive)
        r, fix = self.tree.isolate_edits(parts("ab", [2.0, -2.0]))
        self.assertIsNone(fix)
        self.assertEqual(r["observed_gains"], ["p", "q"])

    def test_prefix_only(self):
        def make(t, margins):
            a = sample("test", t, True)
            a["ids"] = [1, t, 5]
            a["scores"] = [
                dict(k=k, preferred=v, second=13, emitted=v, logits=[s, 0.0])
                for k, (v, s) in enumerate(zip(a["ids"], margins))
            ]
            return a

        a = make(3, [0.4, 0.2, 0.2])
        b = make(3, [0.02, 0.2, 0.2])
        c = make(4, [0.39, 0.01, 0.001])
        self.assertEqual(prefix_leads(a, b)["weakest"]["position"], 0)
        self.assertEqual(prefix_leads(a, c)["count"], 1)
        self.assertFalse(prefix_leads(a, c)["watch"])
        self.assertIn("test", decision([a], [b])["near_ties"])
        self.assertFalse(decision([a], [b])["missing"])


if __name__ == "__main__":
    unittest.main()
