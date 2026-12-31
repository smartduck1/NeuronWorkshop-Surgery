"""Regression checks for the dependency-free tools, including malformed comparisons."""

import json, unittest, math, copy
from pathlib import Path
from wsp_tools.wsp_chaintrace import split, compare, trace, retain
from wsp_tools.wsp_causebook import analyze


def row(ids, ok, **kwargs):
    x = dict(
        id="c",
        tokenizer="v",
        context="ctx",
        rubric="math",
        prompt_ids=[34],
        ids=ids,
        answer=" ".join(map(str, ids)),
        ok=ok,
        stop="stop",
        free=True,
    )
    x.update(kwargs)
    return x


class Chain(unittest.TestCase):
    def test_first(self):
        self.assertEqual(split([1, 2, 1], [1, 3, 1]), 1)
        self.assertIsNone(split([], []))
        self.assertEqual(split([1], []), 0)

    def test_tail(self):
        p = compare(row([1, 2, 3, 4], True), row([1, 9, 3, 4], False))
        self.assertEqual(p["first"], 1)
        self.assertEqual(p["spans"][-1], ("equal", 2, 4, 2, 4))

    def test_insert(self):
        p = compare(row([7, 7, 8], True), row([7, 7, 7, 8], True))
        self.assertEqual((p["first"], p["rewritten"], p["verdict"]), (2, True, "kept"))

    def test_eos(self):
        p = compare(row([1], True), row([1, 2], False, stop="length"))
        self.assertIsNone(p["left"]["token"])
        self.assertEqual(p["first"], 1)
        p = compare(row([1], True), row([1], False, stop="length"))
        self.assertEqual((p["state"], p["first"]), ("stop", 1))

    def test_review(self):
        p = compare(row([1], True), row([2], None))
        self.assertEqual(p["verdict"], "review")

    def test_no_injections(self):
        a = row([1], True)
        for kw in (
            {"free": False},
            {"tokenizer": "v2"},
            {"rubric": "y"},
            {"context": "g"},
            {"prompt_ids": [99]},
            {"stop": "cancel"},
            {"stop": "length"},
            {"ok": 1},
            {"id": "z"},
            {"ids": [-1]},
            {"pieces": []},
            {"answer": "inconsistent"},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                compare(a, dict(a, **kw))

    def test_nonfinite(self):
        a = row(
            [1],
            True,
            scores=[dict(preferred=1, emitted=1, second=2, k=0, logits=[math.nan, 0])],
        )
        with self.assertRaises(ValueError):
            compare(a, a)

    def test_score(self):
        a = row(
            [1],
            True,
            scores=[dict(preferred=1, emitted=1, second=2, k=0, logits=[3, 2.5])],
        )
        self.assertEqual(compare(a, row([2], False))["left"]["lead"], 0.5)

    def test_branch(self):
        def node(i, p, ok):
            return dict(name=i, parent=p, rows=[row([ord(i)], ok)])

        t = trace(
            [
                node("a", None, True),
                node("b", "a", False),
                node("c", "b", True),
                node("d", "a", True),
                node("e", "c", False),
            ]
        )
        self.assertEqual(t[1]["missing"], ["c"])
        self.assertEqual(t[2]["restored"][0]["first_observed_bad"], "b")
        self.assertEqual(t[3]["first_losses"], {})
        self.assertEqual(t[4]["open_losses"]["c"]["last_good"], "c")
        self.assertEqual(t[4]["first_losses"]["c"]["first_observed_bad"], "b")

    def test_ambiguous_interval(self):
        nodes = [
            dict(name=str(k), parent=str(k - 1) if k else None, rows=[row([k], ok)])
            for k, ok in enumerate([True, None, False])
        ]
        self.assertFalse(trace(nodes)[2]["open_losses"]["c"]["adjacent"])

    def test_malformed(self):
        root = {"name": "a", "parent": None, "rows": [row([1], True)]}
        for nodes in (
            [],
            [root, root],
            [dict(root, parent="x")],
            [dict(root, rows=root["rows"] * 2)],
            [root, dict(root, name="z", parent="a", rows=[row([2], True, id="b")])],
        ):
            with self.assertRaises(ValueError):
                trace(nodes)

    def test_union(self):
        first = {"a": True, "b": False, "c": False}
        second = {"a": False, "b": True, "c": False}
        result = retain([first, second], dict(second, c=True))
        self.assertEqual(result, dict(targets=2, missing=["a"], extra=["c"], review=[]))
        self.assertEqual(retain([first, second], dict(second, a=None))["review"], ["a"])
        with self.assertRaises(ValueError):
            retain([first], {})

    def test_attribution(self):
        screen = {
            "active": ["a28", "m28"],
            "ids": ["c"],
            "rows": [
                dict(
                    mask=s + "0" * 34, margins=[m], choices=[10 if m and m > 0 else 20]
                )
                for s, m in [("00", -1), ("10", 1), ("01", 2), ("11", 0.5)]
            ],
        }
        self.assertEqual(analyze(screen)[0]["cases"]["c"]["state"], "sign reversal")
        altered = copy.deepcopy(screen)
        altered["rows"][2]["margins"][0] = None
        self.assertEqual(analyze(altered)[0]["cases"]["c"]["state"], "prefix changed")

    def test_example(self):
        here = Path(__file__).resolve().parent
        source = here / "example.json"
        if source.exists():
            self.assertEqual(trace(json.loads(source.read_bytes()))[-1]["missing"], [])


if __name__ == "__main__":
    unittest.main()
