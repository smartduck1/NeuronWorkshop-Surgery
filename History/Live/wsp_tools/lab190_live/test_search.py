"""Degenerate fit, classification, and portable dispatch tests."""

import unittest, json, tempfile, struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import q_repair
from ink_selective import match_b, read_inputs
from repair import repeated
from q_refine import choose_reserve


class FactorTests(unittest.TestCase):
    def test_interaction(self):
        from pinpoint import factors, subsets

        parts = ["a", "b", "c", "d", "e"]

        def measure(g):
            d = 1.0 - 2.0 * ("a" in g and "d" in g)
            return dict(parts=list(g), state="correct" if d > 0 else "rival", margin=d)

        rows = list(map(measure, subsets(parts)))
        self.assertEqual(len(rows), 32)
        result = factors(parts, rows)
        self.assertEqual(result["first_rival_sets"], [["a", "d"]])
        self.assertAlmostEqual(result["attribution"]["a"]["mean"], -1.0)
        self.assertAlmostEqual(result["attribution"]["b"]["mean"], 0)
        with self.assertRaises(ValueError):
            factors(parts, rows[:-1])
        rows[1]["margin"] = None
        self.assertFalse(factors(parts, rows)["attribution"])


def answer(k, ok):
    return dict(
        id=k,
        prompt_ids=[3],
        ids=[2 if ok else 1, 4],
        ok=ok,
        free=True,
        answer="2" if ok else "1",
        stop="stop",
    )


class Search(unittest.TestCase):
    def test_rejected_projection_recovers(self):
        item = lambda k: dict(
            id=k, group="simple", kind="int", expected=2, prompt=k + "?"
        )
        deck = {k: item(k) for k in ("good", "new")}
        a = {k: answer(k, k == "good") for k in deck}
        b = {k: answer(k, k == "new") for k in deck}

        class Weights:
            def persist(self, params, path):
                return "mock"

            def load(self, path):
                return "recovered"

        fake = SimpleNamespace(
            weights=Weights(), run=lambda v, *_: (answer(v["id"], True), {})
        )
        data = {k: dict(old=r["ok"]) for k, r in a.items()}
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(
                q_repair,
                "fit",
                side_effect=[
                    q_repair.FitRejected("disallowed"),
                    ("edit", {"layer": {"stored": {"movement": 0.3}}}),
                ],
            ),
            patch.object(q_repair, "packed", return_value=("key", b"data")),
        ):
            self.assertEqual(
                q_repair.search(fake, deck, a, b, data, Path(t)), "recovered"
            )
            record = json.loads((Path(t) / "frozen.json").read_bytes())
            self.assertEqual(record["selection"], 1)
            self.assertEqual(record["search"][0]["tested"], [])
            self.assertEqual(record["search"][1]["missing"], [])

    def test_unrelated_errors_stop_search(self):
        deck = {
            "key": dict(
                id="key", prompt="test?", group="simple", kind="int", expected=2
            )
        }
        with (
            tempfile.TemporaryDirectory() as t,
            patch.object(q_repair, "fit", side_effect=ValueError("hardware failure")),
        ):
            with self.assertRaisesRegex(ValueError, "hardware failure"):
                q_repair.search(
                    SimpleNamespace(weights=None),
                    deck,
                    {"key": answer("key", True)},
                    {"key": answer("key", False)},
                    {"key": dict(old=True)},
                    Path(t),
                )

    def test_repeated_semantics(self):
        x = dict(id="k", group="bytes", kind="int", expected=2, prompt="test")
        a = answer("k", True)
        self.assertTrue(repeated(x, a, dict(a, answer="**2**", ids=[9, 2, 9, 4])))
        self.assertFalse(repeated(x, a, answer("k", False)))

    def test_gate_solution(self):
        a = np.eye(32, 64, dtype="f")
        left = np.eye(32, dtype="f")
        goal = left * 1.5
        out, stats = match_b(left, goal, a, [(a[:1], 1)], [(a[1:2], 1)], ridge=0.001)
        self.assertLess(stats["gain_error"], 0.002)
        self.assertLess(stats["leak"], 1e-6)
        self.assertAlmostEqual(float(out[1, 1]), 1.0)

    def test_overlap(self):
        a = np.eye(32, 64, dtype="f")
        left = np.eye(32, dtype="f")
        goal = left * 1.5
        _, stats = match_b(left, goal, a, [(a[:1], 1)], [(a[:1], 1)], ridge=0.001)
        self.assertGreater(stats["leak"], 0.4)
        self.assertGreater(stats["gain_error"], 0.4)

    def test_input_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "states"
            raw = b"".join(
                struct.pack("<iii", step, layer, n) + np.zeros((n, 64), "<f4").tobytes()
                for step, n in ((0, 3), (1, 1))
                for layer in (11, 17, 11, 17)
            )
            path.write_bytes(raw)
            data = read_inputs(path, dict(ids=[4, 5], prompt_ids=[1, 2, 3]))
            self.assertEqual(data[11].shape, (4, 2, 64))
            with self.assertRaises(ValueError):
                read_inputs(path, dict(ids=[4, 5], prompt_ids=[1, 2]))

    @unittest.skipUnless(__import__("os").environ.get("CHAIN_REPAIR"), "Requires optional experiment input CHAIN_REPAIR")
    def test_unique(self):
        first = choose_reserve({}, 456)
        second = choose_reserve(first, 456)
        self.assertFalse(
            {v["prompt"] for v in first.values()}
            & {v["prompt"] for v in second.values()}
        )


if __name__ == "__main__":
    unittest.main()
