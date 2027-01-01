"""Negative controls for score equivalence, rounded preservation, and evidence identity."""

import unittest, json, tempfile
from pathlib import Path
import numpy as np
from q_native import rounded, asbf, payload, matrices
from q_repair import fit_factor
from ink_native import capture
from live_results import panel, mark, MODES, digest, write_evidence, verify_evidence
from run_live import cohort
from test_live import sample


class Algebra(unittest.TestCase):
    def test_preservation(self):
        rng = np.random.default_rng(3101)
        a = rounded(rng.normal(size=(5, 19)))
        b = rounded(rng.normal(size=(11, 5)))
        other = a * 0.02
        protect = rng.normal(size=(6, 19))
        gain = rng.normal(size=(3, 19))
        cooked, stats = fit_factor(a, b, other, b, protect, gain)
        self.assertLess(stats["ideal"]["protected"], 1e-9)
        self.assertLess(stats["stored"]["protected"], 0.02)
        self.assertLess(stats["stored"]["remaining"], 0.02)
        self.assertTrue(np.array_equal(cooked, rounded(cooked)))

    def test_singular(self):
        a = np.eye(4)
        with self.assertRaises(ValueError):
            fit_factor(a, a, a, a, a, a)
        with self.assertRaises(ValueError):
            fit_factor(a, a, a, a, a, a * np.nan)

    def test_bf16(self):
        v = np.array([1 + 1 / 256, 1 + 3 / 256], dtype="float32")
        self.assertEqual(rounded(v).tolist(), [1.0, 1 + 1 / 64])
        with self.assertRaises(ValueError):
            asbf(np.array([np.nan]))
        with self.assertRaises(ValueError):
            payload({})

    def test_invalid_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t"
            path.write_bytes(b"\0" * 128)
            with self.assertRaises(ValueError):
                matrices(path, dict(ids=[3], prompt_ids=[1]))
            with self.assertRaises(ValueError):
                capture(path, 0, -1)


class Grading(unittest.TestCase):
    def test_meaning(self):
        case = dict(
            id="x",
            group="triple",
            kind="int",
            expected=28,
            prompt="How many ordered triples (a,b,c) of positive integers satisfy a + b + c = 9?",
        )
        for v in ("28", "**28**", "C(8,2) = 28", "<answer>28</answer>"):
            self.assertTrue(mark(case, v, "stop")["ok"])
        for v in ("C(8,3) = 28", "28 or 27", "282", "wrong 28"):
            self.assertFalse(mark(case, v, "stop")["ok"])
        self.assertFalse(mark(case, "28", "length")["ok"])

    def test_time(self):
        item = dict(
            id="clock",
            kind="int",
            group="time",
            prompt="A clock reads 22:57. What is the minute field after 80 minutes?",
            expected=17,
        )
        grade = mark(item, "00:17", "stop")
        self.assertTrue(grade["ok"])
        self.assertFalse(grade["recorded"] or grade["strict"])
        for bad in ("22:17", "00:16", "00:17 or 01:17", "24:17", "-00:17"):
            self.assertFalse(mark(item, bad, "stop")["ok"])
        self.assertFalse(mark(item, "00:17", "length")["ok"])
        self.assertFalse(
            mark(dict(item, prompt=item["prompt"] + " and 2 hours"), "00:17", "stop")[
                "ok"
            ]
        )
        self.assertTrue(
            mark(
                dict(
                    item,
                    prompt="At 10:57 PM, start an 80-minute timer. What is the minutes part?",
                ),
                "00:17",
                "stop",
            )["ok"]
        )

    def test_unit(self):
        case = dict(
            id="x",
            group="bytes",
            kind="int",
            expected=1025,
            prompt="How many bytes are in 1 KiB plus 1 bytes?",
        )
        self.assertTrue(mark(case, "1,025 bytes", "stop")["ok"])
        for v in ("1025 kg", "1,02,5 bytes", "025", "1025 bytes or 0"):
            self.assertFalse(mark(case, v, "stop")["ok"])

    def test_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p"
            item = dict(id="q", group="numbers", prompt="2+3?", kind="int", expected=5)
            for obj in [
                [item, dict(item, id="dup")],
                [item, item],
                [dict(item, expected=True)],
                [dict(item, prompt="<|bad|>")],
            ]:
                path.write_text(json.dumps(obj))
                with self.assertRaises(ValueError):
                    cohort(path)
            path.write_text(json.dumps([item]))
            self.assertEqual(list(cohort(path)), ["q"])

    def test_integrity(self):
        item = dict(id="x", group="sum", kind="int", expected=5, prompt="2+3?")

        def row(t):
            return dict(
                sample("x", t, t == 5, rubric=digest(["reviewed-clock-190", item])),
                reason="correct" if t == 5 else "wrong",
                strict=t == 5,
                recorded=t == 5,
                limit=48,
                pieces=[str(t), "end"],
            )

        groups = {name: [[row(t)], [row(t)]] for name, t in zip(MODES, [4, 5, 5])}
        deck = {"x": item}
        z = panel(deck, groups)
        self.assertTrue(z["summary"]["eligible"])
        self.assertEqual(z["summary"]["scores"], [0, 1, 1])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "receipt.gz"
            blob = dict(
                version=1,
                model="inkling",
                source={},
                panels={"dev": dict(cases=deck, groups=groups)},
            )
            write_evidence(p, blob)
            self.assertEqual(verify_evidence(p)["status"], "passes measured panel")
            with self.assertRaises(ValueError):
                verify_evidence(p, "bad")
        groups["base"][0][0]["ok"] = True
        with self.assertRaises(ValueError):
            panel(deck, groups)


if __name__ == "__main__":
    unittest.main()
