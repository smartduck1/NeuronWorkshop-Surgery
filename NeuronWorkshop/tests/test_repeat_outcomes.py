import unittest
from neuronkit.repeat_outcomes import compare, Answer
from wsp_tools.wsp_live_surgery import LiveChain


class TestRepeats(unittest.TestCase):
    def test_reordered_risks(self):
        good, bad, unknown = (
            Answer("ok", True),
            Answer("no", False, True),
            Answer("unfinished", None, False),
        )
        a = dict(A=good, B=good, C=bad, D=unknown, E=good)
        b = dict(D=good, C=good, B=bad, A=good, E=Answer("also ok", True))
        c = dict(E=Answer("fine", True), A=unknown, B=bad, C=good, D=unknown)
        z = LiveChain.compare_runs([a], [b, c])
        s = z.summary()
        self.assertEqual((s["strict_risk"], s["strict_gain"], s["correct_rewrites"]), (2, 1, 1))
        self.assertEqual(
            [r.status for r in z.cases],
            [
                "unresolved_risk",
                "confirmed_loss",
                "confirmed_gain",
                "intermittent_gain",
                "preserved",
            ],
        )
        self.assertNotIn("unfinished", str(s))
        self.assertEqual(
            [(j["key"], j["trial"], j["signal"]) for j in z.failures()],
            [("A", 1, "0"), ("B", 0, "1")],
        )

    def test_all_states(self):
        import itertools

        records = []
        for row in itertools.product((True, False, None), repeat=4):
            trials = [{"x": Answer("x", r)} for r in row]
            s = compare(trials[:2], trials[2:]).summary()
            self.assertEqual(s["prior_any"] - s["strict_risk"] + s["strict_gain"], s["later_all"])
            self.assertEqual(
                s["status"].get("confirmed_loss", 0), int(row == (True, True, False, False))
            )
            records.extend(s["status"])
        self.assertEqual(len(set(records)), 9)

    def test_misalignment(self):
        a = {"x": Answer("v", True)}
        for row in ({"y": a["x"]}, {"x": False}, {}):
            with self.assertRaises(ValueError):
                compare([a], [row])
        with self.assertRaises(ValueError):
            compare([], [a])
        with self.assertRaises(ValueError):
            Answer("x", 1)
