"""Offline tests for release evidence, spatial controls, token changes and audio scheduling."""

from audit199 import *
import unittest


class Regression(unittest.TestCase):
    def test_requires_all_rows(self):
        with self.assertRaises(ValueError):
            pairs([dict(current=["a", "b"], candidate=["a"], truth=["a", "c"])])

    def test_regression_detection(self):
        s = pairs(
            [
                dict(
                    current=["correct", "wrong", "a"],
                    candidate=["wrong", "correct", "b"],
                    truth=["correct", "correct", "c"],
                )
            ]
        )
        self.assertEqual(
            (s["lost"], s["gained"], s["before"], s["after"]), (1, 1, 1, 1)
        )

    @unittest.skipUnless((STUDY / "revisions/refine/draft/lock.json").exists(), "Requires optional experiment input revisions/refine/draft/lock.json")
    def test_pairs(self):
        data = validate()["panels"]
        self.assertEqual(data["known"]["before"], 11757)
        self.assertGreater(data["known"]["after"], data["known"]["before"])
        self.assertTrue(all(not s["lost"] for s in data.values()))

    @unittest.skipUnless((STUDY / "final/colors/summary.json").exists(), "Requires optional experiment input final/colors/summary.json")
    def test_mirror(self):
        labels = read(STUDY / "final/colors/summary.json")["examples"]
        for q in labels:
            new = [r["now"][-1] for r in q["labels"]]
            self.assertEqual(new, [s.split()[0] for s in q["pairs"]])
            self.assertEqual(new[::-1], [r["mirror"][-1] for r in q["labels"]])

    @unittest.skipUnless((STUDY / "final/conversation/events.json").exists(), "Requires optional experiment input final/conversation/events.json")
    def test_voice(self):
        rows = read(STUDY / "final/conversation/events.json")
        onset = next(
            e["at"] for e in rows if e["turn"] == 2 and e["event"] == "listening"
        )
        end = next(
            e["at"] for e in rows if e["turn"] == 3 and e["event"] == "interrupt"
        )
        counts = [
            e["frames"]
            for e in rows
            if e["turn"] == 2
            and e["event"] == "partial"
            and e["overlap"]
            and e["receiving"]
            and onset <= e["at"] < end
        ]
        self.assertGreaterEqual(len(set(counts)), 2)
        self.assertFalse(
            any(
                e["event"] == "playing" and e["turn"] == 2 and e["at"] > end
                for e in rows
            )
        )
        self.assertTrue(any(e["event"] == "preview" and e.get("overlap") for e in rows))

    @unittest.skipUnless((STUDY / "final/colors/summary.json").exists(), "Requires optional experiment input final/colors/summary.json")
    def test_color_independence(self):
        report = read(STUDY / "final/colors/summary.json")
        for name, part in report["metrics"].items():
            self.assertGreater(part["trial"], part["shuffled"] * 3)
            self.assertGreater(part["trial"], part["n"] * 0.97)
        self.assertEqual(report["edge_answer_checks"], 288)


if __name__ == "__main__":
    unittest.main()
