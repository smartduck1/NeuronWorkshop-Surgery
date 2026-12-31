import unittest
from neuronkit.request_audit import audit
from neuronkit.intent_cases import cases


class RequestAudit(unittest.TestCase):
    def test_semantics(self):
        rows = cases("tune", repetitions=4)
        baseline = [
            dict(id=r["id"], ids=[17], level=0.0, answer=r["answer"] or "other", stop="stop")
            for r in rows
        ]
        candidate = [dict(v, level=float(r["numeric_only"])) for r, v in zip(rows, baseline)]
        candidate[0]["answer"] += "e0"
        candidate[1]["answer"] = "a new response"
        candidate[2]["stop"] = "length"
        candidate[3]["level"] = 0.5
        baseline[4]["answer"] = "wrong"
        a = audit("tune", candidate, baseline, repetitions=4)["total"]
        self.assertEqual(a["positive"]["same_value_change"], [rows[0]["id"]])
        self.assertEqual(a["positive"]["correct"], len(rows) // 2 - 1)
        self.assertEqual(a["positive"]["plain"], len(rows) // 2 - 2)
        self.assertEqual(a["positive"]["gains"], [rows[4]["id"]])
        self.assertEqual(a["positive"]["losses"], [rows[2]["id"]])
        self.assertEqual(a["negative"]["review"], [rows[1]["id"]])
        self.assertEqual(a["negative"]["unopened_changes"], [rows[1]["id"]])
        self.assertEqual(a["negative"]["active"], 1)
        candidate[3]["level"] = float("nan")
        with self.assertRaises(ValueError):
            audit("tune", candidate, baseline, repetitions=4)
        with self.assertRaises(ValueError):
            audit("tune", baseline[::-1], baseline, repetitions=4)
