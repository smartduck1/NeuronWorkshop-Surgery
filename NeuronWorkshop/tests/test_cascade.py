import torch
import unittest
from neuronkit.cascade import cascade, contrast, case_drift


class TestCascade(unittest.TestCase):
    def test_trajectories(self):
        t = torch.tensor([1, 0, 1, 0])
        a = dict(early=t.clone(), late=t.clone(), answer=torch.tensor([1, 1, 1, 1]))
        b = dict(
            early=torch.tensor([0, -1, -1, 0]),
            late=torch.tensor([1, 0, -1, 1]),
            answer=torch.tensor([0, 0, 0, 2]),
        )
        v = cascade(t, a, b, ids=["A", "B", "C", "D"], replays={"late": (a["answer"], b["answer"])})
        self.assertEqual(v["losses"], ["A", "C"])
        self.assertEqual(v["wins"], ["B"])
        self.assertEqual(v["stages"][0]["inactive"], 2)
        self.assertEqual(v["stages"][0]["final_error_start"], ["C"])
        self.assertEqual(v["stages"][-1]["final_error_start"], ["A"])
        self.assertEqual(v["stages"][1]["swaps"]["both"], ["A", "C"])
        self.assertEqual(v["stages"][1]["swaps"]["reproduce_gain"], ["B"])
        for options in (
            dict(ids=[0] * 4),
            dict(replays={"answer": (t, t)}),
            dict(replays={"early": (t[:3], t)}),
        ):
            with self.assertRaises(ValueError):
                cascade(t, a, b, **options)
        with self.assertRaises(ValueError):
            cascade(t, a, dict(reversed(list(b.items()))))
        b["answer"][0] = -1
        with self.assertRaises(ValueError):
            cascade(t, a, b)

    def test_contrasts(self):
        vals = torch.tensor([[1.0, 1.0], [0.0001, 0.0], [1.0, -1.0], [0.0, 0.7]])
        axis = torch.tensor([0, 0, 1, 0])
        got = contrast(vals, torch.eye(2), axis=axis)
        self.assertEqual(got.decision.tolist(), [1, -1, 0, -1])
        with self.assertRaises(ValueError):
            contrast(vals, torch.eye(2))
        with self.assertRaises(ValueError):
            contrast(vals, torch.eye(2), axis=axis + 1)

    def test_drift(self):
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([1.01, 2.5, 3.0])
        rows = case_drift(dict(a=a, b=a), dict(a=b, b=b + 0.7), atol=0.02)
        self.assertEqual(rows[0]["first"], [1])
        self.assertEqual(rows[1]["first"], [0, 2])
        with self.assertRaises(ValueError):
            case_drift(dict(a=a), dict(a=b * torch.nan))
