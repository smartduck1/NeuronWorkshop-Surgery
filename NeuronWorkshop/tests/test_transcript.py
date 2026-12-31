import unittest
import torch
from neuronkit.transcript import fork, echoes, force, assess


class TranscriptTest(unittest.TestCase):
    def test_leaked_control_tokens(self):
        a = echoes(" +12 </think>012", 12, "stop")
        self.assertEqual(a["repetition"], "right value")
        self.assertEqual(a["copies"], 2)
        self.assertIsNone(a["grade"]["ok"])
        self.assertEqual(echoes("12</think>12", 13, "stop")["repetition"], "wrong value")
        self.assertEqual(echoes("12</think>-12", 12, "stop")["repetition"], "conflicting")
        for t in ("12</think>", "ab</think>12", "12</think>12.1", "12</think>12</think>12!"):
            self.assertIsNone(echoes(t, 12, "stop")["repetition"])
        self.assertIsNone(echoes("12</think>12", 12, "length")["repetition"])
        self.assertTrue(echoes("Answer 12.", 12, "stop")["grade"]["ok"])

    def test_fork(self):
        want = [4, 5]
        for a, key, loc in (
            ([4, 5, 2], "complete", 2),
            ([3, 5, 1], "content", 0),
            ([4, 5, 9, 2], "overrun", 2),
            ([4, 1], "short", 1),
        ):
            r = fork(a, want, finish="stop", stops=[1, 2])
            self.assertEqual((r["kind"], r["prefix"]), (key, loc))
        self.assertEqual(fork(want, want, finish="length", stops=[2])["kind"], "unresolved")
        for a in ([4, 5], [], [4, 2, 2]):
            with self.assertRaises(ValueError):
                fork(a, want, finish="stop", stops=[2])

    def test_force(self):
        p = [[2, 7], [3], [4, 5, 6], [1]]
        r = [[8, 9], [8], [], [5, 6, 9]]
        a, y, m = force(p, r, stops=[2, 3], pad=2)
        self.assertEqual(a.tolist(), [[2, 7, 8, 9], [3, 8, 2, 2], [4, 5, 6, 2], [1, 5, 6, 9]])
        self.assertEqual(y.tolist(), [[-1, 8, 9, 2], [8, 2, -1, -1], [-1, -1, 2, -1], [5, 6, 9, 2]])
        self.assertEqual(m.sum(1).tolist(), [4, 2, 3, 4])
        g = y.clone()
        g[0, 1] = 7
        g[1, 1] = 3
        g[3, 3] = 5
        s = assess(y, g, stops=[2, 3], margin=torch.ones_like(y).float())
        self.assertEqual(s["full"].tolist(), [False, True, True, False])
        self.assertEqual(s["column"].tolist(), [1, -1, -1, 3])
        self.assertEqual(
            s["stats"],
            dict(
                sequences=4,
                correct=2,
                targets=10,
                exposed=8,
                conditional_correct=8,
                content_failures=1,
                stop_failures=1,
                weakest_correct=1.0,
                ties=0,
            ),
        )
        for bad in ([-1, -1, -1, -1], [3, 3, -1, -1], [2, 4, -1, -1], [7, -1, 3, -1]):
            with self.assertRaises(ValueError):
                assess(torch.tensor([bad]), g[:1], stops=[2, 3])
        with self.assertRaises(ValueError):
            force([[1]], [[2]], stops=[2], pad=0)
        with self.assertRaises(ValueError):
            force([[1]], [[2]], stops=[3], pad=0, max_bytes=80)
