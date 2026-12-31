from unittest import TestCase
import torch
from neuronkit.token_family import Family
from neuronkit.margin_trace import Observation


class TestFamily(TestCase):
    def test_exact_alias_and_unlisted(self):
        names = [" north", "NORTH", "South", "nothing", " east", "south", "other", "east"]
        table = Family.words([0, 2, 4], names)
        z = torch.tensor(
            [
                [4.0, 5.0, 2.0, 3.0, 1.0, 1.0, 1.0, 2.0],
                [0.0, 1.0, 2.0, 6.0, 1.0, 3.0, 0.0, 2.0],
                [1.0, 1.0, 0.0, 0.0, 3.0, 0.0, 2.0, 4.0],
            ]
        )
        t = table.measure(z, torch.tensor([0, 2, 7]))
        self.assertEqual(t["token_ok"].tolist(), [False, False, True])
        self.assertEqual(t["family_ok"].tolist(), [True, False, True])
        self.assertEqual(t["member"].tolist(), [1, 5, 7])
        self.assertEqual(t["rival"].tolist(), [1, 3, 4])
        self.assertEqual(t["different"].tolist(), [2, 7, 0])
        self.assertEqual(t["competing"].tolist(), [3.0, 1.0, 3.0])
        self.assertEqual(t["accepted"].tolist(), [2.0, -3.0, 2.0])
        self.assertEqual(t["exact"].tolist(), [-1.0, -4.0, 1.0])

    def test_parallel(self):
        labels = torch.tensor([[5, -1, -1], [1, 6, 8], [0, 2, -1], [4, 7, -1]])
        group = Family(labels)
        g = torch.Generator().manual_seed(218671)
        y = labels[torch.arange(96) % 4, 0]
        for dtype in (torch.float16, torch.float32, torch.float64):
            scores = torch.randint(5, (96, 12), generator=g).to(dtype)
            keep = scores.clone()
            stats = group.measure(scores, y)
            old = Observation.from_logits(
                torch.arange(len(y)), scores, labels[torch.arange(len(y)) % 4]
            )
            self.assertTrue(torch.equal(old.choice, stats["winner"]))
            self.assertTrue(torch.equal(old.positive, stats["member"]))
            self.assertTrue(torch.equal(old.rival, stats["outside"]))
            self.assertTrue(torch.equal(old.margin, stats["accepted"]))
            self.assertTrue(torch.equal(old.correct, stats["family_ok"]))
            self.assertTrue(torch.equal(scores, keep))

    def test_guard(self):
        with self.assertRaises(ValueError):
            Family.words([1, 0], [" red", "RED"])
        table = Family.words([0, 1], ["a", "b", "unlisted"])
        for target in (2, -1, 42):
            with self.assertRaises(ValueError):
                table.measure(torch.ones(1, 3), torch.tensor([target]))
        for z in ([[1, 2], [2, -1]], [[0, 1], [-1, -1]], [[0, 1], [3, -1]], [[0, 1], [1, 0]]):
            with self.assertRaises(ValueError):
                Family(torch.tensor(z)).validate(3)
        with self.assertRaises(ValueError):
            table.measure(torch.ones(1, 3), torch.tensor([0]), max_bytes=12)
