import unittest, torch
from neuronkit.meaning import direction_reference
from neuronkit.threshold import relative_gate


class Decisions(unittest.TestCase):
    def test_corrections(self):
        m = {"van": "left", "kite": "right", "café": "right"}
        for item in (
            "left, no right",
            "left. I meant right.",
            "left, same as the kite",
            "left; right",
            "left?",
            "left then right",
            "right, actually no",
            "He left the room.",
            "left behind",
            "can't turn left",
            "turn left instead",
            "turn left or maybe go straight",
            "“turn left”, then right, no",
        ):
            self.assertIsNone(direction_reference(item, m)["answer"], item)
        for item in (
            "the café’s direction",
            "the same as the cafe\u0301",
            "It's right.",
            "turn to the right!",
            "“turn right”, then left",
        ):
            self.assertEqual(direction_reference(item, m)["answer"], "right", item)

    def test_reference(self):
        m = {"van": "left", "kite": "right"}
        for s in [
            "the van's direction.",
            "the same as the van",
            "the van’s left turn",
            '"turn left", then right',
        ]:
            self.assertEqual(direction_reference(s, m)["answer"], "left")
        self.assertEqual(direction_reference("the kite's rightward", m)["answer"], "right")

    def test_conflict(self):
        m = {"van": "left", "kite": "right"}
        for s in [
            "the van's right",
            "the train's right",
            "left or right",
            "not left",
            "same as the second",
            "nothing",
        ]:
            self.assertIsNone(direction_reference(s, m)["answer"])
        with self.assertRaises(ValueError):
            direction_reference("left", {"A": "left", "a": "right"})

    def test_relative(self):
        g = torch.tensor([[5.0, 18.0]])
        a = relative_gate(g, torch.ones_like(g), threshold=8.0, scale=2.5)
        self.assertEqual(a.tolist(), [[-7.5, 25.0]])
        self.assertEqual(g.tolist(), [[5.0, 18.0]])

    def test_alignment(self):
        with self.assertRaises(ValueError):
            relative_gate(torch.eye(2), torch.eye(3), threshold=2.0)
        with self.assertRaises(ValueError):
            relative_gate(torch.eye(2), torch.eye(2), threshold=-1.0)
