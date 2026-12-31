import unittest
from neuronkit.contrasts import changed, locate, supervision


class Contrasts(unittest.TestCase):
    def test_shift(self):
        s = [[9, 0, 11, 20, 7], [9, 1, 11, 20, 7], [9, 0, 11, 21, 22, 7], [9, 1, 11, 21, 22, 7]]
        factors = [[0, 0], [1, 0], [0, 1], [1, 1]]
        tags = ["a"] * 4
        rows = locate(s, factors, tags)
        self.assertEqual([r.partner for r in rows], [1, 2, 0, 3, 3, 0, 2, 1])
        self.assertEqual(
            supervision(s, factors, tags)[2], [[0, 0], [-1, 0], [0, 0], [0, 0], [0, 1], [0, 0]]
        )
        self.assertEqual(supervision(s, factors, tags, last=False)[2][3], [0, 1])
        with self.assertRaises(ValueError):
            locate(s, factors, tags, max_length=1)

    def test_bad(self):
        self.assertEqual(changed([1, 2, 3], [1, 8, 2, 3]), ((1, 1), (1, 2)))
        with self.assertRaises(ValueError):
            locate([[1], [1, 2]], [[0], [1]], [1, 1])
        self.assertEqual(len(locate([[1], [1, 2]], [[0], [1]], [1, 1], allow_gaps=True)), 2)
        with self.assertRaises(ValueError):
            locate([[1], [1]], [[0], [1]], [1, 1])
        with self.assertRaises(ValueError):
            locate([[1], [2]], [[0], [1]], [1, 2])
        with self.assertRaises(ValueError):
            locate([[1], [2]], [[1], [1]], [1, 1])
        with self.assertRaises(ValueError):
            locate([[1], [2], [3], [4]], [[0, 0], [1, 0], [0, 1], [1, 1]], [1] * 4)
