import unittest
from neuronkit.arithmetic import panels, manifest


class TestPanel(unittest.TestCase):
    def test_order(self):
        old = panels(seed=544, counts=(250, 60, 50))
        first = manifest(old)
        repeat = manifest(panels(seed=544, counts=(250, 60, 50)))
        self.assertEqual(first, repeat)
        self.assertEqual(first["reserved"]["cases"], 200)
        changed = {**old, "stress": old["fit"][:1]}
        with self.assertRaises(ValueError):
            manifest(changed)
        self.assertNotEqual(manifest(panels(seed=547)), first)
        q = old["fit"][0]["group"]
        other = panels(seed=544, counts=(250, 60, 50), exclude=[q[::-1]])
        self.assertFalse(any(v["group"] == q for batch in other.values() for v in batch))
        for v in (dict(counts=(1, 0, 1)), dict(seed=None), dict(exclude=[(1, 1, 1)])):
            with self.assertRaises(ValueError):
                panels(**v)
