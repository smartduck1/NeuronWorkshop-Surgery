from neuronkit.prefix import audit_prefix
import unittest, torch


class Prefix(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[2, 5, 6], [2, 5, 7], [2, 0, 4], [2, 3, 5]])
        self.at = torch.tensor([1, 1, 0, 0])

    def check(self, f):
        return audit_prefix(self.ids, self.at, f, fill=1)

    def test_matched(self):
        r = self.check(lambda x: {"first": x[:, 0].float()})
        self.assertEqual(r["status"], "matched")
        self.assertEqual(r["fields"]["first"]["blank"]["maximum"], 0.0)

    def test_leak(self):
        r = self.check(lambda x: {"a": x[:, 0].float(), "b": x.float().mean(1)})
        self.assertEqual(r["status"], "suffix_sensitive")
        self.assertEqual(r["first"]["swap"], "b")
        self.assertEqual(r["fields"]["b"]["swap"]["moved"], 4)
        self.assertIsNone(r["first"]["position"])

    def test_shape_effect(self):
        r = self.check(lambda x: {"a": x[:, 0].float() + 0.1 * torch.arange(len(x))})
        self.assertEqual(r["status"], "row_sensitive")
        self.assertIsNone(r["first"]["blank"])
        self.assertEqual(r["first"]["position"], "a")

    def test_unstable(self):
        v = torch.zeros(4)

        def state(x):
            return {"probe": v.add_(0.5)}

        r = self.check(state)
        self.assertEqual(r["status"], "unstable")
        self.assertEqual(r["fields"]["probe"]["repeat"]["maximum"], 0.5)

    def test_full_prefix_only(self):
        for bad in (torch.zeros(4, 3, dtype=torch.long), torch.arange(12).view(4, 3)):
            with self.assertRaises(ValueError):
                audit_prefix(bad, self.at, lambda x: {"x": x.float()}, fill=2)
        with self.assertRaises(ValueError):
            self.check(lambda x: {"x": x.float()[:1]})
        with self.assertRaises(ValueError):
            self.check(lambda x: {"x": x.float() * torch.inf})
