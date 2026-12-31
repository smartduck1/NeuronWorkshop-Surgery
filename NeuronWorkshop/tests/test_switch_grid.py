import torch, unittest, json
from neuronkit import switch_grid as cross


class Switches(unittest.TestCase):
    def test_separate_cues_including_signed_zeros(self):
        x = torch.zeros(2, 7, 2, 2, 4)
        x[:, 0, :, :, 0] = 4.0
        x[:, :, :, 0, 1] = 1.0
        x[1, :, :, 1, 1] = 2.0
        x[:, :, 0, :, 3] = 3.0
        roles = torch.tensor([0, 1, 0, 2])
        self.assertEqual(cross.verify_inputs(x, roles)["changed_signals_vs_first"], [0, 7])
        for k in (0, 1, 3):
            y = x.clone()
            y[-1, -1, 1, 1, k] += 3
            with self.assertRaises(ValueError):
                cross.verify_inputs(y, roles)
        z = x.clone()
        z[0, 1, 1, 1, 2] = -0.0
        with self.assertRaises(ValueError):
            cross.verify_inputs(z, roles)
        with self.assertRaises(ValueError):
            cross.verify_inputs(torch.zeros_like(x), roles)
        with self.assertRaises(ValueError):
            cross.verify_inputs(x, roles, max_bytes=33)
        x[0, 0, 1, 1, 1] = torch.nan
        with self.assertRaises(ValueError):
            cross.verify_inputs(x, roles)

    def test_full_wrong_and_partial(self):
        patterns = [
            [[4, 5], [5, 4]],
            [[5, 4], [4, 5]],
            [[9, 4], [4, 9]],
            [[4, 4], [4, 4]],
            [[4, 5], [4, 5]],
            [[4, 4], [5, 5]],
            [[4, 4], [4, 5]],
            [[-1, 4], [4, -1]],
        ]
        raw = torch.tensor(patterns)[None, None].repeat(2, 2, 1, 1, 1)
        truth = torch.tensor([[4, 5]] * 8)
        query = torch.tensor([[1, 2]] * 8)
        output = query[None, None].repeat(2, 2, 1, 1)
        trace = cross.review(raw, truth, lookup=output, lookup_labels=query, plain=raw[:, :, :, 0])
        common = trace.report["every"]
        for k in (
            "grounded",
            "reversed",
            "other_switch",
            "ungraded",
            "constant",
            "signal_only",
            "instruction_only",
            "partial",
            "complete",
        ):
            self.assertEqual(common[k], 1, k)
        self.assertEqual(common["switched"], 3)
        self.assertEqual(common["mistaken_with_good_lookup"], 2)
        self.assertEqual(trace.report["stable_wrong_switch"], 2)
        json.dumps(trace.report)
        raw[1, 0, 0, 1, 0] = -1
        lost = cross.review(raw, truth, lookup=output, lookup_labels=query, plain=raw[:, :, :, 0])
        out = cross.compare(trace, lost)["complete"]
        self.assertEqual(out["threatened"], 1)
        self.assertEqual(out["stable_loss"], 0)
        self.assertEqual(out["new_all"], 0)
        self.assertEqual(lost.report["any_grounded"], 1)
        with self.assertRaises(ValueError):
            cross.compare(trace, cross.review(raw, truth))

    def test_different_orders_and_ungraded(self):
        a = torch.tensor([[[[[1, 2], [2, 1]], [[3, 4], [4, 3]]]]])
        y = a[0, 0, :, 0]
        one = cross.review(a, y, ids=torch.tensor([0, 1]))
        two = cross.review(a, y, ids=torch.tensor([1, 0]))
        with self.assertRaises(ValueError):
            cross.compare(one, two)
        with self.assertRaises(ValueError):
            cross.review(a, y, ids=torch.tensor([2, 2]))
        with self.assertRaises(ValueError):
            cross.review(a, torch.ones_like(y))
        with self.assertRaises(ValueError):
            cross.review(a, y, lookup_labels=y)
        with self.assertRaises(ValueError):
            cross.review(a, y, max_bytes=0)
        with self.assertRaises(ValueError):
            cross.review(a.float(), y)
        self.assertTrue(cross.review(a, y).grounded.all())
        b = a.clone()
        b[0, 0, 0, 1, 0] = -1
        t = cross.compare(cross.review(b, y), cross.review(a, y))
        self.assertEqual(t["complete"]["reliable_gain"], 1)
