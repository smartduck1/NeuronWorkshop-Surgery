import unittest
import tempfile
from pathlib import Path
import torch
from neuronkit.curves import Line
from neuronkit.curve_store import capture, store, restore, examine, edit_id
from neuronkit.rollout_store import identity
from neuronkit.object_store import Objects


def example(order, *, path="layer 3", shifted=0.0):
    take = torch.tensor(order)
    a = torch.tensor([[1.0, 0.0], [0.6, 0.0], [0.0, 0.2]], dtype=torch.double)
    w = torch.tensor([[0.0, 0.0], [-0.8, 0.5], [1.0, 0.0]], dtype=torch.double)
    x = Line(
        a[take] * 0.0,
        a[take] + shifted,
        w[take],
        a.new_tensor([[1.0, 0.0, 0.0]] * 3),
        a.new_ones(3),
    )
    binding = identity({"state": x.anchor}, model="3" * 64, tokenizer="b", settings={"width": 7})
    uid = edit_id([w], model="3" * 64, path=path)
    return capture(
        x,
        torch.tensor([0, 0, 0])[take],
        decision=take + 3,
        case=torch.tensor([4, 4, 6])[take],
        binding=binding,
        edit=uid,
    )


class Verified(unittest.TestCase):
    def test_roundtrip(self):
        a = example([1, 0, 2])
        b = example([2, 1, 0])
        self.assertNotEqual(a.binding, b.binding)
        self.assertEqual(a.edit, b.edit)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "trial"
            key = store(b, folder)
            saved = restore(folder, receipt=key, binding=b.binding, edit=b.edit)
            self.assertEqual(saved.digest, b.digest)
            self.assertEqual(saved.rows(), b.rows())
            report = examine({"first": a, "last": saved}, steps=100, radius=2)
            self.assertEqual(report["selection"]["new"], [6])
            self.assertEqual(report["selection"]["lost"], [])
            self.assertEqual(report["selection"]["span"], [22, 44])
            with self.assertRaises(FileExistsError):
                store(a, folder)

    def test_drift(self):
        a, b = example([1, 2, 0]), example([1, 2, 0], path="layer 4")
        with self.assertRaises(ValueError):
            examine({"a": a, "b": b})
        a.line.step[1, 1] += 0.01
        with self.assertRaises(ValueError):
            a.rows()
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            store(a, Path(d) / "trial")

    def test_tamper(self):
        a = example([1, 2, 0])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "panel"
            k = store(a, p)
            settings = dict(receipt=k, binding=a.binding, edit=a.edit)
            for key in settings:
                with self.assertRaises(ValueError):
                    restore(p, **(settings | {key: "4" * 64}))
            with self.assertRaises(ValueError):
                restore(p, max_bytes=267, **settings)
            db = Objects(p)
            blob = db.file(db.record(k)["object"])
            blob.write_bytes(blob.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "corrupt"):
                restore(p, **settings)

    def test_labels(self):
        a = example([1, 2, 0])
        with self.assertRaises(ValueError):
            example([0, 0, 0])
        for change in (
            dict(accepted=~a.accepted),
            dict(decision=a.decision + 1),
            dict(case=a.case + 1),
        ):
            b = capture(
                a.line,
                **(
                    dict(
                        case=a.case,
                        accepted=a.accepted,
                        decision=a.decision,
                        binding=a.binding,
                        edit=a.edit,
                    )
                    | change
                ),
            )
            with self.assertRaises(ValueError):
                examine({"a": a, "b": b})
        with self.assertRaises(ValueError):
            edit_id([a.accepted], model="../", path="abc")
