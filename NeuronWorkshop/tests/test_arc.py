import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import torch
from neuronkit.arc import reopen
from neuronkit.implant_demo import demo, experiment
from neuronkit.object_store import Objects
from wsp_tools.wsp_live_surgery import LiveChain


def tiny():
    gen = torch.Generator().manual_seed(331825)

    def draw(*s):
        return torch.randn(*s, generator=gen)

    count = 15
    a = draw(count, 4)
    x, z, h = draw(count, 8), draw(count, 8), draw(4, 8)
    arc = LiveChain.trajectory(x, z, a.double().square().sum(1) + 1, a, a + 0.5, draw(8), h.T)
    head = draw(18, 8)
    ids = torch.arange(count).flip(0)
    return (
        LiveChain.arc(
            head,
            {"normal": arc},
            torch.arange(count),
            decision=ids,
            case=ids // 2,
            bindings={"normal": "2" * 64},
            edit="a" * 64,
        ),
        arc,
        head,
    )


class EndToEnd(unittest.TestCase):
    def test_order_receipt_and_reuse(self):
        review, arc, head = tiny()
        q = review.search(steps=20000, radius=1)
        self.assertTrue(q["replay_required"])
        for point in (0.0, 0.1, 0.7, 1.0):
            raw = (arc.relative(point) @ head.double().T).argmax(1).flip(0)
            self.assertTrue(torch.equal(raw, review.predict(point)["normal"]))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "search"
            key = review.save(path)
            for kwargs in (dict(edit="5" * 64), dict(bindings={"normal": "1" * 64})):
                with self.assertRaises(ValueError):
                    reopen(path, receipt=key, **kwargs)
            restored = reopen(path, receipt=key)
            self.assertEqual(q, restored.search(steps=20000, radius=1))
            self.assertTrue(
                torch.equal(review.predict(0.7)["normal"], restored.predict(0.7)["normal"])
            )
            db = Objects(path)
            table = db.file(db.record(key)["tokens"])
            table.write_bytes(table.read_bytes()[1:])
            with self.assertRaises(ValueError):
                reopen(path, receipt=key)

    def test_data_drift(self):
        r, _, _ = tiny()
        answer = r.search()
        answer["vocabulary"]["reserve"] = 77.0
        r.search()
        r.report["reserve"] = 55.0
        with self.assertRaises(ValueError):
            r.predict(0.0)
        r, _, _ = tiny()
        r.ids[0, 0] += 10
        with self.assertRaises(ValueError):
            r.search()

    def test_sealed_sweep(self):
        p = demo()
        y = p.accepted.clone()
        t = (p.split == 2) & p.active
        y[t, :2] = y[t, :2].flip(1)
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            a = experiment(p, directory / "good", sweep=10**6)
            self.assertEqual(a["status"], "passed")
            self.assertEqual(a["search"]["required_rows"], 60)
            self.assertEqual(a["replay"]["test"]["after_all"], 80)
            self.assertEqual(a["search"]["selection"]["missing_rows"], [])
            b = experiment(replace(p, accepted=y), directory / "bad", sweep=10**6)
            self.assertEqual(a["search"]["selection"], b["search"]["selection"])
            self.assertEqual(a["search"]["receipt"], b["search"]["receipt"])
            self.assertIsNone(b["export"])
            self.assertEqual(b["status"], "withheld at test")
            self.assertFalse((directory / "bad/bank.safetensors").exists())
            ref = reopen(directory / "good/paths", receipt=a["search"]["receipt"])
            self.assertEqual(
                a["search"]["selection"],
                ref.search(steps=10**6, radius=1000, protect_rows=True)["selection"],
            )
