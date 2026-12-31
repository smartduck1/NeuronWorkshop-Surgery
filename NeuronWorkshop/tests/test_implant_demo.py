import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from wsp_tools.wsp_live_surgery import LiveChain
from neuronkit.implant_demo import demo, load, experiment, Block
from neuronkit.tiles import tiled


class Transfer(unittest.TestCase):
    def test_physical_export(self):
        with tempfile.TemporaryDirectory() as f:
            f = Path(f)
            p = demo()
            data = {k: v.contiguous().numpy() for k, v in vars(p).items()}
            np.savez(f / "input.npz", **data)
            a = load(f / "input.npz")
            model = Block(a)
            x = a.states[a.split == 2]
            original = model(x).clone()
            r = experiment(a, f / "run")
            self.assertEqual(r["status"], "passed")
            v = r["replay"]["test"]
            self.assertEqual(v["lost"], [])
            self.assertGreater(v["after_all"], v["before_any"])
            bank = load_file(f / "run/bank.safetensors")
            parts = tuple(bank[k] for k in ("gate", "up", "down", "suv_gate", "suv_up"))
            with tiled([model], {0: parts}):
                self.assertFalse(torch.equal(model(x), original))
                self.assertTrue(
                    torch.equal(
                        model(x)[~a.active[a.split == 2]], original[~a.active[a.split == 2]]
                    )
                )
            self.assertTrue(torch.equal(model(x), original))
            with self.assertRaises(ValueError):
                experiment(a, f / "run")
            self.assertEqual(r, json.loads((f / "run/report.json").read_bytes()))

    def test_selection_precedes_disclosure(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            p = demo()
            y = p.accepted.clone()
            # Change only the sealed grades. A failed test cannot be
            # swapped for a different candidate.
            t = (p.split == 2) & p.active
            y[t, :2] = y[t, :2].flip(1)
            r = experiment(p, d / "good")
            f = experiment(replace(p, accepted=y), d / "bad")
            self.assertEqual(r["status"], "passed")
            self.assertEqual(f["status"], "withheld at test")
            self.assertIsNone(f["export"])
            self.assertFalse((d / "bad/bank.safetensors").exists())
            self.assertEqual(
                (d / "good/selection.json").read_bytes(), (d / "bad/selection.json").read_bytes()
            )

    def test_guard_names_and_inputs(self):
        m = demo()
        with self.assertRaises(ValueError):
            replace(m, group=m.group * 0).check()
        with self.assertRaises(ValueError):
            replace(m, active=~(m.split == 1)).check()
        with self.assertRaises(ValueError):
            replace(m, down=m.down.T).check()
        v = m.states.clone()
        v[-1] = v[0]
        with self.assertRaises(ValueError):
            replace(m, states=v).check()

    def test_live_public_api(self):
        p = demo()
        source = Block(p)
        active = (p.split == 0) & p.active
        x = p.states[active]
        power = source.mlp.hidden(x).square().sum(1)
        out = LiveChain.implant(
            x,
            source.mlp(x),
            power,
            p.rate,
            p.read,
            source(x),
            p.accepted[active],
            p.states[(p.split == 0) & ~p.active],
            send_gain=20.0,
            clearance=0.05,
        )
        self.assertIsNotNone(out.parts)
        sol = LiveChain.internal(
            torch.eye(3),
            torch.zeros(1, 3),
            torch.tensor([0, 1, 0]),
            0.1,
            transport=torch.tensor([[1.0], [-1.0]]),
            clearance=0.01,
        )
        self.assertIsNotNone(sol.weight)
