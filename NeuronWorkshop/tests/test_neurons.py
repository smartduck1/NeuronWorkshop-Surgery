import torch, unittest, tempfile
import numpy as np
from pathlib import Path
from torch import nn
from neuronkit.demo import evidence, score
from neuronkit.graft import transplant, expand_pair, record_inputs, Surgery, cut_sweep
from neuronkit.paths import find_routes, rank_gates, gate_library
from neuronkit.screen import choose

ROOT = Path(__file__).resolve().parents[1]


class TestPaths(unittest.TestCase):
    def test_interactive(self):
        d = evidence()
        for block, item in d["layers"].items():
            ratings = [score(d, block, *p) for p in item["options"]]
            pick = max(ratings, key=lambda r: r["score"])
            self.assertEqual([pick["hold"], pick["turn"]], item["proposal"])
            self.assertEqual(pick["hits"], 285 if block == "33" else 280)
        self.assertEqual(len(d["cut"]), 30)
        self.assertEqual(len(d["cause"]), 8)

    def test_sign(self):
        a = [[1, 1, -1], [1, 1, -1], [0, 0, 1], [0, 0, 1]]
        r = find_routes(a, [0, 0, 1, 1], [[9, 0, 1]])
        self.assertEqual(r[0][0]["index"], 1)
        self.assertEqual(r[0][-1]["index"], 0)
        self.assertEqual(r[0][1]["direction"], -1)
        self.assertEqual(
            find_routes(a, [0, 0, 1, 1], [[9, 0, 1]], excluded=[1, 2])[0][0]["index"], 0
        )

    def test_reject(self):
        for x in [np.zeros((3, 2)), np.array([[np.nan]])]:
            with self.assertRaises(ValueError):
                find_routes(x, [0, 0, 1, 1], np.zeros((2, 2)))
        self.assertEqual(find_routes([[1]] * 4, [0, 0, 1, 1], [[1]]), [[], []])
        with self.assertRaises(ValueError):
            find_routes([[1]] * 4, [0, 0, 1, 1], [[1]], risk=-1)

    def test_candidates(self):
        d = np.load(ROOT / "examples/gates.npz", allow_pickle=False)
        gates, p = gate_library(d["train"], d["train_labels"], d["train_guard"], d["gate"])
        self.assertEqual(len(gates), 10)
        np.testing.assert_array_equal(gates[0], d["gate"])
        r = rank_gates(gates, d["dev"], d["dev_labels"], d["dev_guard"], d["up"])
        self.assertEqual(len(r), len(p))
        self.assertGreaterEqual(r[0]["score"], r[-1]["score"])
        d.close()

    def test_block_regressions(self):
        base = dict(task=[False, False, True], code=[True])
        risky = dict(task=[True] * 3, code=[False])
        ok = dict(task=[True, False, True], code=[True])
        self.assertIsNone(choose(base, {"gain": risky})["selected"])
        self.assertEqual(choose(base, {"gain": risky, "other": ok})["selected"], "other")
        with self.assertRaises(ValueError):
            choose(base, {"bad": dict(task=[True, None, False], code=[False])})

    def test_no_dory_required(self):
        self.assertEqual(len(evidence()["layers"]["33"]["control"]), 6816)


class TestPair(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(445)
        self.net = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 3))
        self.src = nn.Sequential(nn.Linear(3, 6), nn.ReLU(), nn.Linear(6, 3))
        self.params = dict(
            host_pair=("0", "2"),
            donor_pair=("0", "2"),
            host_ids=[1, 2],
            donor_ids=[2, 3],
        )
        self.x = torch.randn(12, 3)
        self.snapshot = {k: v.detach().clone() for k, v in self.net.named_parameters()}

    def tearDown(self):
        for k, v in self.net.named_parameters():
            self.assertTrue(torch.equal(v, self.snapshot[k]))

    def test_paired(self):
        p = transplant(self.net, self.src, **self.params)
        with p.trial():
            self.assertTrue(torch.equal(self.net[0].weight[1], self.src[0].weight[2]))
            self.assertTrue(torch.equal(self.net[0].bias[1], self.src[0].bias[2]))
            self.assertTrue(torch.equal(self.net[2].weight[:, 1], self.src[2].weight[:, 2]))
            self.assertTrue(torch.equal(self.net[2].bias, self.snapshot["2.bias"]))

    def test_exception(self):
        p = transplant(self.net, self.src, **self.params)
        with self.assertRaises(KeyError):
            with p.trial():
                raise KeyError("forced failure")

    def test_reject_duplicate(self):
        with self.assertRaises(ValueError):
            transplant(self.net, self.src, **(self.params | dict(host_ids=[1, 1])))

    def test_invalid(self):
        p = Surgery(self.net)
        with self.assertRaises(ValueError):
            p.stage("0.weight", 0, [1], torch.full((1, 3), torch.inf))
        with self.assertRaises(ValueError):
            p.stage("0.weight", 0, [5], torch.zeros(1, 3))

    def test_reject_alias(self):
        host = nn.Sequential(self.net[0], self.net[0])
        with self.assertRaises(ValueError):
            Surgery(host).stage("0.weight", 0, [1], torch.zeros(1, 3))

    def test_save(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "d.safetensors"
            p = transplant(self.net, self.src, **self.params)
            p.save(path)
            with self.assertRaises(FileExistsError):
                p.save(path)
            with Surgery.load(self.net, path).trial():
                self.assertTrue(torch.equal(self.net[0].weight[1], self.src[0].weight[2]))
            other = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, 3))
            with self.assertRaises(ValueError):
                Surgery.load(other, path)

    def test_map(self):
        src = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2))
        with self.assertRaises(ValueError):
            transplant(self.net, src, **self.params)
        p = transplant(
            self.net,
            src,
            **self.params,
            input_map=torch.randn(4, 3),
            output_map=torch.randn(3, 2),
        )
        with p.trial():
            self.assertTrue(torch.isfinite(self.net(self.x)).all())

    def test_expand(self):
        m = expand_pair(self.net, ("0", "2"), 4)
        self.assertEqual(m[2].in_features, 9)
        torch.testing.assert_close(m(self.x), self.net(self.x))

    def test_sweep(self):
        with record_inputs(self.net, "2") as inputs:
            result = cut_sweep(
                self.net,
                [("2", 0), ("2", 1)],
                lambda m: float(m(self.x).mean()),
                order=2,
            )
        self.assertEqual(len(result), 4)
        self.assertEqual(len(inputs), 4)
        self.assertFalse(self.net[2]._forward_pre_hooks)
        with self.assertRaises(ValueError):
            cut_sweep(self.net, [("2", 1)], lambda _: None, budget=1)

    def test_sweep_error(self):
        def crash(m):
            if (m[2].weight[:, 0] == 0).all():
                raise ArithmeticError()

        with self.assertRaises(ArithmeticError):
            cut_sweep(self.net, [("2", 0)], crash)

    def test_module_imports(self):
        from wsp_tools import (
            wsp_signal_tracer,
            wsp_circuit_tracer,
            wsp_surgery_doctor,
            wsp_wire_tracer,
        )

        for module in (wsp_signal_tracer, wsp_surgery_doctor, wsp_wire_tracer):
            self.assertTrue(module.__name__.startswith("wsp_tools."))
        self.assertTrue(callable(wsp_circuit_tracer.causal_patch_scan))
