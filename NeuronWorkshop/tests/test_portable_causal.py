"""Bidirectional controls, caller-neutral probes and a real untrained transformer."""

import unittest, importlib.util, copy
import numpy as np
from workshop_core.causal import graph_probe, scan, torch_probe
from workshop_core.paths import SignalGraph, Point
from wsp_tools.wsp_live_surgery import LiveChain


class Probe(unittest.TestCase):
    def test_groups(self):
        g = SignalGraph()
        for k in ("x", "y"):
            g.add(k, ["a"], lambda s, x: x * s["scale"], state=dict(scale=np.ones(2)))
        g.add("z", ["x", "y"], np.add)
        s = g.capture(dict(a=np.array([1.0, 2.0])))

        def measure(steps):
            return graph_probe(
                s, ["x", "y", "z"], lambda t: t.result("z").sum(), points=steps
            )

        result = LiveChain.causal(
            measure([]),
            measure([Point("x", "scale", (0,), -2), Point("y", "scale", (1,), -0.5)]),
            groups={"both": ["x", "y"]},
        )
        self.assertEqual(result["gap"], 3)
        self.assertEqual(result["calls"], 36)
        self.assertEqual([r["effect"] for r in result["effects"]], [2, 1, 3, 3])
        self.assertEqual([r["reverse_effect"] for r in result["effects"]], [2, 1, 3, 3])
        self.assertEqual(result["effects"][-1]["restoration"], 1)
        with self.assertRaises(ValueError):
            scan(measure([]), measure([]), groups={"x": ["z"]})

    def test_unstable_ignored_or_tied(self):
        def ref(p):
            return p.get("x", np.array([2.0]))[0], {"x": p.get("x", np.array([2.0]))}

        def ignored(p):
            return 3.0, {"x": np.array([3.0])}

        def drift(p):
            v, x = ref(p)
            return v + 1 if p else v, x

        with self.assertRaisesRegex(ValueError, "read back"):
            scan(ref, ignored)
        with self.assertRaisesRegex(ValueError, "Self-copy"):
            scan(ref, drift)
        it = iter([1.0, 1.01])
        with self.assertRaisesRegex(ValueError, "Unstable"):
            scan(lambda p: (next(it), ref(p)[1]), ref)
        tied = scan(ref, ref)
        self.assertIsNone(tied["effects"][0]["restoration"])
        self.assertFalse(tied["effects"][0]["changed"])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            scan(ref, ref, groups={"bad": ["abc"]})
        with self.assertRaises(ValueError):
            scan(ref, ref, repeats=1)


class Letters:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) - 96 for c in text]

    def __call__(self, text, return_tensors):
        import torch

        return {"input_ids": torch.tensor([self.encode(text)])}

    def decode(self, ids):
        return "".join(chr(96 + i) for i in ids)


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch")
class Tracer(unittest.TestCase):
    def test_column_contributions(self):
        import torch
        from wsp_tools.wsp_circuit_tracer import find_culprit_columns

        mod = torch.nn.Linear(3, 2)
        with torch.no_grad():
            mod.weight.copy_(torch.tensor([[0.25, 1.0, -2.0], [3.0, -1.0, 1.0]]))
        a = torch.tensor([[[2.0, 2.0, 3.0]], [[6.0, 2.0, 1.0]]])
        b = a * 0
        d = torch.tensor([1.0, 0.0])
        report = find_culprit_columns(mod, a, b, d, 2)
        self.assertEqual(report["top_indices"], [2, 1])
        self.assertEqual(report["top_scores"], [-4, 2])
        self.assertEqual(report["signed_sum"], -1)
        self.assertEqual(find_culprit_columns(mod, b, b, d)["top_k_blame_share"], 0.0)
        with self.assertRaises(ValueError):
            find_culprit_columns(mod, a, b, d * 0)

    def test_hook_lifecycle(self):
        import torch

        m = torch.nn.Sequential(
            torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1)
        )
        m[1].eval()
        flags = [x.training for x in m.modules()]
        x = torch.ones(2, 2)

        def fail(m):
            m(x)
            raise RuntimeError("abort")

        run = torch_probe(m, {"first": "0"}, fail, lambda x: x.sum())
        with self.assertRaisesRegex(RuntimeError, "abort"):
            run({})
        self.assertEqual(len(m[0]._forward_hooks), 0)
        self.assertEqual([x.training for x in m.modules()], flags)
        run = torch_probe(m, {"first": "0"}, lambda m: m(x), lambda y: y.sum())
        with self.assertRaises(ValueError):
            run({"first": x})
        self.assertEqual(len(m[0]._forward_hooks), 0)
        self.assertEqual([x.training for x in m.modules()], flags)
        self.assertIsNone(scan(run, run)["effects"][0]["restoration"])

    def test_fork_and_layout(self):
        from wsp_tools.wsp_circuit_tracer import token_fork, locate_backbone
        import torch.nn as nn

        t = Letters()
        self.assertEqual(token_fork(t, "ab", "cde", "cdf")["prompt_ids"], [1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "end token"):
            token_fork(t, "ab", "cd", "cde")
        self.assertEqual(token_fork(t, "ab", [3, 4, 0], "cde")["good"], 0)
        m = nn.Module()
        m.tower = nn.ModuleList([nn.Identity()])
        m.other = copy.deepcopy(m.tower)
        m.tail = nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            locate_backbone(m, head="tail")
        self.assertEqual(
            locate_backbone(m, head="tail", layers="other"), (m.other, None, m.tail)
        )

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers")
    def test_transformer(self):
        import torch
        from transformers import GPT2Config, GPT2LMHeadModel
        from wsp_tools.wsp_circuit_tracer import logit_lens

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            m = GPT2LMHeadModel(
                GPT2Config(
                    vocab_size=27,
                    bos_token_id=0,
                    eos_token_id=0,
                    n_positions=24,
                    n_embd=16,
                    n_layer=2,
                    n_head=2,
                )
            ).eval()
            t = Letters()
            other = copy.deepcopy(m)
            with torch.no_grad():
                other.transformer.h[0].mlp.c_proj.bias[3] += 1.0
            lens = logit_lens(m, t, "hello", "cast", "case", False)
            self.assertEqual(len(lens), 2)
            self.assertEqual(lens[0]["offset"], 3)
            self.assertAlmostEqual(
                lens[-1]["margin"], lens[-1]["actual_margin"], places=3
            )
            r = LiveChain.trace_circuit(
                m, t, "hello", "hello", "cast", "case", verbose=False, comparison=other
            )
            self.assertEqual(r["prefix"], [3, 1, 19])
            self.assertEqual((r["good_id"], r["bad_id"]), (20, 5))
            self.assertTrue(r["controls"]["ratio_defined"])
            # Earlier tokens still carry the first block edit into subsequent attention.
            self.assertGreater(abs(r["per_layer"][0]["restoration"] - 1), 0.001)
            self.assertAlmostEqual(r["per_layer"][-1]["restoration"], 1, places=5)
            everything = LiveChain.trace_circuit(
                m,
                t,
                "hello",
                "hello",
                "cast",
                "case",
                verbose=False,
                comparison=other,
                positions="all",
            )
            history = LiveChain.trace_circuit(
                m,
                t,
                "hello",
                "hello",
                "cast",
                "case",
                verbose=False,
                comparison=other,
                positions=list(range(7)),
            )
            self.assertEqual(history["per_layer"][-1]["restoration"], 0)
            self.assertGreater(abs(history["per_layer"][0]["effect"]), 1.0e-5)
            for row in everything["per_layer"]:
                self.assertAlmostEqual(row["restoration"], 1, places=5)
                self.assertAlmostEqual(row["reverse_restoration"], 1, places=5)
            self.assertTrue(all(not x._forward_hooks for x in m.modules()))
            for a, b in zip(m.parameters(), other.parameters()):
                self.assertEqual(a.requires_grad, b.requires_grad)
