"""Offline tests of the cache, prediction algebra, controls and prefix counts."""

import unittest

import numpy as np
import torch
from conserved import assess, distribution, rank_edits, train_evidence
from edit_planner import decompose, plan
from prefix_risk import lookup
from transformer_cascade import TransformerCascade
from transformer_cli import report, validate
from transformers import T5Config, T5ForConditionalGeneration
from verdict import grade, metrics


class TransformerTests(unittest.TestCase):
    def setup_model(self, activation="relu"):
        torch.manual_seed(783)
        torch.set_num_threads(2)
        config = T5Config(
            vocab_size=65,
            d_model=32,
            d_kv=8,
            d_ff=52,
            num_layers=3,
            num_heads=4,
            dropout_rate=0.0,
            decoder_start_token_id=0,
            feed_forward_proj=activation,
        )
        config._attn_implementation = "eager"
        m = T5ForConditionalGeneration(config).eval()
        b = (
            torch.tensor([[19, 15, 0, 0], [2, 9, 36, 18]]),
            torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]),
            torch.tensor([[0, 2, 11], [0, 16, 22]]),
        )
        return m, b

    def test_combined_gated(self):
        m, b = self.setup_model("gated-gelu")
        columns = torch.tensor([0, 1, 4, 10])
        cap = TransformerCascade(m, *b, columns)
        keys = [
            "encoder.block.2.layer.0.SelfAttention.k.weight",
            "decoder.block.1.layer.1.EncDecAttention.v.weight",
            "decoder.block.2.layer.2.DenseReluDense.wi_1.weight",
        ]
        changes = {k: torch.randn_like(cap.paths[k]) * 0.07 for k in keys}
        packet, out = report(cap, changes, np.ones((2, 4)) * 0.25)
        self.assertEqual([r["block"] for r in packet["blocks"]], [2, 0, 1, 2])
        validate(m, changes, b, columns, out)
        self.assertTrue(torch.equal(cap.preview({}), cap.before))

    def test_individual(self):
        m, b = self.setup_model()
        cap = TransformerCascade(m, *b)
        for path, p in cap.paths.items():
            if ".block.1." not in path:
                continue
            with self.subTest(path=path):
                changes = {path: torch.randn_like(p) * 0.05}
                out = cap.preview(changes)
                validate(m, changes, b, None, out)

    def test_reject(self):
        m, b = self.setup_model()
        cap = TransformerCascade(m, *b)
        with self.assertRaises(ValueError):
            cap.preview({"wrong": None})
        k = next(iter(cap.paths))
        with self.assertRaises(ValueError):
            cap.preview({k: torch.full_like(cap.paths[k], float("nan"))})
        with self.assertRaises(ValueError):
            TransformerCascade(m, *b, torch.tensor([1, 1]))
        with torch.no_grad():
            cap.paths[k].add_(0.01)
        with self.assertRaises(RuntimeError):
            cap.preview({})


class RiskTests(unittest.TestCase):
    def test_calibration(self):
        x = {"view": np.eye(3)}
        trained = train_evidence(x, ["view"], np.arange(3))
        y = distribution(x, trained)
        a = np.array([0, 1, 2])
        b = np.array([0, 0, 1])
        ids, p = assess(y, a, b)
        _, q = assess(y, b, a)
        self.assertEqual(ids.tolist(), [1, 2])
        np.testing.assert_allclose(p, q[:, [0, 2, 1]], atol=1e-14)
        self.assertLess(rank_edits(y, a, {"misdirect": b})["misdirect"], 0)
        with self.assertRaises(ValueError):
            assess(y, a, b - 1)

    def test_neither(self):
        t = {
            "before": [0, 0, 1],
            "edits": {
                "x": {
                    "ix": [0, 1, 2],
                    "new": [1, 2, 0],
                    "prob": {
                        "trial": [[0.9, 0.05, 0.05], [0, 0.9, 0.1], [0.1, 0, 0.9]]
                    },
                }
            },
        }
        policy = {"budget": 0.2, "minimum": 0.8}
        d = grade(t, [2, 0, 0], policy)["edits"]["x"]
        self.assertEqual(d["truth"], [0, 1, 2])
        self.assertEqual(d["methods"]["trial"]["matrix"], np.eye(3, dtype=int).tolist())
        with self.assertRaises(ValueError):
            metrics([[1.0, 1.0, 0.0]], [0], policy)

    def test_interaction(self):
        v = {f"mask{j:02}": [int(j & 3 == 3)] for j in range(32)}
        d = plan(v, [[0, 1]])
        self.assertEqual(
            [round(x["net"], 5) for x in decompose(d["scores"])], [0.5, 0.5, 0, 0, 0]
        )
        self.assertEqual(d["choices"]["gain"], "mask03")

    def test_continuations(self):
        prefixes = np.array([list(b"12345678")])
        z = lookup(
            [b"12345678a12345678b", b"12345678a"],
            prefixes,
            np.array([97]),
            np.array([98]),
        )
        np.testing.assert_allclose(np.expm1(z[0, -6:-3]), [3, 2, 1])
        with self.assertRaises(ValueError):
            lookup([b"a"], prefixes[:, :4], np.array([0]), np.array([0]))
