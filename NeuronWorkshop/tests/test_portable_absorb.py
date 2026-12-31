"""Static PEFT imports with no PEFT, PyTorch or SafeTensors dependency."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from workshop_core import Project, absorb, open_model, streaming
from workshop_core.adapters import lora_recipe, stage_lora
from workshop_core.common import WorkshopError
from workshop_core.history import undo


def checkpoint(file, values, *, bf16=False):
    header = {}
    raw = bytearray()
    for key, value in values.items():
        a = np.asarray(value, "<f4")
        pos = len(raw)
        raw.extend(((a.view("<u4") >> 16).astype("<u2") if bf16 else a).tobytes())
        header[key] = dict(
            dtype="BF16" if bf16 else "F32",
            shape=list(a.shape),
            data_offsets=[pos, len(raw)],
        )
    h = json.dumps(header).encode()
    file.write_bytes(struct.pack("<Q", len(h)) + h + raw)


class Static(unittest.TestCase):
    def setUp(self):
        f = tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.home = Path(f.name)
        self.ckpt = self.home / "weights.safetensors"
        self.folder = self.home / "adapter"
        self.folder.mkdir()
        self.params = self.folder / "adapter_model.safetensors"
        self.metadata = self.folder / "adapter_config.json"
        self.rng = np.random.default_rng(641)
        self.W = self.f(12, 10)
        self.b = self.f(12)
        self.A = self.f(2, 10)
        self.B = self.f(12, 2)
        self.main = {"fc.weight": self.W, "fc.bias": self.b}
        self.lora = {"fc.lora_A.weight": self.A, "fc.lora_B.weight": self.B}
        self.config = {"peft_type": "LORA", "r": 2, "lora_alpha": 4}

    def f(self, *s):
        return self.rng.normal(size=s).astype("f4")

    def project(self, items=None, *, bf16=False):
        checkpoint(self.ckpt, items or self.main, bf16=bf16)
        return Project(self.ckpt, self.home / "edits")

    def adapter(self, items=None, config=None, **overrides):
        self.metadata.write_text(
            json.dumps(dict(config or self.config, **overrides)), "utf8"
        )
        checkpoint(self.params, items or self.lora)
        return self.folder

    def test_preview_commit_missing_sources_and_recovery(self):
        j = self.project()
        p = self.adapter({**self.lora, "fc.base_layer.bias": self.b}, bias="lora_only")
        info = stage_lora(j, p, preview=True)
        self.assertEqual((info["changes"], info["identities"]), (1, 1))
        self.assertEqual(list((j.root / "revisions").iterdir()), [])
        revision = stage_lora(j, self.params, expect=info["plan_sha256"])["revision"]
        self.params.unlink()
        self.metadata.unlink()
        saved = self.home / "result"
        j.bake(revision, saved, weights_only=True)
        model = open_model(saved / "model/weights.safetensors")
        np.testing.assert_array_equal(model.read("fc.bias"), self.b)
        np.testing.assert_allclose(
            model.read("fc.weight"), self.W + 2 * (self.B @ self.A), atol=1e-6
        )
        expected = self.ckpt.read_bytes()
        self.ckpt.unlink()
        undo(saved, j.root, self.home / "recovered")
        self.assertEqual(
            (self.home / "recovered/model/weights.safetensors").read_bytes(), expected
        )

    def test_preview_verifies_both_sources_and_parent(self):
        j = self.project()
        p = self.adapter()
        digest = stage_lora(j, p, preview=True)["plan_sha256"]
        for opts in (dict(strength=0.5), dict(limits={"max_abs": 99})):
            with self.assertRaisesRegex(WorkshopError, "Review"):
                stage_lora(j, p, expect=digest, **opts)
        self.adapter(lora_alpha=9)
        with self.assertRaisesRegex(WorkshopError, "Review"):
            stage_lora(j, p, expect=digest)
        self.adapter({"fc.lora_A.weight": self.A * 2, "fc.lora_B.weight": self.B})
        with self.assertRaisesRegex(WorkshopError, "Review"):
            stage_lora(j, p, expect=digest)
        self.assertEqual(list((j.root / "revisions").iterdir()), [])
        self.adapter()
        r = j.stage(
            dict(edits=[dict(target="fc.bias", op="add", slice=[2], value=0.2)])
        )
        with self.assertRaisesRegex(WorkshopError, "Review"):
            stage_lora(j, p, parent=r, expect=digest)
        p0 = stage_lora(j, p, parent=r, preview=True)["plan_sha256"]
        rev = stage_lora(j, p, parent=r, expect=p0)["revision"]
        np.testing.assert_array_equal(j.read("fc.bias", rev), j.read("fc.bias", r))

    def test_factor_pins_and_configuration_are_rechecked(self):
        j = self.project()
        self.adapter()
        recipe, folder, report = lora_recipe(self.ckpt, self.folder)
        self.assertEqual(report[0]["rank"], 2)
        self.adapter({"fc.lora_A.weight": self.A, "fc.lora_B.weight": -self.B})
        with self.assertRaisesRegex(WorkshopError, "checksum changed"):
            j.stage(recipe, source_dir=folder)
        plan, folder, _, commit = absorb.prepare(j, self.folder)
        self.metadata.write_text('{"peft_type":"IA3"}')
        with self.assertRaisesRegex(WorkshopError, "changed"):
            j.stage(plan, source_dir=folder, validate=commit)
        self.assertEqual(list((j.root / "revisions").iterdir()), [])

    def test_streamed_dora_and_partial_strength(self):
        j = self.project()
        mag = self.f(12)
        p = self.adapter({**self.lora, "fc.lora_magnitude_vector": mag}, use_dora=True)
        pre = self.W + 2 * (self.B @ self.A)
        wanted = pre * (mag / np.linalg.norm(pre, axis=1))[:, None]
        with (
            patch.object(streaming, "ELEMENTS", 24),
            patch(
                "workshop_core.history.edit_tensor",
                side_effect=AssertionError("full allocation"),
            ),
        ):
            r = stage_lora(j, p, strength=0.25)
            np.testing.assert_allclose(
                j.read("fc.weight", r["revision"]),
                0.75 * self.W + 0.25 * wanted,
                atol=4e-7,
            )
        self.assertEqual(set(r["storage"]), {"fc.weight"})

    def test_transposed_embedding_and_ia3_companion(self):
        j = self.project(dict(table=self.W.T, post=self.W, post_offset=self.b))
        v = self.f(12)
        p = self.adapter(
            {
                "e.lora_embedding_A": self.A,
                "e.lora_embedding_B": self.B,
                "e.lora_magnitude_vector": v,
            },
            use_dora=True,
        )
        r = stage_lora(j, p, targets={"e": "table"})["revision"]
        d = self.W + (self.B @ self.A) * 2
        np.testing.assert_allclose(
            j.read("table", r),
            (d * (v / np.linalg.norm(d, axis=1))[:, None]).T,
            atol=4e-7,
        )
        p = self.adapter({"m.ia3_l": v[:, None]}, {"peft_type": "IA3"})
        with patch.object(streaming, "ELEMENTS", 26):
            r2 = stage_lora(
                j, p, parent=r, targets={"m": dict(target="post", bias="post_offset")}
            )["revision"]
        np.testing.assert_array_equal(j.read("post", r2), self.W * v[:, None])
        np.testing.assert_array_equal(j.read("post_offset", r2), self.b * v)
        np.testing.assert_array_equal(j.read("table", r2), j.read("table", r))

    def test_ia3_input_output_and_bias(self):
        j = self.project(
            {
                "fc.weight": self.W,
                "fc.bias": np.zeros(12),
                "last.weight": self.W.T,
                "last.bias": np.ones(10),
            }
        )
        v = self.f(12)
        p = self.adapter(
            {
                "base_model.model.fc.ia3_l": v[:, None],
                "base_model.model.last.ia3_l": v[None, :],
            },
            {"peft_type": "IA3", "feedforward_modules": ["last"]},
        )
        r = stage_lora(j, p)
        self.assertEqual((r["changes"], r["identities"]), (2, 1))
        np.testing.assert_array_equal(
            j.read("fc.weight", r["revision"]), self.W * v[:, None]
        )
        np.testing.assert_array_equal(
            j.read("last.weight", r["revision"]), self.W.T * v
        )
        np.testing.assert_array_equal(j.read("last.bias", r["revision"]), np.ones(10))
        with self.assertRaises(WorkshopError):
            stage_lora(
                j,
                self.adapter(
                    {"fc.ia3_l": v[:, None]},
                    {"peft_type": "IA3", "feedforward_modules": ["fc"]},
                ),
            )

    def test_conv_and_lora_bias(self):
        w = self.f(12, 10, 2, 3)
        shift = self.f(12)
        j = self.project({"fc.weight": w, "fc.bias": self.b})
        a = self.f(2, 10, 2, 3)
        p = self.adapter(
            {
                "fc.lora_A.weight": a,
                "fc.lora_B.weight": self.B[:, :, None, None],
                "fc.lora_B.bias": shift,
            },
            lora_bias=True,
        )
        rev = stage_lora(j, p)["revision"]
        np.testing.assert_allclose(
            j.read("fc.weight", rev),
            w + 2 * np.einsum("or,rihw->oihw", self.B, a),
            atol=1e-6,
            rtol=2e-6,
        )
        np.testing.assert_array_equal(j.read("fc.bias", rev), self.b + 2 * shift)

    def test_loha_and_lokr_independent_tiles(self):
        j = self.project()
        x, y = self.f(12, 2), self.f(2, 10)
        p = self.adapter(
            {
                "fc.hada_w1_a": self.B,
                "fc.hada_w1_b": self.A,
                "fc.hada_w2_a": x,
                "fc.hada_w2_b": y,
            },
            {"peft_type": "LOHA", "alpha": 3, "r": 2},
        )
        with patch.object(streaming, "ELEMENTS", 24):
            rev = stage_lora(j, p)["revision"]
        np.testing.assert_allclose(
            j.read("fc.weight", rev),
            self.W + 1.5 * (self.B @ self.A) * (x @ y),
            atol=4e-6,
        )
        a, b, c, t = self.f(4, 2), self.f(2, 2), self.f(3, 2), self.f(2, 5)
        self.adapter(
            {
                "fc.lokr_w1_a": a,
                "fc.lokr_w1_b": b,
                "fc.lokr_w2_a": c,
                "fc.lokr_w2_b": t,
            },
            {"peft_type": "LOKR", "alpha": 2, "r": 2},
        )
        with patch.object(streaming, "ELEMENTS", 29):
            rev = stage_lora(j, p)["revision"]
        np.testing.assert_allclose(
            j.read("fc.weight", rev), self.W + np.kron(a @ b, c @ t), atol=1e-6
        )

    def test_dynamic_options_or_missing_components_fail_as_a_unit(self):
        j = self.project()
        plans = [
            (None, {"alora_invocation_tokens": [1, 2]}),
            (None, {"target_parameters": ["fc.weight"]}),
            (None, {"layer_replication": [[2, 3]]}),
            (None, {"init_lora_weights": "pissa"}),
            (None, {"use_qalora": True}),
            (None, {"r": 1}),
            (None, {"use_dora": True}),
            (None, {"use_rslora": 1}),
            (None, {"bias": "lora_only"}),
            (None, {"lora_bias": True}),
            (None, {"modules_to_save": ["extra"]}),
            (None, {"rank_pattern": {"fc": 3}}),
            (None, {"alpha_pattern": {"missing": 5}}),
            (None, {"fan_in_fan_out": True}),
            ({**self.lora, "fc.lora_magnitude_vector": self.b}, {}),
            ({**self.lora, "fc.something": self.b}, {}),
            ({"fc.lora_A.weight": self.A}, {}),
            ({"fc.lora_A.weight": self.A, "fc.lora_B.weight": self.B.T}, {}),
            ({**self.lora, "foo.bias": self.b}, {"bias": "all"}),
            (
                {**self.lora, "fc.base_layer.bias": self.b, "fc.lora_B.bias": self.b},
                {"bias": "all", "lora_bias": True},
            ),
            ({**self.lora, "fc.weight": self.W}, {"modules_to_save": ["fc"]}),
        ]
        for i, (t, kw) in enumerate(plans):
            with self.subTest(i=i), self.assertRaises(WorkshopError):
                stage_lora(j, self.adapter(t, **kw))
        self.assertEqual(list((j.root / "revisions").iterdir()), [])

    def test_zero_norm_and_declared_identity(self):
        j = self.project()
        p = self.adapter({**self.lora, "fc.lora_A.weight": np.zeros_like(self.A)})
        self.assertEqual(stage_lora(j, p, preview=True)["identities"], 1)
        with self.assertRaisesRegex(WorkshopError, "identity"):
            stage_lora(j, p)
        bad = {
            "op": "fold",
            "target": "fc.weight",
            "rule": "dora",
            "params": dict(A=self.W, B=-np.eye(12), magnitude=self.b),
        }
        with self.assertRaisesRegex(WorkshopError, "zero length"):
            j.stage(dict(edits=[bad]))
        self.assertEqual(list((j.root / "revisions").iterdir()), [])

    def test_missing_bias_and_duplicate_targets(self):
        j = self.project({"fc.weight": self.W, "base_model.fc.weight": self.W})
        with self.assertRaisesRegex(WorkshopError, "companion bias"):
            stage_lora(
                j, self.adapter({**self.lora, "fc.lora_B.bias": self.b}, lora_bias=True)
            )
        q = {"base_model." + k: v for k, v in self.lora.items()}
        with self.assertRaisesRegex(WorkshopError, "explicit target"):
            stage_lora(j, self.adapter(q))
        with self.assertRaisesRegex(WorkshopError, "Overlapping"):
            stage_lora(
                j,
                self.adapter({**self.lora, **q}),
                targets={"fc": "fc.weight", "base_model.fc": "fc.weight"},
            )

    def test_bf16_rounding_is_not_an_identity(self):
        j = self.project({"fc.weight": np.ones_like(self.W)}, bf16=True)
        p = self.adapter(
            {
                "fc.lora_A.weight": np.ones_like(self.A),
                "fc.lora_B.weight": np.full_like(self.B, 0.0001),
            }
        )
        self.assertEqual(stage_lora(j, p, preview=True)["identities"], 0)
        with self.assertRaisesRegex(WorkshopError, "survived"):
            stage_lora(j, p)
        self.assertEqual(list((j.root / "revisions").iterdir()), [])
        r = stage_lora(j, p, strength=16)
        self.assertGreater(r["storage"]["fc.weight"]["max_rounding"], 0)
        np.testing.assert_array_equal(
            j.read("fc.weight", r["revision"]), np.full_like(self.W, 1 + 1 / 128)
        )

    def test_fold_validation_refuses_unknown_fields_or_conflicting_parts(self):
        j = self.project()
        q = dict(
            op="fold",
            target="fc.weight",
            rule="low_rank",
            params=dict(A=self.A, B=self.B),
        )
        for v in [
            dict(extra=True),
            dict(rule="noop"),
            dict(params=dict(A=self.A, B=self.B, C=self.B)),
            dict(transpose=1),
            dict(params=dict(A=self.A)),
            dict(params=dict(A=self.A * np.nan, B=self.B)),
        ]:
            with self.assertRaises(ValueError):
                j.stage(dict(edits=[dict(q, **v)]))
        q = dict(
            op="fold",
            target="fc.weight",
            rule="gain_input",
            params=dict(gain=self.f(10)),
        )
        with self.assertRaisesRegex(WorkshopError, "strength"):
            j.stage(dict(edits=[dict(q, scale=0.2)]))


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "peft", "safetensors")
    ),
    "Optional PEFT inference comparison",
)
class Reference(unittest.TestCase):
    def test_bake_then_infer_without_adapters(self):
        import runpy

        file = Path(__file__).resolve().parents[1] / "examples" / "verify_adapters.py"
        result = runpy.run_path(str(file))["reference"](sys.executable)
        self.assertFalse(result["frameworks_loaded"])
        self.assertEqual(len(result["cases"]), 18)
        self.assertTrue(
            all(row["exact_undo"] and row["effect"] > 1e-4 for row in result["cases"])
        )
