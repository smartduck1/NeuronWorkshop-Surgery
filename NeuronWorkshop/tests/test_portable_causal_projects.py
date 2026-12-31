"""Stored edits with native intermediate readback across three model families."""

import unittest, importlib.util, tempfile, argparse, io
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
from workshop_core import Project
from workshop_core.causal import compare_sites
from workshop_core.common import load, json_new
from workshop_core import cli


class Cases(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="probe path ")
        self.addCleanup(t.cleanup)
        self.root = p = Path(t.name)
        self.model = p / "classify.npz"
        self.h = p / "history"
        np.savez(self.model, w=np.eye(2, dtype="f"), q=np.eye(2, dtype="f"))
        self.recipe = dict(edits=[dict(target="w", op="set", slice=[0, 0], value=-1)])
        self.runner = dict(
            type="dense", layers=[dict(weight="w", activation="relu"), dict(weight="q")]
        )
        self.plan = dict(input=[3, 2], good=0, bad=1)
        parser = argparse.ArgumentParser()
        cli.add_commands(parser.add_subparsers(dest="action"))
        self.args = parser.parse_args

    def test_cli_and_dense(self):
        p = self.root
        project = Project(self.model, self.h)
        rev = project.stage(self.recipe)
        json_new(p / "runner.json", self.runner)
        json_new(p / "pick.json", self.plan)
        args = self.args(
            [
                "intervene",
                str(self.model),
                str(self.h),
                rev[:9],
                str(p / "pick.json"),
                "--runner",
                str(p / "runner.json"),
                "--out",
                str(p / "result.json"),
            ]
        )
        with redirect_stdout(io.StringIO()):
            cli.dispatch(args)
        r = load(p / "result.json")
        self.assertTrue(r["same_input"])
        self.assertEqual((r["reference"], r["trial"]), (1.0, -2.0))
        self.assertEqual(r["readout"], "1.q")
        self.assertEqual([x["restoration"] for x in r["effects"]], [1.0, 1.0])
        self.assertEqual(
            cli.execute(self.args(["history", str(self.h)]))["base"], project.base_id
        )
        with self.assertRaises(ValueError):
            cli.execute(args)
        with self.assertRaises(ValueError):
            compare_sites(project, rev, self.runner, dict(self.plan, good=1))
        for opt in (["--fixed", "--split", "test"], ["--fixed", "--size", "20"]):
            with self.assertRaises(ValueError):
                cli.execute(self.args(["challenge", str(p / "hard.json"), *opt]))
        cli.execute(self.args(["challenge", str(p / "hard.json"), "--fixed"]))
        self.assertEqual(len(load(p / "hard.json")["cases"]), 40)

    @unittest.skipUnless(
        all(importlib.util.find_spec(k) for k in ("onnx", "onnxruntime")), "ONNX"
    )
    def test_onnx_residual(self):
        import onnx
        from onnx import helper as h

        for external in (False, True):
            name = self.root / f"tiny {external}.onnx"

            def tensor(k):
                return h.make_tensor_value_info(k, onnx.TensorProto.FLOAT, [None, 2])

            ops = [
                h.make_node("MatMul", ["x", "w"], ["first"]),
                h.make_node("Relu", ["first"], ["positive"]),
                h.make_node("Add", ["positive", "first"], ["residual"]),
            ]
            g = h.make_graph(
                ops,
                "two paths",
                [tensor("x")],
                [tensor("residual")],
                initializer=[onnx.numpy_helper.from_array(np.eye(2, dtype="f"), "w")],
            )
            doc = h.make_model(g, opset_imports=[h.make_opsetid("", 16)], ir_version=8)
            onnx.save_model(
                doc,
                name,
                save_as_external_data=external,
                all_tensors_to_one_file=True,
                location="data.bin",
                size_threshold=0,
            )
            original = name.read_bytes()
            project = Project(name, self.root / f"onnx {external}")
            rev = project.stage(self.recipe)
            runtime = dict(type="onnx", layers=["first", "positive"])
            info = compare_sites(project, rev, runtime, self.plan)
            self.assertEqual((info["reference"], info["trial"]), (2, -7))
            self.assertEqual([r["effect"] for r in info["effects"]], [9, 3])
            self.assertEqual([r["reverse_effect"] for r in info["effects"]], [9, 3])
            self.assertEqual(info["effects"][1]["restoration"], 1 / 3)
            self.assertEqual(name.read_bytes(), original)
            with self.assertRaises(ValueError):
                compare_sites(
                    project, rev, dict(runtime, layers=["residual"]), self.plan
                )

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(k) for k in ("torch", "transformers", "tokenizers")
        ),
        "HF",
    )
    def test_causal_lm(self):
        import torch, transformers as tr
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace

        p = self.root
        labels = ["[PAD]", "[UNK]", "[EOS]", "wind", "light", "on", "sea", "snow"]
        base = Tokenizer(
            WordLevel({w: i for i, w in enumerate(labels)}, unk_token="[UNK]")
        )
        base.pre_tokenizer = Whitespace()
        tok = tr.PreTrainedTokenizerFast(
            tokenizer_object=base,
            unk_token=labels[1],
            eos_token=labels[2],
            pad_token=labels[0],
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(371)
            net = tr.GPT2LMHeadModel(
                tr.GPT2Config(
                    vocab_size=len(labels),
                    n_embd=12,
                    n_layer=2,
                    n_head=2,
                    bos_token_id=2,
                    eos_token_id=2,
                    pad_token_id=0,
                    n_positions=24,
                )
            ).eval()
        net.save_pretrained(p / "text")
        tok.save_pretrained(p / "text")
        project = Project(p / "text", self.h)
        rev = project.stage(
            dict(
                edits=[
                    dict(
                        target="transformer.h.0.mlp.c_proj.bias",
                        op="add",
                        slice=[2],
                        value=0.5,
                    )
                ]
            )
        )
        result = compare_sites(
            project,
            rev,
            dict(type="transformers"),
            dict(input="light", good=" on sea", bad=" on snow", positions="all"),
        )
        self.assertEqual(result["fork"]["offset"], 1)
        self.assertEqual(result["fork"]["good_id"], 6)
        self.assertTrue(result["ratio_defined"])
        for row in result["effects"]:
            self.assertAlmostEqual(row["restoration"], 1.0)
            self.assertAlmostEqual(row["reverse_restoration"], 1.0)
        self.assertNotIn("snow", str(result))
