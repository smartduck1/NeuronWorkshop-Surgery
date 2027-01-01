"""Synthetic operator, numerical, closure, provenance, tamper and atomic rollback tests. CPU, offline."""

from pathlib import Path
import tempfile, sys, unittest, os, shutil
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
import numpy as np
from torch import nn
from safetensors.torch import save_file, load_file
from transfer import fit, apply
from surgery import cycle, transplant, collapse
from pilot import immutable, journal, sha, recipe, lock, evaluate
from wide import Wide
from directions import padded

HERE = Path(__file__).resolve().parent
TOOLS = (
    HERE.parent
    if (HERE.parent / "wsp_surgery.py").exists()
    else (Path(__file__).resolve().parent.parent)
)
sys.path.insert(0, str(TOOLS.parent))
import wsp_tools

if (HERE / "stage/wsp_tools").is_dir():
    wsp_tools.__path__ = [str(HERE / "stage/wsp_tools"), *wsp_tools.__path__]
from wsp_tools import wsp_vision_transplant as vision
from wsp_tools.wsp_spectral import matrix_spectral_stats


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.p = Path(self.temp.name)

    def test_zero(self):
        for a in [torch.zeros(5, 9), torch.zeros(1, 1)]:
            r = matrix_spectral_stats(a)
            self.assertEqual((r["r95"], r["r99"], r["effective_rank"]), (0, 0, 0))
        self.assertEqual(
            matrix_spectral_stats(torch.eye(4) * 1.0e-23)["effective_rank"], 4.0
        )
        self.assertEqual(matrix_spectral_stats(torch.ones(4, 9))["r99"], 1)
        for a in (torch.empty(0, 2), torch.ones(3), torch.tensor([[torch.inf]])):
            with self.assertRaises(ValueError):
                matrix_spectral_stats(a)

    def test_unknown(self):
        from abstain import decide

        policy = {"model": "m", "minimum": [0.1, 0.1], "quantile": 0.1}
        self.assertEqual(decide(policy, "m", 0, [1] + [0] * 9, 0), 0)
        self.assertIsNone(decide(policy, "m", 0, [1] + [0] * 9, 1))
        self.assertIsNone(decide(policy, "m", 0, [0.01] + [0] * 9, 0))
        with self.assertRaises(ValueError):
            decide(policy, "other", 1, [1] * 10, 1)
        with self.assertRaises(ValueError):
            decide(policy, "m", 1, [np.nan] * 10, 1)

    def test_loop(self):
        for fn, why in [
            (lambda x: -x, "cycle"),
            (lambda x: x, "fixed point"),
            (lambda x: x * 10, "unsafe"),
            (lambda x: x * float("nan"), "unsafe"),
            (lambda x: x + 0.01, "budget"),
        ]:
            self.assertEqual(cycle(fn, torch.ones(3))[1], why)
        with self.assertRaises(ValueError):
            cycle(lambda x: x, torch.ones(1), limit=65)

    def test_collapse(self):
        x = torch.randn(50, 20)
        self.assertFalse(collapse(x, x)["blocked"])
        for a in [
            x * 8,
            x * 0,
            x * torch.nan,
            x[:, :1].expand_as(x),
            torch.ones_like(x),
        ]:
            self.assertTrue(collapse(x, a)["blocked"])

    def pairs(self):
        host = torch.randn(40, 5)
        source = host[:, :3].clone()
        parent = torch.tensor([[0.5, 0.2, 0, 0, 0], [0, 0.6, 0.1, 0, 0]])
        donor = torch.tensor(
            [[0.55, 0.21, 0], [0, 0.62, 0.11], [0.1, 0, 0], [0, 0.1, 0]]
        )
        pairs = dict(
            source=source.numpy(),
            host=host.numpy(),
            protected=np.eye(5)[3:],
            output_map=np.eye(2, 4),
            holdout=np.arange(40) >= 30,
            source_ids=np.arange(40),
            host_ids=np.arange(40),
        )
        return donor, parent, pairs

    def test_transfer(self):
        donor, parent, d = self.pairs()
        a, b, c, out = [self.p / x for x in ["a", "b", "c.npz", "accepted"]]
        save_file({"from": donor}, a)
        save_file({"into": parent, "keep": torch.eye(4)}, b, metadata={"format": "pt"})
        np.savez(c, **d)
        old = sha(b)
        r = apply(a, "from", b, "into", c, out, limit=0.3)
        self.assertTrue(r["accepted"], r)
        self.assertEqual(r["gains"], 10)
        self.assertLess(r["guard_leak"], 1.0e-7)
        self.assertEqual(old, sha(b))
        self.assertTrue(
            torch.equal(load_file(out / "model.safetensors")["keep"], torch.eye(4))
        )
        with self.assertRaises(ValueError):
            apply(a, "from", b, "into", c, out)
        d["source"][30:] *= -1
        np.savez(c, **d)
        r = apply(a, "from", b, "into", c, self.p / "bad", limit=0.3)
        self.assertFalse(r["accepted"])
        self.assertFalse((self.p / "bad/model.safetensors").exists())

    def test_invalid_pairs(self):
        a, b, d = self.pairs()
        for field, val in [
            ("host_ids", d["host_ids"][::-1]),
            ("protected", np.eye(5)),
            ("holdout", np.ones(40)),
            ("source", np.zeros_like(d["source"])),
            ("output_map", np.eye(4)),
        ]:
            bad = dict(d)
            bad[field] = val
            with self.assertRaises(ValueError):
                fit(a, b, bad)
        with self.assertRaises(ValueError):
            transplant(torch.eye(2), torch.ones(2, 2), torch.ones(1, 2), None)

    def test_lineage(self):
        plan = immutable(self.p / "plan.json", {"x": 1})
        fn = self.p / "step-0000000.json"
        cp = self.p / "accepted-0000000.safetensors"
        cp.write_bytes(b"a")
        h = immutable(
            fn,
            dict(
                run=plan,
                parent=None,
                step=0,
                previous=None,
                checkpoint=dict(file=cp.name, sha=sha(cp)),
            ),
        )
        immutable(
            self.p / "step-0000001.json", dict(run=plan, parent=0, previous=h, step=1)
        )
        self.assertEqual(len(journal(self.p)), 2)
        cp.write_bytes(b"b")
        with self.assertRaises(ValueError):
            journal(self.p)
        cp.write_bytes(b"a")
        fn.write_bytes(fn.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            journal(self.p)
        with lock(self.p):
            with self.assertRaises(OSError):
                with lock(self.p):
                    pass
        with lock(self.p):
            pass

    def test_supervision(self):
        from bot import seals, run

        (self.p / "STOP").touch()
        run(self.p, self.p, 3, 60, 72, 400, 200, 2)
        self.assertFalse((self.p / "plan.json").exists())
        immutable(self.p / "seals/0000001.json", dict(steps=1, digest="changed"))
        with self.assertRaises(ValueError):
            seals(self.p, 0)
        immutable(self.p / "step-0000000.json", dict(step=0))
        with self.assertRaises(ValueError):
            seals(self.p, 1)

    def test_padding(self):
        z = torch.arange(4 * 6 * 3).reshape(24, 3)
        self.assertTrue(
            torch.equal(padded(z, "up_proj.weight"), padded(z.T, "down_proj.weight"))
        )
        self.assertEqual(padded(z, "a")[1, 0, 0], 18.0)

    def mock(self):
        class TestLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = NS(hidden_size=32)
                self.table = nn.Embedding(12, 32)
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].self_attn = nn.Module()
                self.layers[0].self_attn.o_proj = nn.Linear(32, 32, bias=False)

            def forward(self, input_ids):
                z = self.layers[0].self_attn.o_proj(self.table(input_ids))
                return NS(logits=z)

        mm = vision._MockMultimodalWrapper(TestLM(), d_vis=16, n_vis_layers=5).eval()
        return mm, lambda *args, **kwargs: NS(input_ids=torch.tensor([[1, 2, 3, 4]]))

    def test_bridge(self):
        mm, t = self.mock()
        del mm.multi_modal_projector
        mm.random_linear = nn.Linear(16, 32).eval()
        report = vision.transplant_vision_into_loop(mm, t, mm.lm.layers, [0], rank=2)
        self.assertFalse(report["applied"])
        self.assertEqual(report["bridge"], "fallback_orthonormal")

    def test_live(self):
        mm, t = self.mock()
        initial = mm.lm.layers[0].self_attn.o_proj.weight.detach().clone()

        class Refuse:
            def baseline(self, _):
                return True

            def assess(self, *args, **kwargs):
                return dict(accepted=False)

        path = self.p / "out.safetensors"

        def edit(**kwargs):
            return vision.transplant_vision_into_loop(
                mm, t, mm.lm.layers, [0], rank=2, out_lora_path=path, **kwargs
            )

        self.assertFalse(edit(live_chain=Refuse())["applied"])
        with patch.object(vision, "export_diff_to_lora", side_effect=OSError):
            with self.assertRaises(OSError):
                edit()
        self.assertTrue(torch.equal(initial, mm.lm.layers[0].self_attn.o_proj.weight))
        self.assertFalse(path.exists())
        r = edit()
        self.assertTrue(r["applied"])
        self.assertIn("lm.layers.0.self_attn.o_proj.lora_A.weight", load_file(path))
        with self.assertRaises(FileExistsError):
            edit()


if __name__ == "__main__":
    unittest.main(verbosity=2)
