import json, unittest, tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file
from neuronkit.checkpoint_density import run, inspect_files
from wsp_tools.wsp_live_surgery import LiveChain


class CheckpointDensity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.old = self.base / "old.safetensors"
        self.new = self.base / "new.safetensors"

    def weights(self, n, dtype=torch.float16):
        return dict(
            gate=torch.ones(n, 4, dtype=dtype),
            up=torch.ones(n, 4, dtype=dtype),
            down=torch.ones(4, n, dtype=dtype),
            suv_gate=torch.ones(n, dtype=dtype),
            suv_up=torch.ones(n, dtype=dtype),
        )

    def test_clean_and_diagnostic(self):
        save_file(self.weights(3), self.old)
        save_file(self.weights(6), self.new)
        path = self.base / "info.json"
        q = run(self.new, previous=self.old, output=path, require_growth=True)
        self.assertEqual(q, json.loads(path.read_bytes()))
        self.assertEqual(q["unchanged_prefix"], 3)
        self.assertEqual(q["connected"], 6)
        self.assertTrue(q["sites"]["<root>"]["clean_extension"])
        self.assertEqual(q, LiveChain.inspect_checkpoint(self.new, previous=self.old))
        with self.assertRaises(ValueError):
            run(self.new, output=path)
        with self.assertRaises(ValueError):
            run(self.new, require_growth=True)

    def test_replaced_and_scaled(self):
        x = self.weights(4)
        x["gate"][1, 0] = 0.0
        x["down"][:, 3] = 0.0
        save_file(x, self.old)
        y = self.weights(6)
        y["gate"][1, 0] = -0.0
        y["up"][2] = 0.0
        y["down"][:, 4] = 0.0
        y["suv_up"][5] = 0.0
        save_file(y, self.new)
        v = inspect_files(self.new, previous=self.old)
        q = v["sites"]["<root>"]
        self.assertEqual(q["altered_prefix"], [1, 2, 3])
        self.assertEqual(q["blocked_added"], [4, 5])
        self.assertEqual(q["disconnected_prior"], [2])
        self.assertEqual(q["reconnected_prior"], [3])
        self.assertEqual(q["missing"]["up_scale"], [5])
        self.assertEqual(q["missing"]["down"], [4])
        self.assertEqual(q["storage"]["up"]["nonzero"], 20)
        with self.assertRaises(ValueError):
            run(self.new, previous=self.old, require_growth=True)

    def test_split_and_compact(self):
        obj = self.weights(5, torch.bfloat16)
        save_file({"a." + k + "_proj.weight": obj[k] for k in ["gate", "up"]}, self.old)
        save_file(
            {
                "a.down_proj.weight": obj["down"],
                "b.g": obj["gate"],
                "b.u": obj["up"],
                "b.d": obj["down"].clone(),
                "b.sg": obj["suv_gate"],
                "b.su": obj["suv_up"],
            },
            self.new,
        )
        before = self.new.read_bytes()
        z = inspect_files(self.base)
        self.assertEqual(z["selected"], 2)
        self.assertEqual(z["connected"], 10)
        self.assertEqual(z["sites"]["a"]["storage"]["up"]["dtype"], "bfloat16")
        self.assertEqual(z["sites"]["b"]["storage"]["down"]["density"], 1.0)
        p = inspect_files([self.new, self.old], sites=["b"])
        self.assertEqual(p["discovered"], 2)
        self.assertEqual(p["selected"], 1)
        self.assertEqual(before, self.new.read_bytes())
        with self.assertRaises(ValueError):
            inspect_files(self.old)
        with self.assertRaises(ValueError):
            inspect_files(self.base, sites=["c"])
        with self.assertRaises(ValueError):
            inspect_files([self.new, self.new])
        with self.assertRaises(ValueError):
            inspect_files(self.base, max_bytes=12)

    def test_invalid_inputs(self):
        x = self.weights(3)
        x["up"][0, 0] = float("nan")
        save_file(x, self.old)
        with self.assertRaises(ValueError):
            inspect_files(self.old)
        y = self.weights(2)
        del y["suv_up"]
        save_file(y, self.new)
        with self.assertRaises(ValueError):
            inspect_files(self.new)
        with self.assertRaises(ValueError):
            inspect_files(self.base)
        with self.assertRaises(ValueError):
            inspect_files([])
        with self.assertRaises(ValueError):
            inspect_files(self.base / "absent.safetensors")

    def test_bias_and_non_float(self):
        a = self.weights(2)
        save_file(
            {
                "gate_proj.weight": a["gate"],
                "up_proj.weight": a["up"],
                "down_proj.weight": a["down"],
                "gate_proj.bias": a["suv_gate"],
            },
            self.old,
        )
        save_file(self.weights(3, torch.int16), self.new)
        with self.assertRaisesRegex(ValueError, "bias"):
            inspect_files(self.old)
        with self.assertRaisesRegex(ValueError, "floating"):
            inspect_files(self.new)
