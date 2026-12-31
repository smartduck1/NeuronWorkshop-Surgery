import json
from pathlib import Path
import tempfile
import unittest

from neuronkit.campaign import file_id
from neuronkit.circuit_demo import run, _validate_expression


class TestCircuitDemo(unittest.TestCase):
    def test_live(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "experiment"
            report = run(p, expression=" (65 - 217) * 43")
            self.assertTrue(report["passed"])
            self.assertTrue(report["restored"])
            self.assertEqual(report["weights"], file_id(p / "circuit.safetensors"))
            self.assertEqual(report["cases"], file_id(p / "cases.json"))
            self.assertEqual(report["example"]["output"], "-6536")
            self.assertEqual(report["control"]["measured"]["swap"], ["336!", "285!"])
            for key in ("stable", "recovered", "retained"):
                self.assertEqual(report["test"][key], 128)
            self.assertEqual(report["test"]["disconnected"], 0)
            self.assertEqual(report["sign_status"], "outside")
            self.assertEqual(len(json.loads((p / "cases.json").read_text())), 128)
            with self.assertRaises(FileExistsError):
                run(p)

    def test_alphabet(self):
        for q in (None, "n", "a-3", "2" * 65, "3|4", "8-1!", "2**3\n"):
            with self.assertRaises(ValueError):
                _validate_expression(q)
