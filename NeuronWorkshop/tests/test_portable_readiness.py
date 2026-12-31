"""Backend checks run outside the parent interpreter."""
import subprocess
import unittest
from unittest import mock

from workshop_core.cli import doctor
from workshop_core.readiness import inventory, probe


class Readiness(unittest.TestCase):
    def test_numpy_without_workshop(self):
        self.assertTrue(inventory()["minimum_ready"])
        row = doctor(check=["numpy"])["imports"]
        self.assertTrue(row["ok"], row)
        self.assertEqual(row["passed"], 1)
        self.assertEqual(row["workshop_modules"], 0)

    def test_stopped_extension(self):
        partial = b'other output\nNW208 ["begin", "numpy", ""]\nNW208 ["ok", "numpy", ""]\nNW208 ["begin", "torch", ""]\n'
        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["python"], 3,output=partial)):
            row=probe(["numpy","torch","onnx"])
        self.assertFalse(row["ok"])
        self.assertEqual(row["passed"],1)
        self.assertTrue(row["timed_out"])
        self.assertIn("torch",row["errors"])
        self.assertEqual(row["pending"],["onnx"])
        with mock.patch("subprocess.run",return_value=subprocess.CompletedProcess([],42,partial)):
            second=probe(["numpy","torch","onnx"])
        self.assertFalse(second["ok"])
        self.assertIn("42",second["errors"]["torch"])

    def test_missing_and_invalid(self):
        for arg in (["os"],["numpy","numpy"],[]):
            with self.assertRaises(ValueError):
                probe(arg)
        with self.assertRaises(ValueError):
            probe(["numpy"],timeout=float("nan"))
        out=b'NW208 ["begin", "numpy", ""]\nNW208 ["error", "numpy", "no dll"]\n'
        with mock.patch("subprocess.run",return_value=subprocess.CompletedProcess([],0,out)):
            result=probe(["numpy"])
        self.assertFalse(result["ok"])
        self.assertEqual(result["errors"],{"numpy":"no dll"})
