"""Packaged samples are selected by module. Never take a test or program from the browser."""
import unittest
from unittest.mock import patch
from workshop_core.proof import describe, exercise, _check
from workshop_core.workbench import _library
from workshop_core.studio import Studio
import tempfile


class Replays(unittest.TestCase):
    def test_reviewed_names_and_rejections(self):
        selected=describe("wsp_live_surgery")
        self.assertEqual(selected["module"],"wsp_tools.wsp_live_surgery")
        self.assertIn("def test",selected["code"])
        self.assertEqual(describe(selected["module"]),selected)
        for name in ("unittest","../tests/test_surgery.py","test_live.Thing.test_call","wsp_tools"):
            with self.assertRaises(ValueError):describe(name)
        with tempfile.TemporaryDirectory()as root:
            api=Studio(root)
            with self.assertRaises(ValueError):
                api.run(dict(action="exercise",module="wsp_live_surgery",test="anything"))
            with self.assertRaises(ValueError):
                api.run(dict(action="exercise",module=["wsp_live_surgery"]))

    def test_missing_or_changed_source_cannot_be_a_pass(self):
        r=describe("wsp_live_surgery")
        sample=_library()["examples"][r["test"]]
        with patch.dict(sample,{"sha256":"a"*64}):
            with self.assertRaises(ValueError):_check(r["test"],[r["module"]])

    def test_no_nested_sessions(self):
        with patch.dict("os.environ",{"NEURON_WORKSHOP_EXAMPLE_CHILD":"1"}):
            with self.assertRaises(ValueError):exercise("wsp_live_surgery")
