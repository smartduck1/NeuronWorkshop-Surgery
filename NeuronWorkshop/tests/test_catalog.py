from unittest import TestCase
from neuronkit import catalog
import ast
import json


class TestCatalog(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = catalog.entries()
        cls.index = {v["name"]: v for v in cls.data}

    def test_cross_references(self):
        self.assertGreater(len(self.index), 250)
        self.assertEqual(len(self.data), len(self.index))
        self.assertTrue(all(x["purpose"] and x["group"] in catalog.GROUPS for x in self.data))
        for x in self.data:
            self.assertTrue(set(x["related"]) <= set(self.index))
            self.assertTrue((catalog.ROOT / x["source"]).is_file())
            self.assertTrue(all((catalog.ROOT / z).is_file() for z in x["tests"]))
            for f in x["api"] + x["bridge"]:
                if "(" in f["call"]:
                    sig = f["call"][f["call"].index("(") :]
                    ast.parse("def function" + sig + ": pass")

    def test_query(self):
        for phrase, label in [
            ("zero neurons", "channel_report"),
            ("trace_conditions", "signal_errors"),
            ("repair_clock", "event_repair"),
            ("weave", "weave"),
            ("nerons zero", "channel_report"),
            ("neuronkit.amplitude", "amplitude"),
        ]:
            self.assertEqual(catalog.search(self.data, phrase)[0]["name"], label)
        self.assertEqual(catalog.search(self.data, "missingzz"), [])
        self.assertEqual(len(catalog.search(self.data, "")), len(self.data))

    def test_bridge_and_tests(self):
        item = self.index["event_repair"]
        self.assertIn("LiveChain.repair_clock", [i["name"] for i in item["bridge"]])
        self.assertIn("tests/test_event_repair.py", item["tests"])
        self.assertIn("bounds", item["related"])
        self.assertEqual(json.loads(json.dumps(self.data)), self.data)
        with self.assertRaises(ValueError):
            catalog.show([], top=0)
