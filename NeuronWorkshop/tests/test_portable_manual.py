"""The terminal guide has one unambiguous argument contract per command."""

import json
import unittest

import workshop
from workshop_core import manual


def required_tokens(x):
    picked = {g["keys"][0] for g in x["exclusive"] if g["required"]}
    tokens = x["words"][:]
    for v in x["arguments"]:
        if not v["required"] and v["key"] not in picked:
            continue
        if v["flag"]:
            tokens.append(v["flag"])
        if v["kind"] != "switch":
            tokens.append(
                str(v["choices"][0])
                if v["choices"]
                else "3"
                if v["dtype"] in ("integer", "number")
                else "sample"
            )
    return tokens


class CommandGuide(unittest.TestCase):
    def test_every_parser(self):
        entries = manual.commands()
        p = workshop.command_parser(prog="python workshop.py")
        self.assertEqual(len(entries), len({r["name"] for r in entries}))
        self.assertGreater(len(entries), 100)
        for row in entries:
            with self.subTest(name=row["name"]):
                self.assertTrue(row["description"])
                self.assertEqual(row["words"], row["name"].split())
                data = p.parse_args(required_tokens(row))
                self.assertEqual(data.action, row["words"][0])
                for section in row["exclusive"]:
                    self.assertTrue(
                        set(section["keys"]) <= {v["key"] for v in row["arguments"]}
                    )

    def test_manual_carries_no_current_paths(self):
        text = json.dumps(manual.commands())
        self.assertNotIn(str(workshop.ROOT).replace("\\", "\\\\"), text)
        self.assertNotIn("AppData", text)
        self.assertNotIn(str(workshop.Path.home()).replace("\\", "\\\\"), text)
        self.assertNotIn("\x1b", manual.markdown())

    def test_lookup(self):
        rows = manual.find("bake")
        self.assertEqual(rows[0]["name"], "bake")
        self.assertIn("verify-recovery", {x["name"] for x in manual.find("--sha256")})
        md = manual.markdown(rows[:1])
        self.assertIn("### bake", md)
        self.assertIn("--with-recovery", md)
        self.assertNotIn("### kit install", md)
        with self.assertRaises(ValueError):
            manual.find(limit=0)
