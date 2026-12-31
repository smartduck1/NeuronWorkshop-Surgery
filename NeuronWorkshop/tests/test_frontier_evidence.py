"""Changing a single result must fail independent recounting."""

import importlib.util
from pathlib import Path
from unittest import TestCase, skipUnless

FILE = Path(__file__).resolve().parents[1] / "evidence/frontier.py"
DATA = FILE.with_suffix(".json")


def reader():
    spec = importlib.util.spec_from_file_location("frontier_evidence", FILE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@skipUnless(DATA.exists(), "only in the finished research distribution")
class TestRecount(TestCase):
    def test_recount(self):
        m = reader()
        v = m.read(DATA)
        self.assertGreaterEqual(len(m.verify(v)), 14)
        for keys in [
            ["media", "panels", "external", "panel", "listen", "transitions", 5],
            ["media", "panels", "B2", "board_deltas", 7],
            ["media", "switches", "external", "cells", "switched", 1, 2],
            ["media", "switches", "second", "scores", "complete", "stable_loss"],
            ["performance", "anchors", 0, "speed"],
            ["performance", "joint", 1, "scores", 0],
            ["familiar", "-72", "lost"],
            ["instructions", "challenge", "contracts", "details", "all", "transitions", 2, 1],
            ["instructions", "shift", "trigger_pairs", 0],
            ["integers", "reserved", "change", "lost"],
            ["added", "stored", "unchanged_prefix"],
            ["temporal", "current", "beyond", "agreement", "won"],
            ["relay", "census", "all", "trajectory", "011"],
            ["guard", "code", "results", "gained"],
            ["recovery", "norm", "added_rows"],
            ["recovery", "text", "paths", 7],
            ["recovery", "external", "changes", 1, 3],
            ["recovery", "checks", "retained_-113", "same"],
            ["recovery", "use", "reading", "up", "9", "rounded"],
            ["retry", "repeat", "primary", "frequencies", 13],
            ["retry", "repeat", "host", "fixed_loss"],
            ["motion", "difficult", "reconstruction", "prediction", "inside"],
            ["motion", "calibration", "scores", "clone", "correct"],
            ["boundaries", "complete"],
            ["boundaries", "trials", 0, "original"],
            ["incremental", "bank17", "lost"],
            ["language", "child_reading", "lost"],
        ]:
            with self.subTest(fields=keys):
                obj = m.read(DATA)
                d = obj
                for key in keys[:-1]:
                    d = d[key]
                d[keys[-1]] += 1
                with self.assertRaises(ValueError):
                    m.verify(obj)
