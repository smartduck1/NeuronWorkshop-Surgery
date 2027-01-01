"""Synthetic fault tests for the offline Change Atlas."""
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import wsp_changeatlas as atlas
from wsp_margintrail import audit


class AtlasTest(unittest.TestCase):
    def test_crossing_inside_the_tolerance_counts(self):
        score = atlas.measurements([[3, 10, 10.1, 4], [3.1, 10.01, 10, 2]], 10, 0.25)[1]
        self.assertEqual((score["regressed"], score["repaired"]), (1, 1))
        self.assertEqual((score["helped"], score["harmed"]), (2, 1))

    def test_no_infinite_or_missing_losses(self):
        for bad in (-1, float("nan"), float("inf"), None):
            with self.assertRaises(ValueError):
                atlas.measurements([[1, 2], [bad, 3]], 0, 0)

    def test_keep_tradeoffs_and_exclude_dominated_masks(self):
        table = atlas.measurements([[2, 0, 0], [1, 1, 1], [0, 0, 1], [2, 0, 2]], 0, 0)
        self.assertEqual(atlas.nondominated(table), [0, 2])

    def test_labels_are_not_html(self):
        label = "</script><script>alert(1)</script>"
        text = atlas.pack_json([label])
        self.assertNotIn("<", text)
        self.assertEqual(json.loads(text), [label])

    def test_recovery_followed_by_a_different_regression(self):
        series = [(str(i), {"weight": str(i)}, [{"key": "c", "group": "g", "loss": x}])
                  for i,x in enumerate((0., 3., 0., 1.))]
        timeline = audit(series, 0., 0.)
        payload = dict(all_epochs=timeline, summary={"root":timeline["root"]},
                       selected=audit(series[:3], 0., 0.), epoch=2, kind="gap")
        with TemporaryDirectory() as d:
            p=Path(d)/"x.json"
            p.write_text(atlas.pack_json(payload), encoding="utf8")
            result=atlas.history("x",p)
            self.assertEqual(result["cases"][0][2:4], [1,3])
            timeline["steps"][1]["parent"]="forged"
            p.write_text(atlas.pack_json(payload), encoding="utf8")
            with self.assertRaisesRegex(ValueError,"checkpoint chain"):
                atlas.history("x",p)

    def test_repeated_key_names_do_not_alias_across_experiments(self):
        self.assertNotEqual(atlas.pseudonym("study A","1"),atlas.pseudonym("study B","1"))


if __name__=="__main__": unittest.main()
