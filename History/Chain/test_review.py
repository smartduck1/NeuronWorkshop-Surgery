import unittest, tempfile, json
from pathlib import Path
from wsp_math_review import proof
from wsp_follow import lattice, minimal_sets
from wsp_q4_trace import bits
from wsp_view import build
from wsp_probe_case import parse_cases


class CaseTest(unittest.TestCase):
    @unittest.skipUnless((Path(__file__).parent / "questions.json").exists(), "Requires optional experiment input questions.json")
    def test_arithmetic(self):
        ex = json.loads(Path(__file__).with_name("questions.json").read_bytes())
        for item, good, bad in zip(
            ex,
            ["C(8,2) = 28", "**12,395 bytes**", "13 + (-3) + 10 = 20"],
            ["C(8,3) = 28", "12,395 KiB", "13 + 3 + 4 = 20"],
            strict=True,
        ):
            self.assertTrue(proof(item, good))
            self.assertFalse(proof(item, bad))
            self.assertFalse(proof(item, good + " or 999"))
            self.assertFalse(proof(item, good, "length"))

    @unittest.skipUnless((Path(__file__).parent / "questions.json").exists(), "Requires optional experiment input questions.json")
    def test_custom(self):
        p = Path(__file__).with_name("questions.json")
        good = parse_cases(p)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "cases.json"
            for items in (
                [good[0], good[0]],
                [dict(good[0], id="../escape")],
                [dict(good[0], prompt="<|im_start|>")],
                [dict(good[0], expected=True)],
            ):
                f.write_text(json.dumps(items))
                with self.assertRaises(ValueError):
                    parse_cases(f)

    def test_lattice(self):
        a = lattice(bits("m32_a34_m34_m37_m38"))
        self.assertEqual(len(set(a)), 32)
        self.assertEqual(minimal_sets([a[-1], a[1]]), [["m32"]])

    @unittest.skipUnless((Path(__file__).parent / "example.json").exists(), "Requires optional experiment input example.json")
    def test_custom_view(self):
        source = json.loads(Path(__file__).with_name("example.json").read_bytes())
        v = build(source)
        self.assertEqual(v["totals"][1]["counts"]["gain"], 2)
        self.assertEqual(len(v["events"][-1]["path"]), 3)


if __name__ == "__main__":
    unittest.main()
