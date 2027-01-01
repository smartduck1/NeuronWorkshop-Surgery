"""Fast offline safety and routing tests. No audio devices are opened."""

from base198 import *
from numbers198 import Numeracy, parse, render_digits, torch
from voicegate198 import Segmenter
from types import SimpleNamespace
from guard198 import metrics
from judge198 import fit
from safetensors.torch import load_file
import numpy as np
import unittest


class Tests(unittest.TestCase):
    @unittest.skipUnless((FLOW / "numbers/weights.safetensors").exists(), "Requires optional experiment input numbers/weights.safetensors")
    def test_math(self):
        net = Numeracy().eval()
        net.load_state_dict(load_file(FLOW / "numbers/weights.safetensors"))
        for text, expected in [
            ("Calculate 999,999 * 999,999", "999998000001"),
            ("what is twenty-three plus nineteen?", "42"),
            ("0 - 5", "-5"),
            ("19 divided by 7", "2 remainder 5"),
            ("31 % 9", "4"),
            ("9 x 3", "27"),
            ("0 times 0", "0"),
        ]:
            self.assertEqual(render_digits(net, parse(text)), expected)

    def test_abstention(self):
        for text in [
            "1,5 + 4",
            "1000000/3",
            "19/0",
            "why does 1+2 help?",
            "1.3-7",
            "I have two plus three eggs",
            "3+4-6",
            "-5+3",
        ]:
            self.assertIsNone(parse(text))

    def test_answer_identity(self):
        pair = dict(truth="abcd", original="abqq", edited="axcd", current="abqd")
        result = metrics([pair])
        self.assertEqual(
            [result[k] for k in ("kept", "protected", "gained", "repaired", "lost")],
            [1, 2, 1, 1, 0],
        )
        with self.assertRaises(ValueError):
            metrics([dict(pair, current="abc")])

    def test_timing(self):
        def signal(w, state):
            return w[:, :1], state

        s = Segmenter(
            SimpleNamespace(
                model=SimpleNamespace(layers={19: SimpleNamespace(detector=signal)})
            )
        )
        events = []
        for value in [0] * 5 + [1] * 4 + [0] * 15:
            e, x = s.push(np.full(512, value, dtype="float32"))
            if e:
                events.append(e)
        self.assertEqual(events, ["start", "end"])
        self.assertEqual(len(x), 512 * 24)
        s.reset()
        self.assertIsNone(s.state)
        self.assertEqual(len(s.parts), 0)

    @unittest.skipUnless((FLOW / "calibration.json").exists(), "Requires optional experiment input calibration.json")
    def test_calibration(self):
        model = read(FLOW / "calibration.json")
        fresh = fit(read(FLOW / "comparison.json"))
        np.testing.assert_allclose(
            fresh["coefficients"], model["coefficients"], atol=0.001
        )
        self.assertEqual(model["losses"], 2)

    @unittest.skipUnless((FLOW / "resolved/lock.json").exists(), "Requires optional experiment input resolved/lock.json")
    def test_archive(self):
        from guard198 import guard

        result = guard()
        self.assertTrue(result["targets_ok"])
        self.assertTrue(result["passed"], result["metrics"])


if __name__ == "__main__":
    unittest.main()
