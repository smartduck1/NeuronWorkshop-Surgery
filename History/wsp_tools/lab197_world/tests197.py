"""Offline, CPU-only instrument checks, including invalid input and agreement with independent puzzle mechanics."""

from base197 import *
from games197 import *
from report197 import unfold
import unittest


class InstrumentTests(unittest.TestCase):
    def test_moves(self):
        rng = np.random.default_rng(6072)
        for kind in ["cube", "slide", "lights"]:
            g = Game(kind)
            s = g.goal
            for i in range(100):
                next_states, legal = g.next(s[None])
                choices = np.flatnonzero(legal[0])
                for j in choices:
                    self.assertEqual(
                        next_states[0, j].tolist(),
                        step_independent(kind, s.tolist(), g.moves[j]),
                    )
                s = next_states[0, rng.choice(choices)]

    def test_goal(self):
        net = unfold(Game("cube").goal.tolist())
        self.assertEqual(net.count(-1), 24)
        for c in range(6):
            self.assertEqual(net.count(c), 4)
        with self.assertRaises(ValueError):
            Game("missing")
        with self.assertRaises(ValueError):
            step_independent("slide", Game("slide").goal.tolist(), "right")

    @unittest.skipUnless((WORLD / "drops/source.json").exists(), "Requires optional experiment input drops/source.json")
    def test_split(self):
        data = read(WORLD / "drops/source.json")
        held = read(WORLD / "anticipated/sealed.json")["ids"]
        self.assertEqual(len(held), 137)
        self.assertEqual(len(set(held)), 137)
        for k in data["keys"]:
            self.assertEqual(
                k in held,
                k.split("/")[3].rsplit("_", 1)[0] in ["m_coin", "p_ring", "p_doll"],
            )
        self.assertFalse(
            set(data["keys"]) & set(read(WORLD / "revised/short.json")["ids"])
        )
        for kind in ["cube", "slide", "lights"]:
            a = np.load(WORLD / "games" / f"{kind}.npz")
            self.assertFalse(set(map(bytes, a["x"])) & set(map(bytes, a["held"])))

    @unittest.skipUnless((WORLD / "forecast/protocol.json").exists(), "Requires optional experiment input forecast/protocol.json")
    def test_live(self):
        first = read(WORLD / "forecast/protocol.json")["training"]
        later = read(WORLD / "online/evaluation.json")
        self.assertEqual(len(later["rows"]), 388)
        self.assertFalse(set(first.values()) & set(later["files"].values()))

    @unittest.skipUnless((WORLD / "shield/metrics.json").exists(), "Requires optional experiment input shield/metrics.json")
    def test_edit(self):
        m = read(WORLD / "shield/metrics.json")["results"]
        self.assertEqual(m["new1"]["kept"], 251)
        self.assertEqual(sum(m["new" + str(j)]["recovered"] for j in [0, 2, 3]), 52)
        audit = read(WORLD / "shield/audit.json")
        self.assertFalse(audit["eligible"])
        for item in audit["rows"]:
            original = item["original"]
            edit = item["edited"]
            truth = item["truth"]
            self.assertEqual(len(original), len(truth))
            self.assertEqual(len(edit), len(truth))
            self.assertEqual(
                item["lost"],
                [i for i, y in enumerate(truth) if original[i] == y != edit[i]],
            )
            self.assertEqual(
                item["gained"],
                [i for i, y in enumerate(truth) if original[i] != y == edit[i]],
            )

    @unittest.skipUnless((WORLD / "corrected/summary.json").exists(), "Requires optional experiment input corrected/summary.json")
    def test_rgb(self):
        a = read(WORLD / "corrected/summary.json")
        self.assertEqual(
            sum(
                x < y for x, y in zip(a["each"]["full"], a["each"]["copy"], strict=True)
            ),
            114,
        )
        for k, row in a["metrics"].items():
            self.assertAlmostEqual(float(np.mean(a["each"][k])), row["mae"], places=4)
        self.assertEqual(a["source"], sha(WORLD / "corrected/predictions.safetensors"))


if __name__ == "__main__":
    unittest.main()
