"""Focused checks for the registration, causal pathways, guards and non-destructive edits."""

from base196 import *
from surface196 import *
from intervene196 import protected_edit, temporary
from fit_turn196 import teacher, angles
from fit_exchange196 import leading
from ears196 import window
import unittest


class Tests(unittest.TestCase):
    def test_orthogonal(self):
        x = frame(torch.randn(20, 6))
        torch.testing.assert_close(
            x @ x.transpose(1, 2), torch.eye(3).expand_as(x), atol=2e-6, rtol=2e-6
        )
        self.assertGreater(float(torch.linalg.det(x).min()), 0.99998)

    def test_exact_landmarks(self):
        a = torch.tensor([[0.0, 0.5, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 0.0]])
        x = teacher(a)
        self.assertEqual(leading(x).tolist(), [1, 0, 4])
        self.assertLess(float(angles(x[:1] @ x[1:2], x[2:]).max()), 0.001)

    def test_edit(self):
        torch.manual_seed(415)
        w = torch.randn(7, 50)
        old = torch.randn(4, 50)
        new = torch.randn(9, 50)
        wanted = torch.randn(9, 7)
        change, p = protected_edit(w, new, wanted, old, ridge=1.0, limit=0.6)
        self.assertLess(p["max_anchor_drift"], 1.0e-5)
        self.assertLess(p["fit_after"], p["fit_before"])
        self.assertLessEqual(p["relative_norm"], 0.60001)
        with self.assertRaises(ValueError):
            protected_edit(w, new * float("nan"), wanted, old)

    def test_rollback_even_on_exception(self):
        layer = nn.Linear(5, 3).requires_grad_(False)
        x = layer.weight.clone()
        with self.assertRaises(RuntimeError):
            with temporary(layer, "weight", torch.ones_like(x)):
                self.assertFalse(torch.equal(x, layer.weight))
                raise RuntimeError("controlled cancellation")
        self.assertTrue(torch.equal(x, layer.weight))

    @unittest.skipUnless((SITE / "recordings/speech.json").exists(), "Requires optional experiment input recordings/speech.json")
    def test_speaker_partition(self):
        speakers = {}
        for r in read(SITE / "recordings/speech.json")["records"]:
            name = Path(r["key"]).name.split("_nohash_")[0]
            self.assertEqual(speakers.setdefault(name, r["split"]), r["split"])
        self.assertGreater(len(speakers), 200)

    @unittest.skipUnless((SITE / "recordings/speech.json").exists(), "Requires optional experiment input recordings/speech.json")
    def test_deduplication(self):
        seen = set()
        remaining = []
        for tag in ["speech", "sounds", "songs"]:
            for r in read(SITE / "recordings" / (tag + ".json"))["records"]:
                if r["digest"] in seen:
                    continue
                seen.add(r["digest"])
                if r["split"] == 2:
                    remaining.append(r["key"])
        self.assertEqual(remaining, read(SITE / "checks/audio.json")["keys"])

    @unittest.skipUnless((SITE / "DorySense/experiment.json").exists(), "Requires optional experiment input DorySense/experiment.json")
    def test_same_checkpoint(self):
        d = read(SENSE / "experiment.json")
        self.assertEqual(d["mind"], read(MIND / "experiment.json")["model"])
        self.assertEqual(d["model"], read(SITE / "checks/protocol.json")["model"])
        for k, h in d["branches"].items():
            self.assertEqual(h, sha(SITE / k / "weights.safetensors"))
        with (
            safe_open(SENSE / "model.safetensors", framework="pt") as f,
            safe_open(MIND / "model.safetensors", framework="pt") as b,
        ):
            self.assertEqual(len(f.keys()), d["tensors"])
            self.assertEqual(
                set(b.keys()), {k for k in f.keys() if not k.startswith("sense.")}
            )
            self.assertTrue(
                torch.equal(f.get_tensor("route.h55.A"), b.get_tensor("route.h55.A"))
            )

    @unittest.skipUnless((SITE / "checks/paired.json").exists(), "Requires optional experiment input checks/paired.json")
    def test_signal_is_used(self):
        r = read(SITE / "checks/paired.json")
        for k in ["changed_voice", "changed_image", "no_sound", "unchanged"]:
            self.assertGreater(r["future"]["correct"], r[k]["correct"])

    @unittest.skipUnless((SITE / "checks/media.json").exists(), "Requires optional experiment input checks/media.json")
    def test_media(self):
        r = read(SITE / "checks/media.json")
        self.assertEqual(r["frames"], 240)
        self.assertEqual(r["soundtrack"]["clipped"], 0)
        self.assertEqual(r["size"], [1080, 1080])

    def test_audio_lengths(self):
        for n in [3200, 16000, 18880]:
            out = window(np.ones(n))
            self.assertEqual((len(out), int(out.sum())), (20480, n))

    @unittest.skipUnless((SITE / "branch/live/prior.json").exists(), "Requires optional experiment input branch/live/prior.json")
    def test_old_path(self):
        self.assertTrue(all(read(SITE / "branch/live/prior.json")["matches"]))

    @unittest.skipUnless((SITE / "guarded/effects.json").exists(), "Requires optional experiment input guarded/effects.json")
    def test_approval(self):
        b = read(SITE / "guarded/effects.json")
        self.assertEqual(
            b["eligible"],
            all(not r["losses"] for r in b["rows"])
            and any(r["wins"] for r in b["rows"]),
        )
        self.assertTrue(
            all(not r["losses"] for r in b["rows"] if r["group"] == "anchor")
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
