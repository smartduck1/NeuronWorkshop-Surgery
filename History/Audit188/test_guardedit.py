"""Negative controls, numeric invariants and full replay tests for direct edits."""

import tempfile
from pathlib import Path
import unittest
import numpy as np
from onnx import helper as oh
import onnx
import wsp_guardedit as g
from handwriting_example import classifier
from vision_inputs import digest, read


def fixture(root, perfect=False):
    root = Path(root)
    w = np.array([[1.0, -0.14], [-1.0, 0.14]], "f")
    model = root / "before.onnx"
    model.write_bytes(classifier(w, np.zeros(2, "f")))
    rng = np.random.default_rng(90371)
    files = []
    for part, n in (("a", 210), ("b", 260), ("c", 330)):
        x = rng.normal(size=(n, 2)).astype("f")
        y = (x @ w.T).argmax(1) if perfect else (x[:, 0] < 0).astype("i8")
        file = root / (part + ".npz")
        np.savez(
            file,
            x=x,
            y=y,
            id=[f"{part}-{i}" for i in range(n)],
            group=[f"g{part}-{i}" for i in range(n)],
            slice=["odd" if i % 2 else "even" for i in range(n)],
        )
        files.append(file)
    return model, *files


def changed(src, dest, **edits):
    with np.load(src, allow_pickle=False) as data:
        copy = {k: data[k] for k in data.files}
    copy.update(edits)
    np.savez(dest, **copy)
    return dest


class Geometry(unittest.TestCase):
    def test_sweep_matches_brute_force(self):
        rng = np.random.default_rng(740)
        for _ in range(80):
            z = rng.normal(size=(25, 5))
            d = rng.normal(size=z.shape) * 3
            y = rng.integers(5, size=len(z))
            cap = float(rng.uniform(0.1, 3))
            budget = int(rng.integers(0, 6))
            i = np.arange(len(y))
            numer = z - z[i, y, None]
            denom = d[i, y, None] - d
            cross = numer[denom != 0] / denom[denom != 0]
            points = np.unique(np.r_[0.0, cap, cross[(cross > 0) & (cross < cap)]])
            keys = []
            for v in (points[:-1] + points[1:]) / 2:
                r = g.transitions(z, z + d * v, y)
                if r["lost"] <= budget and r["fixed"] > r["lost"]:
                    keys.append((r["lost"] - r["fixed"], r["lost"]))
            pick = g.sweep(z, d, y, cap, budget)
            if not keys:
                self.assertIsNone(pick)
            else:
                self.assertEqual(
                    (pick["lost"] - pick["fixed"], pick["lost"]), min(keys)
                )
                r = g.transitions(z, z + d * pick["scale"], y)
                self.assertEqual((pick["fixed"], pick["lost"]), (r["fixed"], r["lost"]))

    def test_parallel_ties_and_zero_slope(self):
        z = np.array([[3.0, 3.0, 1.0], [3.0, 3.0, 1.0], [2.0, 1.0, 0.0]])
        y = np.array([0, 1, 2])
        lo, hi = g.intervals(z, np.zeros_like(z), y)
        self.assertEqual((lo < hi).tolist(), [True, False, False])
        self.assertIsNone(g.sweep(z, np.zeros_like(z), y))

    def test_projection_avoids_a_collateral_loss(self):
        z = np.array([[0.03, 0.0], [0.0, 1.0]])
        f = np.eye(2)
        y = np.array([0, 0])
        d = np.array([[-1.0, 1.0], [1.0, -1.0]])
        self.assertEqual(g.transitions(z, z + f @ d.T, y)["lost"], 1)
        p, m = g.project(d, f, z, y, np.eye(2), 4.0)
        self.assertGreater(m, 0)
        result = g.transitions(z, z + f @ p.T, y)
        self.assertEqual((result["fixed"], result["lost"]), (1, 0))

    def test_other_wrong_changes_do_not_count(self):
        a = np.eye(3)[[0, 1, 0, 2]]
        b = np.eye(3)[[2, 2, 1, 1]]
        y = np.array([1, 2, 0, 2])
        self.assertEqual(
            g.transitions(a, b, y),
            dict(n=4, before=2, after=1, fixed=1, lost=2, wrong_to_other=1),
        )

    def test_group_evidence_prevents_pseudoreplication(self):
        bank = g.Bank(
            None,
            np.zeros(30, dtype=int),
            list(map(str, range(30))),
            ["same"] * 30,
            ["single"] * 30,
            [],
            "",
        )
        z = np.tile([0.1, 0.5], (30, 1))
        r = g.assess(bank, z, z[:, ::-1])
        self.assertLess(r["paired_p"], 1e-8)
        self.assertEqual(r["groups"]["paired_p"], 0.5)
        self.assertEqual(r["groups"]["positive"], 1)

    def test_bad_numbers_and_budget(self):
        z = np.eye(2)
        for bad in [np.nan, np.inf]:
            d = z.copy()
            d[0, 0] = bad
            with self.assertRaises(ValueError):
                g.sweep(z, d, np.arange(2))
        with self.assertRaises(ValueError):
            g.sweep(z, z, np.arange(2), max_loss=-1)


class FileAndHistory(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.parent, self.a, self.b, self.c = fixture(self.d)
        self.sha = digest(self.parent)
        self.run = self.d / "run"

    def train(self, **options):
        result = g.fit(
            self.parent, self.a, self.b, [self.c], self.run, budget=0.25, **options
        )
        self.assertEqual(result["status"], "frozen")
        self.assertEqual(digest(self.parent), self.sha)
        return result

    def test_full_edit_replay_and_history(self):
        f = self.train()
        meta, raw, edit, r = g.replay(self.run, self.parent, f["lock"])
        self.assertLessEqual(r, 0.25)
        m, w, b = g.validated(raw)
        n, k, c = g.validated(edit)
        self.assertNotEqual(meta["parent"], meta["model"])
        self.assertNotEqual(w.tobytes(), k.tobytes())
        self.assertEqual(b.tobytes(), c.tobytes())
        self.assertEqual(g.put_weights(edit, w), raw)
        self.assertEqual(f["guard"]["lost"], 0)
        out = self.d / "audit"
        proof = g.audit(self.run, self.parent, [self.c], out, expected=f["lock"])
        self.assertEqual(proof["lock"], f["lock"])
        self.assertEqual(digest(self.parent), self.sha)
        self.assertTrue((out / "report.json").is_file())
        h = g.History(out / "vault")
        self.assertEqual(h.model("parent"), raw)
        self.assertEqual(h.model("edited"), edit)
        rows = read(out / "report.json")["holdouts"][0]
        self.assertEqual(
            len(h.compare("blind0", "parent", "edited")["fixed"]), rows["fixed"]
        )
        with self.assertRaises(ValueError):
            g.audit(self.run, self.parent, [self.c], out)
        with self.assertRaises(ValueError):
            self.train()

    def test_algebra_only_skips_optimizer(self):
        from unittest.mock import patch

        with patch.object(g, "minimize", side_effect=AssertionError("optimizer used")):
            self.train(algebra_only=True)
        self.assertTrue(read(self.run / "lock.json")["algebra_only"])

    def test_buffer_requires_extra_replay(self):
        f = self.train(buffer=1.5)
        row = read(self.run / "search.json")[f["trial"]]
        self.assertGreater(row["reserve"]["fixed"], 0)
        self.assertEqual(row["stress_replay"]["lost"], 0)

    def test_no_improvement_produces_no_model(self):
        path = self.d / "clean"
        path.mkdir()
        model, a, b, c = fixture(path, True)
        res = g.fit(model, a, b, [c], self.run)
        self.assertEqual(res["status"], "no qualifying edit")
        self.assertFalse((self.run / "candidate.onnx").exists())
        with self.assertRaises(ValueError):
            g.replay(self.run, model)

    def test_mismatched_holdout(self):
        f = self.train()
        with self.assertRaisesRegex(ValueError, "holdout set"):
            g.audit(self.run, self.parent, [self.a], self.d / "new")
        with self.assertRaisesRegex(ValueError, "lock digest"):
            g.replay(self.run, self.parent, "0" * 64)
        self.assertEqual(digest(self.run / "lock.json"), f["lock"])

    def test_tampering(self):
        self.train()
        file = self.run / "patch.npz"
        untouched = file.read_bytes()
        file.write_bytes(untouched + b"-")
        with self.assertRaisesRegex(ValueError, "changed"):
            g.replay(self.run, self.parent)
        file.write_bytes(untouched)
        self.parent.write_bytes(self.parent.read_bytes() + b"-")
        with self.assertRaisesRegex(ValueError, "original model"):
            g.replay(self.run, self.parent)

    def test_no_held_labels_read_in_fit(self):
        # A reserved file can be hashed even when no Python NPZ reader could open it.
        self.c.write_bytes(b"intentionally sealed")
        self.train()
        with self.assertRaises(ValueError):
            g.audit(self.run, self.parent, [self.c], self.d / "audit")
        self.assertFalse((self.d / "audit").exists())

    def test_unseen_leakage_under_new_ids(self):
        with np.load(self.a) as f:
            n = len(f["x"])
            changed(
                self.a,
                self.c,
                id=[f"other-{i}" for i in range(n)],
                group=[f"c-{i}" for i in range(n)],
            )
        self.train()
        with self.assertRaisesRegex(ValueError, "pixels"):
            g.audit(self.run, self.parent, [self.c], self.d / "audit")

    def test_disjoint_source_groups(self):
        with np.load(self.b) as f:
            key = f["group"]
            key[0] = "ga-0"
            duplicate = changed(self.b, self.d / "repeat.npz", group=key)
        with self.assertRaisesRegex(ValueError, "group"):
            g.fit(self.parent, self.a, duplicate, [self.c], self.run)

    def test_nonfinite_and_invalid_labels(self):
        with np.load(self.a) as f:
            x, y = f["x"], f["y"]
        x[0, 0] = np.inf
        y[0] = 3
        for field, data in (
            ("x", x),
            ("y", y),
            ("id", ["x"] * len(y)),
            ("group", np.zeros(len(y))),
        ):
            target = changed(self.a, self.d / "bad.npz", **{field: data})
            with self.assertRaises(ValueError):
                g.load_bank(target, 2)

    def test_shared_head_and_external_weights_rejected(self):
        raw = self.parent.read_bytes()
        m = onnx.load_model_from_string(raw)
        m.graph.node.insert(0, oh.make_node("Identity", ["readout"], ["extra"]))
        with self.assertRaisesRegex(ValueError, "shared"):
            g.validated(m.SerializeToString())
        m = onnx.load_model_from_string(raw)
        m.graph.initializer[0].data_location = onnx.TensorProto.EXTERNAL
        with self.assertRaisesRegex(ValueError, "self-contained"):
            g.validated(m.SerializeToString())

    def test_repeated_float_encoding(self):
        m, w, b = g.validated(self.parent.read_bytes())
        t = m.graph.initializer[0]
        t.ClearField("raw_data")
        t.float_data.extend(w.ravel().tolist())
        raw = m.SerializeToString()
        rep = g.put_weights(raw, w * 0.5)
        np.testing.assert_array_equal(g.validated(rep)[1], w * 0.5)


if __name__ == "__main__":
    unittest.main()
