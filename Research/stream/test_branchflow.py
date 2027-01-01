"""No network or trained model required. Run python -m unittest -v here."""

import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from branchflow import Links, Pack, Stream, inverse, order_for


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rng = np.random.default_rng(93)
        self.weights = self.rng.normal(size=(16, 7)).astype(np.float32)
        order = self.rng.permutation(16)
        self.pack = Pack.write(self.root / "weights", self.weights, order)
        self.x = np.zeros(16, np.float32)
        self.prior = np.linspace(0, 1, 8, dtype=np.float32)

    def test_randomized_read_paths(self):
        for prior in (None, self.prior):
            for keep, ahead in [(0, 0), (0, 2), (1, 1), (4, 3), (8, 0)]:
                with Stream(self.pack, keep, ahead, prior) as s:
                    for step in range(64):
                        if step % 9 == 0:
                            s.reset()
                        x = self.rng.normal(size=16).astype(np.float32)
                        x[self.rng.random(16) < (step % 5) / 4] = 0
                        s.prefetch(self.rng.integers(-4, 12, size=20))
                        ids, rows = s.gather(x)
                        np.testing.assert_array_equal(ids, np.flatnonzero(x))
                        np.testing.assert_array_equal(rows, self.weights[ids])
                        np.testing.assert_allclose(
                            x[ids] @ rows, x @ self.weights, atol=2e-6, rtol=2e-6
                        )
                        self.assertLessEqual(len(s.hot), keep)
                        self.assertLessEqual(s.peak_pages, keep + ahead)
                        self.assertFalse(s.early)
                    c = s.counters
                    self.assertEqual(c["needed"], c["hits"] + c["useful"] + c["late"])
                    self.assertEqual(c["early"], c["useful"] + c["unused"])

    def test_wrong_hints_do_not_poison_cache(self):
        x = self.x.copy()
        x[0] = 1
        page = int(self.pack.positions[0]) // 2
        wrong = (page + 1) % 8
        with Stream(self.pack, 1, 2) as s:
            s.prefetch([None, -1, 99, wrong, wrong])
            ids, rows = s.gather(x)
            self.assertEqual(ids.tolist(), [0])
            np.testing.assert_array_equal(rows, self.weights[:1])
            self.assertEqual(s.counters["unused"], 1)
            self.assertEqual(s.counters["late"], 1)
            self.assertEqual(list(s.hot), [page])
            s.prefetch([wrong])
            s.gather(x)
            self.assertEqual(s.counters["hits"], 1)
            self.assertEqual(list(s.hot), [page])
            s.reset()
            s.prefetch([page])
            s.gather(x)
            self.assertEqual(s.counters["useful"], 1)
            self.assertEqual(s.counters["late"], 1)

    def test_zero_and_tiny_are_distinct(self):
        with Stream(self.pack, 2) as s:
            self.x[0] = -0.0
            self.assertEqual(s.gather(self.x)[1].shape, (0, 7))
            self.assertEqual(s.counters["late"], 0)
            self.x[2] = np.nextafter(np.float32(0), np.float32(1))
            self.assertEqual(s.gather(self.x)[0].tolist(), [2])
            self.assertEqual(s.counters["late"], 1)

    def test_invalid_inputs(self):
        for order in ([2, 0, 2], [-1, 0], [1.0, 0.0], []):
            with self.assertRaises(ValueError):
                inverse(order)
        with self.assertRaises(FileExistsError):
            Pack.write(self.pack.path, self.weights, np.arange(16))
        with self.assertRaises(ValueError):
            Stream(self.pack, -1)
        with self.assertRaises(ValueError):
            Stream(self.pack, 1, prior=self.prior + 1)
        with Stream(self.pack, 2) as s:
            for bad in (
                self.x[1:],
                self.x.reshape(2, 8),
                self.x.astype(float),
                self.x + np.nan,
            ):
                with self.assertRaises(ValueError):
                    s.gather(bad)

    def test_corruption(self):
        different = replace(self.pack, positions=self.pack.positions[::-1])
        with self.assertRaisesRegex(ValueError, "verification"):
            Stream(different, 1)
        path = self.pack.path
        orig = path.read_bytes()
        n = self.pack.page_bytes
        header = b"".join(
            sha256(orig[i : i + n]).digest() for i in range(0, len(orig), n)
        )
        path.write_bytes(bytes([orig[0] ^ 1]) + orig[1:])
        with self.assertRaisesRegex(ValueError, "verification"):
            Stream(self.pack, 0)
        with Stream(self.pack, 0, page_hashes=header) as s:
            self.assertEqual(s.file.tell(), 0)
            with self.assertRaisesRegex(ValueError, "digest"):
                s.gather(self.x + 1)
        path.write_bytes(orig[:-1])
        with self.assertRaises(ValueError):
            Stream(self.pack, 0, page_hashes=header)

    def test_real_coactivation_and_prediction(self):
        a = np.eye(2, dtype=np.float32)[[0, 1] * 8]
        b = np.stack([a[:, 0], a[:, 1], a[:, 0], a[:, 1]], axis=1)
        order = order_for(b, 2)
        self.assertEqual(order.tolist(), [0, 2, 1, 3])
        m = Links.fit(a, b, order)
        self.assertEqual(m.propose(a[0], "map", {}, 1), [0])
        self.assertEqual(m.propose(a[1], "map", {}, 1), [1])
        self.assertEqual(m.propose(a[1], "map", {1: True}, 1), [0])
        self.assertEqual(m.propose(a[0], "map", {0: True, 1: True}, 2), [])


if __name__ == "__main__":
    unittest.main()
