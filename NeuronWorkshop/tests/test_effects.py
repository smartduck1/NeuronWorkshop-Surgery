import unittest
from itertools import product
import numpy as np
from neuronkit.effects import paired, paired_labels, repeated, _lattice, _exact_small


class TestEffect(unittest.TestCase):
    def test_exact_small(self):
        for z in [[1, -1, 1, 0], [2, 2, -1], [-22, -1, -7, 8, 3], [1, -1, -1, 0, 0, 1]]:
            n = len(z)
            scores = sorted(map(sum, product(z, repeat=n)))
            for p, q in [(0.025, 0.975), (0.125, 0.875), (0.2, 0.8)]:
                res, d = _lattice(np.array(z), (p, q), 1024**2)
                correct = [scores[int(np.ceil(len(scores) * s)) - 1] for s in (p, q)]
                self.assertEqual(res, correct)

    def test_portable_scores(self):
        import json

        g = np.arange(1600) // 8
        r = np.random.default_rng(41739)
        b = r.random(len(g)) < 0.85
        a = r.random(len(g)) < 0.91
        for record in [paired(b, a, g), paired(b, a, g, method="sample", draws=1200)]:
            result = json.loads(json.dumps(record, allow_nan=False))
            self.assertEqual(result["after"], int(a.sum()))
            if record["method"] == "lattice FFT":
                self.assertIs(type(result["near_boundary"]), bool)

    def test_fft(self):
        gen = np.random.default_rng(17491)
        for n in (25, 27, 50, 83):
            d = gen.integers(-3, 3, n) * 4
            p = [0.025, 0.975]
            z, s = _lattice(d, p, 1024**2)
            self.assertEqual(s["method"], "lattice FFT")
            self.assertEqual(z, _exact_small(d, p))
            self.assertLess(s["mass_error"], 1.0e-10)
            with self.assertRaises(ValueError):
                _lattice(d, p, 1024)

    def test_variable(self):
        a = np.array([True, True, False, False, False])
        b = ~a
        g = np.array([2, 2, 8, 8, 8])
        r = paired(a, b, g)
        self.assertEqual(r["method"], "multinomial")
        self.assertEqual(r["interval"], [-100.0, 100.0])
        self.assertEqual(r["points"], 20.0)
        self.assertEqual(r, paired(a, b, g, seed=207))
        with self.assertRaises(ValueError):
            paired(a, b, g, method="lattice")
        self.assertEqual(paired_labels(a, b, np.ones(5, bool), g)["changed"], 5)
        self.assertEqual(paired_labels(a, b, np.ones(5, bool), g)["gained"], [2, 3, 4])

    def test_parallel(self):
        x = np.array([[True, False, False], [False, True, False]])
        r = repeated(x, x, [0, 1, 2], ids=["x", "y", "z"])
        self.assertFalse(r["passes"])
        self.assertEqual(r["freshly_lost"], [])
        self.assertEqual(r["lost_ever"], ["x", "y"])
        r = repeated(x, x | True, [0, 1, 2], ids=["x", "y", "z"])
        self.assertTrue(r["passes"])
        self.assertEqual(r["reliable_new"], ["z"])

    def test_const_and_bad(self):
        z = paired([True, False], [True, False], ["a", "b"])
        self.assertEqual(z["method"], "constant")
        self.assertEqual(z["interval"], [0.0, 0.0])
        for a, b, g in [
            ([True], [True], [23]),
            ([1, 0], [True, True], [0, 1]),
            ([True, True], [False, False], [1, 1]),
            ([True], [False], []),
        ]:
            with self.assertRaises(ValueError):
                paired(a, b, g)

    def test_short_grid(self):
        rng = np.random.default_rng(1017)
        for n in (51, 200, 375, 512, 1001, 2140, 18610):
            for typ in range(4):
                d = (
                    rng.integers(0, 8, n)
                    if typ == 0
                    else (rng.random(n) < [0.03, 0.92, 0.001, 0.5][typ]).astype(np.int64)
                )
                if typ == 2:
                    d[:2] = [0, 1]
                for p in ([0.025, 0.975], [0.05, 0.95]):
                    fast, info = _lattice(d, p, 16 * 1024**2, True)
                    full, _ = _lattice(d, p, 16 * 1024**2, False)
                    self.assertEqual(fast, full)
                    if n > 1000:
                        self.assertLess(info["grid"], info["support"])
                        self.assertLess(info["tail_bound"], 1.0e-16)

    def test_shared(self):
        from neuronkit.effects import Cohort

        rng = np.random.default_rng(204)
        a, b, y = [rng.integers(0, 4, 340) for k in range(3)]
        g = rng.integers(0, 17, len(y))
        r = paired_labels(a, b, y, g)
        study = Cohort(a, y, g)
        a[:] = 0
        y[:] = 1
        g[:] = 0
        self.assertEqual(study.score(b), r)
        with self.assertRaises(ValueError):
            study.score(b[:-1])
        with self.assertRaises(ValueError):
            Cohort(a, y, g)
