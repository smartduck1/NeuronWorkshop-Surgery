"""Layer comparisons across siblings, quantized storage and incremental reads."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from workshop_core import LayerAtlas, Project
from workshop_core.density import scan
from workshop_core.studio import Studio
from wsp_tools.wsp_live_surgery import LiveChain


def edit(name):
    return dict(
        edits=[
            dict(
                op="scatter",
                target=name,
                indices=[[0, 1], [1, 2], [2, 0], [3, 3]],
                mode="set",
                value=[-3, 0, 1, 2],
            )
        ]
    )


class Maps(TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.d = Path(td.name)
        self.base = self.d / "net.npz"
        self.key = "front::net.layers.4.weights"
        self.bias = "front::net.layers.4.bias"
        self.second = "decoder[18].up"
        self.x = np.array(
            [[2, 3, 0, 0], [0, 0, 4, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype="f"
        )
        self.y = np.arange(33, dtype="f2").reshape(3, 11)
        np.savez(
            self.base,
            **{
                self.key: self.x,
                self.bias: np.zeros(4, dtype="f"),
                self.second: self.y,
                "count": np.array(2, dtype="i8"),
            },
        )
        self.j = Project(self.base, self.d / "h")

    def test_membership_and_energy(self):
        r = self.j.stage(edit(self.key))
        result = LiveChain.layer_map(self.j, r)
        self.assertEqual(result["skipped"][0]["name"], "count")
        self.assertEqual(result["invalid"], [])
        rows = {w["name"]: w for w in result["weights"]}
        t = rows[self.key]
        self.assertEqual(t["group"], "front::net.layers.4")
        self.assertEqual(rows[self.second]["group"], "decoder[18]")
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(t["before"]["nonzero"], 3)
        self.assertEqual(t["after"]["nonzero"], 4)
        self.assertAlmostEqual(
            t["before"]["energy_support"], 29**2 / (16 * (2**4 + 3**4 + 4**4))
        )
        self.assertEqual(t["changed"], 4)
        self.assertEqual(t["reversed_sign"], 1)
        self.assertEqual(t["lost_rows"], 1)
        self.assertEqual(t["gained_rows"], 2)
        self.assertEqual(t["first_changed"], [0, 1, 2, 3])
        self.assertEqual(t["first_lost"], [1])
        self.assertEqual(t["first_gained"], [2, 3])
        self.assertEqual(result["totals"]["after"]["density"], 36 / (16 + 4 + 33))
        self.assertEqual(rows[self.bias]["before"]["energy_support"], 0)
        a = scan(self.j, r, match="front", groups={self.key: "A", self.bias: "A"})
        self.assertEqual([g["group"] for g in a["groups"]], ["A"])
        self.assertEqual(a["totals"]["elements"], 20)
        locked = scan(self.j, r, match="count")
        self.assertIsNone(locked["totals"]["before"]["density"])
        self.assertEqual(locked["totals"]["tensors"], 0)

    def test_series_and_siblings(self):
        r = self.j.stage(edit(self.key))
        s = self.j.stage(dict(edits=[dict(op="scale", target=self.second, scale=-1.0)]))
        atlas = LayerAtlas()
        a, b, c = atlas.series(self.j, ["base", r, s])
        self.assertEqual(a["reused_bytes"], 0)
        self.assertEqual(b["measured_bytes"], self.x.nbytes)
        self.assertEqual(c["measured_bytes"], self.y.nbytes)
        x = atlas.scan(self.j, s, against=r)
        self.assertEqual(x["totals"]["changed"], 4 + 32)
        self.assertEqual(x["totals"]["lost_rows"], 2)
        self.assertEqual(x["totals"]["gained_rows"], 1)
        self.assertEqual(x["measured_bytes"], self.x.nbytes)
        x["weights"][0]["before"]["nonzero"] = -100
        with patch.object(
            self.j.model, "blocks", side_effect=AssertionError("unexpected decode")
        ):
            repeat = atlas.scan(self.j, s, against=r)
        self.assertEqual(repeat["measured_bytes"], 0)
        self.assertGreaterEqual(repeat["weights"][0]["before"]["nonzero"], 0)
        atlas.clear()
        again = atlas.scan(self.j, s, against=r)
        self.assertEqual(again["reused_bytes"], 0)
        self.assertEqual(again["weights"], repeat["weights"])

    def test_cache_rechecks_integrity(self):
        r = self.j.stage(edit(self.key))
        atlas = LayerAtlas()
        atlas.scan(self.j, r)
        location = self.j.ledger.payload(r, 0)
        original = location.read_bytes()
        location.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaisesRegex(ValueError, "changed"):
            atlas.scan(self.j, r)
        location.write_bytes(original)
        with self.base.open("ab") as f:
            f.write(b"_")
        with self.assertRaises(ValueError):
            atlas.scan(self.j, r)

    def test_extreme_range_and_invalid(self):
        model = self.d / "extreme.npz"
        np.savez(
            model,
            vector=np.array([1e307, 1e307, -1e307]),
            tiny=np.full(4096, 1e-301),
            invalid=np.array([1.2, np.inf]),
            scalar=np.array(2.0),
        )
        out = scan(Project(model, self.d / "more"))
        self.assertEqual(len(out["invalid"]), 1)
        self.assertEqual(out["invalid"][0]["name"], "invalid")
        self.assertEqual(out["totals"]["elements"], 4100)
        for row in out["weights"]:
            self.assertEqual(row["before"]["energy_support"], 1)
            self.assertTrue(math.isfinite(row["before"]["rms"]))
            self.assertGreater(row["before"]["rms"], 0)
            self.assertEqual(row["rows"], 1)

    def test_arbitrary_row_boundaries(self):
        rng = np.random.default_rng(3209)
        for i, shape in enumerate([(3, 17, 41), (26, 4, 2), (19, 22, 1, 2)]):
            x = rng.integers(-1, 2, shape).astype("f")
            x[1::3] = 0
            name = self.d / f"source{i}.npy"
            np.save(name, x)
            p = Project(name, self.d / f"layers{i}")
            target = x.copy()
            target[::3] = 0
            target[1::4] = 1
            r = p.stage(
                dict(
                    edits=[
                        dict(
                            op="scatter",
                            target="array",
                            mode="set",
                            indices=np.argwhere(x != target).tolist(),
                            value=target[x != target].tolist(),
                        )
                    ]
                )
            )
            for limit in (7, 73, 127):
                with patch("workshop_core.streaming.ELEMENTS", limit):
                    t = scan(p, r)["weights"][0]
                a = x.reshape(len(x), -1).any(1)
                b = target.reshape(len(x), -1).any(1)
                self.assertEqual(t["first_lost"], np.flatnonzero(a & ~b)[:8].tolist())
                self.assertEqual(t["first_gained"], np.flatnonzero(~a & b)[:8].tolist())
                self.assertEqual(
                    t["changed_rows"],
                    int((x != target).reshape(len(x), -1).any(1).sum()),
                )
                self.assertEqual(t["changed"], int((x != target).sum()))
                self.assertAlmostEqual(
                    t["before"]["rms"], float(np.sqrt(np.mean(x.astype(float) ** 2)))
                )

    def test_studio_and_errors(self):
        ui = Studio(self.d / "app")
        path = ui.inputs / "matrix.npy"
        np.save(path, self.x)

        def run(action, **kwargs):
            return ui.run(dict(project="Layer scan", action=action, **kwargs))

        run("create", kind="tensor", model=path.name)
        r = run("stage", plan=edit("array"))["revision"]
        first = run("density", revision=r)
        self.assertEqual(first["totals"]["changed"], 4)
        second = run("density", revision=r)
        self.assertEqual(second["reused_bytes"], self.x.nbytes)
        with self.assertRaises(ValueError):
            run("density", revision=r, match="not-present")
        with self.assertRaises(ValueError):
            run("density", revision=r, groups={"missing": "head"})
