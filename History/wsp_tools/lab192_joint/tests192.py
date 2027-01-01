"""CPU regressions for plan execution, cross-layer compensation, grading and safety."""

from common192 import *
from machine192 import op, execute, release
from repair192 import compensate, orient
from compare192 import normalize, score
from safetensors.torch import save_file, load_file
import unittest, torch, tempfile


class Contract(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(761)

    def test_decline_unknown(self):
        with self.assertRaises(ValueError):
            op("Other", {}, [torch.eye(3)])

    def test_padding(self):
        x = torch.arange(3).float().view(1, 1, -1)
        p = torch.tensor([0, 0, 2, 0, 0, 1])
        self.assertEqual(
            op("Pad", dict(mode="edge"), [x, p]).flatten().tolist(), [0, 0, 0, 1, 2, 2]
        )

    def test_slice(self):
        z = torch.arange(10)
        self.assertEqual(
            op(
                "Slice",
                {},
                [
                    z,
                    torch.tensor([-1]),
                    torch.tensor([-99]),
                    torch.tensor([0]),
                    torch.tensor([-1]),
                ],
            ).tolist(),
            list(range(10))[::-1],
        )

    def test_mask(self):
        scores = op(
            "BlockAttention",
            {},
            [torch.tensor([True, False]), torch.tensor([2.0, 3.0])],
        )
        self.assertEqual(torch.softmax(scores, 0).tolist(), [0, 1])

    def test_guard(self):
        p = dict(
            name="bad",
            constant={},
            steps=[("Div", {}, ["x", "y"], ["z"])],
            release={},
            result="z",
        )
        with self.assertRaises(ValueError):
            execute(p, {}, dict(x=torch.ones(1), y=torch.zeros(1)))

    def test_liveness(self):
        steps = [("Mul", {}, ["x", "w"], ["m"]), ("Add", {}, ["m", "w"], ["z"])]
        p = dict(
            name="dense",
            constant={"w": "weight"},
            steps=steps,
            release=release(steps, "z"),
            result="z",
        )
        a = execute(p, dict(weight=torch.tensor(3)), dict(x=torch.tensor(4)))
        self.assertEqual(int(a), 15)

    def test_finite_parameters(self):
        from safetensors import safe_open

        p = LAB / "DoryVoice/model.safetensors"
        if not p.exists():
            self.skipTest("full model not installed")
        with safe_open(p, framework="pt") as f:
            plan = json.loads(f.metadata()["graph"])
            from repair192 import links

            tied = list(links(plan))
            self.assertEqual(len(tied), 100)
            self.assertEqual(len({k[1] for k in tied}), 34)
            self.assertFalse(
                any(
                    "char_embedder.weight" in name
                    for v in plan.values()
                    for name in v["constant"]
                )
            )
            self.assertTrue(
                all(
                    torch.isfinite(f.get_tensor(k)).all()
                    for k in f.keys()
                    if k.startswith("speech.")
                )
            )
            self.assertEqual(len(f.keys()), 2550)

    def test_phrase_conservative(self):
        from compare192 import cross_scores

        cases = [
            ("0", "zero", 0),
            ("The number is 2", "The number is two.", 2),
            ("The number is 3", "three", 3),
            ("The number is 4", "The number is five", 5),
        ]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            write(
                path / "test",
                dict(
                    items=[
                        dict(text=x, heard=y, top=z, mode="image") for x, y, z in cases
                    ]
                ),
            )
            cross_scores(path / "test", path / "out")
            value = read(path / "out")["image"]
            self.assertEqual(value["exact"], 2)
            self.assertEqual(value["agreement"], 3)
            self.assertEqual(value["first_correct"], 3)

    def test_numbers(self):
        self.assertEqual(
            normalize("Nine plus six is fifteen."), normalize("9 plus 6 is 15.")
        )
        self.assertEqual(normalize("twenty-one"), normalize("21"))
        self.assertNotEqual(
            normalize("one green bottle"), normalize("11 green bottles")
        )
        self.assertEqual(score(["a", "cat", "slept"], ["the", "cat"]), 2)

    def test_repair(self):
        for up in [True, False]:
            v = torch.randn(10, 17)
            h = orient(v if up else v.T, 10, up)
            new = h + 0.05 * torch.randn_like(h)
            b = torch.randn(17, 6)
            before = b.clone()
            c, metric = compensate(h, new, b)
            self.assertGreater(metric["before"], 0.01)
            self.assertLess(metric["after"], 0.00001)
            self.assertTrue(torch.equal(before, b))
            self.assertTrue(torch.allclose(new @ c, h @ b, atol=0.00001))

    def test_noop(self):
        x = torch.randn(4, 8)
        u = torch.randn(8, 3)
        r, stats = compensate(x, x, u)
        self.assertTrue(torch.equal(u, r))
        self.assertEqual(stats["change"], 0.0)

    def test_fail_closed(self):
        x = torch.eye(10)
        u = torch.randn(10, 4)
        for a in (x * torch.inf, x * 0, x * 0.001, x[:2]):
            with self.assertRaises(ValueError):
                compensate(x, a, u)

    def test_export(self):
        from repair192 import proposal

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = torch.randn(6, 10)
            t = torch.randn(10, 4)
            key = "backbone.layers.3.mixer.up_proj.weight"
            plan = {
                "flow": {
                    "constant": {"w": "speech.factor"},
                    "steps": [
                        [
                            "Joint",
                            dict(block=1, up=True, channels=6),
                            ["in", "w", "b"],
                            ["out"],
                        ]
                    ],
                }
            }
            save_file(
                {key: old, "speech.factor": t},
                root / "model.safetensors",
                metadata={"graph": json.dumps(plan)},
            )
            write(root / "experiment.json", dict(model=sha(root / "model.safetensors")))
            changed = old.roll(1, 0)
            save_file({key: changed}, root / "changed")
            proposed = root / "trial"
            proposal(root, root / "changed", proposed)
            adjusted = load_file(proposed / "repaired.safetensors")["speech.factor"]
            self.assertTrue(torch.allclose(changed @ adjusted, old @ t, atol=1e-5))
            with self.assertRaises(ValueError):
                proposal(root, root / "changed", proposed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
