"""Rollback, guard, branch, crash and checkpoint regression tests. CPU, no network."""

import json, tempfile, unittest
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import save_file
from wsp_tools.wsp_surgery import (
    WeightPatchTransaction,
    compute_nullspace_projector,
    alpha_edit_linear,
)
from wsp_tools.wsp_weight_lab import (
    WeightVersionTree,
    MultiDirectionArena,
    ModuleDelta,
    CandidateDirection,
    fuse_directions_orthogonally,
)


def model(dtype=torch.float32):
    m = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)).to(
        dtype=dtype
    )
    with torch.no_grad():
        for i, v in enumerate(m):
            v.weight.copy_(
                torch.tensor([[0.23819, -0.46331], [0.07581, 0.61208]]) + i * 0.31
            )
    return m


def values(m):
    return [p.detach().clone() for p in m.parameters()]


def same(m, v):
    return len(v) == len(list(m.parameters())) and all(
        torch.equal(p.view(torch.uint8), q.view(torch.uint8))
        for p, q in zip(values(m), v)
    )


def delta(module="0", amplitude=1.1384756):
    return ModuleDelta(
        module,
        torch.tensor([[amplitude], [-0.2]]),
        torch.tensor([[0.27108351, -0.3014842]]),
    )


def tx(m, d=None):
    t = WeightPatchTransaction(m)
    d = d or delta(amplitude=1000.0)
    t.add_rank_k_patch(d.module_name, m[0], d.lora_B, d.lora_A)
    return t


def logits(m):
    return m[0].weight.clone()


def score(m):
    return float(m[0].weight[0, 0].detach())


def crash(m):
    if score(m) > 0.24:
        raise RuntimeError("injected exception")
    return logits(m)


def dirs():
    return [CandidateDirection("x", [delta()])]


class Transaction(unittest.TestCase):
    def test_rollback_native(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            m = model(dtype)
            v = values(m)
            t = tx(m)
            t.apply()
            self.assertFalse(same(m, v))
            t.rollback()
            t.rollback()
            self.assertTrue(same(m, v), str(dtype))

    def test_reject_kl(self):
        m = model()
        v = values(m)
        t = tx(m)
        self.assertFalse(t.commit_with_kl_guard(logits, max_anchor_kl=0.01)[0])
        self.assertTrue(same(m, v))

    def test_crash(self):
        m = model()
        v = values(m)
        with self.assertRaisesRegex(RuntimeError, "injected"):
            tx(m).commit_with_kl_guard(crash)
        self.assertTrue(same(m, v))

    def test_nan_output(self):
        m = model()
        v = values(m)

        def bad(m):
            return logits(m) if score(m) < 0.24 else logits(m) * float("nan")

        with self.assertRaises(ValueError):
            tx(m).commit_with_kl_guard(bad)
        self.assertTrue(same(m, v))

    def test_patches_owned(self):
        m = model()
        d = delta()
        t = tx(m, d)
        value = logits(m) + d.lora_B @ d.lora_A
        d.lora_A.zero_()
        t.apply()
        self.assertTrue(torch.equal(logits(m), value))

    def test_incomplete_group(self):
        m = model()
        v = values(m)
        t = tx(m)
        with self.assertRaises((ValueError, RuntimeError)):
            t.add_rank_k_patch("1", m[1], torch.ones(2, 1), torch.ones(1, 3))
            t.apply()
        self.assertTrue(same(m, v))

    def test_round_overflow(self):
        m = model(torch.float16)
        v = values(m)
        with self.assertRaises((ValueError, FloatingPointError)):
            tx(m, delta(amplitude=1e9)).apply()
        self.assertTrue(same(m, v))

    def test_per_case_guard(self):
        m = model()
        v = values(m)
        t = tx(m, delta(amplitude=-5.0))

        def rows(m):
            return torch.cat((logits(m), torch.zeros(1000, 2)))

        ok, kl = t.commit_with_kl_guard(rows, max_anchor_kl=0.01, max_case_kl=0.1)
        self.assertLess(kl, 0.01)
        self.assertFalse(ok)
        self.assertTrue(same(m, v))
        self.assertEqual(t.last_check["changed"], [0])

    def test_correct_alias(self):
        m = model()
        t = tx(m, delta(amplitude=-5.0))
        ok, kl = t.commit_with_kl_guard(
            logits, max_anchor_kl=8.0, accepted_ids=[{0, 1}, {1}]
        )
        self.assertTrue(ok)
        self.assertEqual(t.last_check["lost"], [])
        t.rollback()
        ok, _ = t.commit_with_kl_guard(
            logits, max_anchor_kl=8.0, accepted_ids=[{0}, {1}]
        )
        self.assertFalse(ok)
        self.assertEqual(t.last_check["lost"], [0])

    def test_nan_limit(self):
        m = model()
        v = values(m)
        with self.assertRaises(ValueError):
            tx(m).commit_with_kl_guard(logits, float("nan"))
        self.assertTrue(same(m, v))

    def test_full_preserve(self):
        P, i = compute_nullspace_projector(torch.eye(3), 1.0, 0.0)
        self.assertEqual(i["preserved_rank"], 3)
        self.assertTrue(torch.equal(P, torch.zeros(3, 3)))

    def test_empty_preserve(self):
        for count in (0, 1, 5):
            P, i = compute_nullspace_projector(torch.zeros(count, 3), 1.0, 0.0)
            self.assertEqual(i["preserved_rank"], 0)
            self.assertTrue(torch.equal(P, torch.eye(3)))

    def test_conflicting_target(self):
        m = model()[0]
        with self.assertRaises(ValueError):
            alpha_edit_linear(
                m,
                torch.tensor([[1.0, 0.0]]),
                torch.tensor([1.0, 0.0]),
                torch.zeros(2),
                energy_keep=1.0,
                ridge=0.0,
            )

    def test_ridge(self):
        m = model()[0]
        b, a, r = alpha_edit_linear(
            m,
            torch.eye(2),
            torch.tensor([1.0, 0.0]),
            torch.zeros(2),
            energy_keep=1.0,
            ridge=0.1,
        )
        self.assertTrue(r["soft"])
        self.assertGreater(r["alpha_preserve_drift"], 0)
        self.assertTrue(
            torch.allclose((m.weight + b @ a)[:, 0], torch.zeros(2), atol=1e-6)
        )

    def test_scaled_key(self):
        m = model()[0]
        for factor in (1e-5, 1.0, 1e3):
            k = torch.tensor([1.0, 1.0]) * factor
            b, a, r = alpha_edit_linear(
                m,
                torch.tensor([[1.0, 0.0]]),
                k,
                torch.tensor([1.0, 1.0]),
                energy_keep=1.0,
                ridge=0.0,
            )
            self.assertEqual(float(a[0, 0]), 0.0)
            self.assertLess(
                float(((m.weight.detach() + b @ a) @ k - torch.ones(2)).abs().max()),
                2e-4,
            )


class Branch(unittest.TestCase):
    def setUp(self):
        self.m = model()
        self.t = WeightVersionTree(self.m)
        self.before = values(self.m)
        self.root = self.t.head_id
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)

    def test_callback_exception(self):
        with self.assertRaisesRegex(RuntimeError, "injected"):
            MultiDirectionArena(self.t, crash, score).evaluate_candidates(dirs())
        self.assertTrue(same(self.m, self.before))
        self.assertEqual(self.t.head_id, self.root)

    def test_atomic_multi(self):
        with self.assertRaises((KeyError, AttributeError, ValueError)):
            self.t.commit_deltas("incomplete", [delta(), delta("absent")])
        self.assertTrue(same(self.m, self.before))
        self.assertEqual(self.t.head_id, self.root)

    def test_already_mutated_no_snapshot(self):
        with self.assertRaises(ValueError):
            self.t.commit_deltas("bad", [delta()], already_applied=True)
        self.assertEqual(self.t.head_id, self.root)

    def test_already_mutated_mismatch(self):
        self.t._ensure_pristine_saved("0")
        with torch.no_grad():
            self.m[0].weight.add_(3)
        with self.assertRaises(ValueError):
            self.t.commit_deltas("bad", [delta()], already_applied=True)
        self.assertEqual(self.t.head_id, self.root)
        self.assertTrue(same(self.m, self.before))

    def test_applied_match(self):
        self.t._ensure_pristine_saved("0")
        tx(self.m, delta()).apply()
        new = values(self.m)
        c = self.t.commit_deltas("agree", [delta()], already_applied=True)
        self.t.rollback()
        self.assertTrue(same(self.m, self.before))
        self.t.checkout(c.commit_id)
        self.assertTrue(same(self.m, new))

    def test_incomplete_lora(self):
        file = self.dest / "broken.safetensors"
        save_file({"0.lora_A": delta().lora_A}, str(file))
        with self.assertRaises(ValueError):
            self.t.load_commit_from_safetensors(str(file))
        self.assertEqual(self.t.head_id, self.root)

    def test_repeated_module(self):
        with self.assertRaises(ValueError):
            self.t.commit_deltas("duplicates", [delta(), delta()])
        self.assertTrue(same(self.m, self.before))

    def test_rollback_zero(self):
        node = self.t.commit_deltas("fix", [delta()]).commit_id
        self.t.rollback(0)
        self.assertEqual(self.t.head_id, node)
        with self.assertRaises(ValueError):
            self.t.rollback(-1)

    def test_detach_cpu(self):
        d = delta()
        self.t.commit_deltas("save", [d])
        after = values(self.m)
        d.lora_A.fill_(2.0)
        self.t.checkout(self.t.head_id)
        self.assertTrue(same(self.m, after))

    def test_no_flat_commit(self):
        result = MultiDirectionArena(
            self.t, logits, lambda m: 0.0, max_anchor_kl=2, max_norm_ratio=20.0
        ).evaluate_candidates(dirs(), min_gain_to_commit=0.0)
        self.assertFalse(result["committed"])
        self.assertTrue(same(self.m, self.before))

    def test_precision_threshold(self):
        a = MultiDirectionArena(
            self.t,
            logits,
            lambda m: 0.000099 if score(m) > 0.24 else 0.0,
            max_anchor_kl=2,
            max_norm_ratio=20.0,
            kl_penalty=0.0,
        )
        self.assertFalse(
            a.evaluate_candidates(dirs(), min_gain_to_commit=0.0001)["committed"]
        )
        self.assertTrue(same(self.m, self.before))

    def test_full_scale_safe_half_better(self):
        a = MultiDirectionArena(
            self.t,
            logits,
            lambda m: -((score(m) - 0.39) ** 2),
            max_anchor_kl=2,
            max_norm_ratio=20.0,
            kl_penalty=0.0,
        )
        r = a.evaluate_candidates(dirs())
        self.assertEqual(r["winner"]["scale"], 0.5)
        self.assertTrue(r["committed"])

    def test_orthogonal_rank(self):
        x = CandidateDirection(
            "x",
            [ModuleDelta("0", torch.tensor([[1.0, 0.0], [0.0, 0.0]]), torch.eye(2))],
        )
        y = CandidateDirection("y", [ModuleDelta("0", torch.eye(2), torch.eye(2))])
        q = fuse_directions_orthogonally(x, y).deltas[0]
        self.assertTrue(torch.equal(q.lora_B @ q.lora_A, torch.eye(2)))

    def test_fp32_disk(self):
        c = self.t.commit_deltas("fix", [delta()])
        m = values(self.m)
        self.t.save_ledger(str(self.dest))
        self.t.rollback()
        meta = json.loads((self.dest / "weight_lab_ledger.json").read_bytes())
        leaf = meta["commits"][c.commit_id]
        self.t.load_commit_from_safetensors(str(self.dest / leaf["delta_file"]))
        self.assertTrue(same(self.m, m))

    def test_branch_reload(self):
        c1 = self.t.commit_deltas("one", [delta()])
        first = values(self.m)
        c2 = self.t.commit_deltas("two", [delta("1")])
        second = values(self.m)
        self.t.rollback()
        c3 = self.t.commit_deltas("three", [delta("1", 0.87)])
        third = values(self.m)
        self.t.save_ledger(str(self.dest))
        m = model()
        t = WeightVersionTree(m)
        t.restore_ledger(self.dest)
        self.assertEqual(t.head_id, c3.commit_id)
        self.assertTrue(same(m, third))
        for c, v in ((c2, second), (c1, first), (c3, third)):
            t.checkout(c.commit_id)
            self.assertTrue(same(m, v))
        t.checkout(self.root)
        self.assertTrue(same(m, self.before))

    def test_drift(self):
        self.t.commit_deltas("one", [delta()])
        self.t.save_ledger(str(self.dest))
        m = model()
        m[0].weight.detach().add_(0.1)
        before = values(m)
        t = WeightVersionTree(m)
        with self.assertRaises(ValueError):
            t.restore_ledger(self.dest)
        self.assertTrue(same(m, before))
        self.assertEqual(t.head_id, self.root)

    def test_storage_damage(self):
        self.t.commit_deltas("one", [delta()])
        self.t.save_ledger(str(self.dest))
        path = next(self.dest.rglob("*.safetensors"))
        path.write_bytes(path.read_bytes()[:-1] + bytes([path.read_bytes()[-1] ^ 1]))
        m = model()
        t = WeightVersionTree(m)
        with self.assertRaises(ValueError):
            t.restore_ledger(self.dest)
        self.assertTrue(same(m, self.before))
        self.assertEqual(t.head_id, self.root)


if __name__ == "__main__":
    unittest.main()
