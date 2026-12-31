"""End-to-end live guard regression tests. No GPU, downloads, or interactive model required."""

from test_tx import (
    model,
    tx,
    delta,
    score,
    values,
    same,
    WeightVersionTree,
    MultiDirectionArena,
    CandidateDirection,
)
from wsp_tools.wsp_live_surgery import (
    decision,
    repeat,
    paired,
    hf_observer,
    LiveChain,
    trace,
)
from pathlib import Path
import torch, json, unittest, tempfile, types


def sample(k, t, ok, **kw):
    z = dict(
        id=k,
        context="fresh",
        tokenizer="test",
        rubric="whole",
        prompt_ids=[2],
        ids=[t, 3],
        ok=ok,
        answer=str(t),
        free=True,
        stop="stop",
    )
    return {**z, **kw}


def answers(m):
    # Fresh exact panel. The largest change wins on average but sacrifices the old answer.
    w = score(m)
    return [
        sample("old", 4 if w < 0.3 else 5, w < 0.8),
        sample("fix", 6 if w < 0.3 else 7, w >= 0.3),
        sample("extra", 9 if w > 0.8 else 8, w > 0.8),
    ]


def anchor(_):
    return torch.ones((2, 5))


class Answers(unittest.TestCase):
    def setUp(self):
        self.m = model()
        self.v = values(self.m)
        self.gate = LiveChain(answers)
        self.tree = WeightVersionTree(self.m, chain=self.gate)

    def test_accept_rewrite(self):
        a = tx(self.m, delta())
        self.assertTrue(a.commit_with_kl_guard(anchor, chain=self.gate)[0])
        self.assertEqual(a.last_check["chain"]["rewritten"], ["old"])
        self.assertEqual(a.last_check["chain"]["gains"], ["fix"])
        a.rollback()
        self.assertTrue(same(self.m, self.v))

    def test_partial_code_tradeoff(self):
        def observe(m):
            changed = score(m) > 0.3
            return [
                sample("new", 21 if changed else 20, changed),
                sample(
                    "old",
                    24 if changed else 23,
                    False,
                    checks=[not changed, changed, False],
                ),
            ]

        a = tx(self.m, delta())
        self.assertFalse(a.commit_with_kl_guard(anchor, chain=LiveChain(observe))[0])
        audit = a.last_check["chain"]
        self.assertEqual(audit["gains"], ["new"])
        self.assertEqual(audit["missing"], [])
        self.assertEqual(audit["input_losses"], {"old": [0]})
        self.assertEqual(audit["input_gains"], {"old": [1]})
        self.assertTrue(same(self.m, self.v))

    def test_partial_branch_trace(self):
        a = sample("fn", 11, False, checks=[True, False])
        b = sample("fn", 12, False, checks=[False, True])
        c = sample("fn", 13, None, checks=[None, None])
        d = sample("fn", 14, True, checks=[True, True])

        def node(n, p, r):
            return dict(name=n, parent=p, rows=[r])

        rows = trace(
            [
                node("base", None, a),
                node("unknown", "base", c),
                node("broken", "unknown", b),
                node("sibling", "base", d),
                node("fixed", "broken", d),
            ]
        )
        self.assertEqual(
            rows[2]["input_first_losses"],
            [
                dict(
                    id="fn",
                    index=0,
                    last_good="base",
                    first_observed_bad="broken",
                    adjacent=False,
                )
            ],
        )
        self.assertFalse(rows[3]["input_first_losses"])
        self.assertEqual(rows[4]["input_restored"], rows[2]["input_first_losses"])
        self.assertFalse(rows[4]["input_open_losses"])
        self.assertFalse(decision([b], [a], [[d]], False)["eligible"])
        self.assertTrue(decision([b], [d], [[a]])["eligible"])
        with self.assertRaises(ValueError):
            repeat([a], [dict(a, checks=[False, True])])
        with self.assertRaises(ValueError):
            decision([a], [dict(d, checks=[True])])
        with self.assertRaises(ValueError):
            decision([a], [dict(d, checks=[True, False])])

    def test_mean_improves_loses_capability(self):
        a = tx(self.m)
        self.assertFalse(a.commit_with_kl_guard(anchor, chain=self.gate)[0])
        self.assertEqual(a.last_check["chain"]["missing"], ["old"])
        self.assertGreater(
            a.last_check["chain"]["candidate"], a.last_check["chain"]["baseline"]
        )
        self.assertTrue(same(self.m, self.v))

    def test_unexpected_observer_error(self):
        def faulty(m):
            if score(m) > 0.3:
                raise RuntimeError("failure")
            return answers(m)

        with self.assertRaises(RuntimeError):
            tx(self.m).commit_with_kl_guard(anchor, chain=LiveChain(faulty))
        self.assertTrue(same(self.m, self.v))

    def test_incomplete_pending(self):
        a = answers(self.m)
        for x in [
            dict(ok=False, stop="length"),
            dict(ids=[10, 3], answer="unresolved", ok=None),
        ]:
            self.assertFalse(
                decision(a, [a[0], dict(a[1], **x), a[2]], require_gain=False)[
                    "eligible"
                ]
            )

    def test_identity_drift(self):
        a = answers(self.m)
        for item in [
            dict(context="different"),
            dict(prompt_ids=[99]),
            dict(rubric="different"),
            dict(tokenizer="wrong"),
            dict(ids=[]),
            dict(force=[1, 2]),
            dict(free=False),
            dict(layer=0),
            dict(diagnostic=True),
            dict(ids=[4, 3], answer="contradiction"),
        ]:
            with self.assertRaises(ValueError):
                decision(a, [dict(a[0], **item), *a[1:]])
        for b in [a[:1], a + a]:
            with self.assertRaises(ValueError):
                decision(a, b)

    def test_equivalent_repeats(self):
        old = [sample("x", 1, True)]
        alt = [sample("x", 2, True)]
        self.assertEqual(repeat(old, alt), ["x"])
        with self.assertRaises(ValueError):
            repeat(old, alt, allow_equivalent=False)
        with self.assertRaises(ValueError):
            repeat(old, [sample("x", 2, False)])
        with self.assertRaises(ValueError):
            paired([old], [alt])
        self.assertTrue(paired([old, alt], [alt, old], require_gain=False)["eligible"])

    def test_protect_unrelated_success(self):
        a = answers(self.m)
        other = [a[0], a[1], sample("extra", 9, True)]
        chain = LiveChain(answers, references=[other])
        self.assertFalse(
            tx(self.m, delta()).commit_with_kl_guard(anchor, chain=chain)[0]
        )
        self.assertEqual(chain.events[0]["missing"], ["extra"])

    def test_unstable(self):
        count = 0

        def drift(m):
            nonlocal count
            count += 1
            return (
                answers(m) if count != 4 else [sample("old", 1, False), *answers(m)[1:]]
            )

        with self.assertRaises(ValueError):
            tx(self.m, delta()).commit_with_kl_guard(anchor, chain=LiveChain(drift))
        self.assertTrue(same(self.m, self.v))

    def test_direct_and_external(self):
        for applied in [False, True]:
            if applied:
                self.tree._ensure_pristine_saved("0")
                tx(self.m, delta(amplitude=5.0)).apply()
            with self.assertRaises(ValueError):
                self.tree.commit_deltas(
                    "unsafe", [delta(amplitude=5.0)], already_applied=applied
                )
            self.assertEqual(self.tree.head_id, "c0_base")
            self.assertTrue(same(self.m, self.v))
        tx(self.m, delta()).apply()
        r = self.tree.commit_deltas("pass", [delta()], already_applied=True)
        self.assertTrue(r.metrics["chain"]["accepted"])

    def test_arena(self):
        arena = MultiDirectionArena(self.tree, anchor, score)
        board = arena.evaluate_candidates(
            [
                CandidateDirection(
                    "bad", [delta(amplitude=9.0)], allow_trust_region_damp=False
                ),
                CandidateDirection("good", [delta()]),
            ]
        )
        self.assertTrue(board["committed"])
        self.assertEqual(board["winner"]["name"], "good")
        self.assertEqual(board["trials"][0]["checks"]["chain"]["missing"], ["old"])

    def test_ancestry(self):
        tr = WeightVersionTree(self.m)
        bad = tr.commit_deltas("loss", [delta(amplitude=5.0)])
        good = tr.commit_deltas("fix", [delta(amplitude=-5.0)])
        tr.checkout("c0_base")
        other = tr.commit_deltas("sibling", [delta()])
        h = tr.head_id
        v = values(self.m)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "tree.json"
            graph = tr.audit_chain(self.gate, destination=f)
            with self.assertRaises(FileExistsError):
                tr.audit_chain(self.gate, destination=f)
            self.assertEqual(json.loads(f.read_bytes()), graph)
        runs = {r["name"]: r for r in graph["trace"]}
        self.assertEqual(runs[bad.commit_id]["missing"], ["old"])
        self.assertEqual(runs[good.commit_id]["restored"][0]["id"], "old")
        self.assertEqual(runs[other.commit_id]["missing"], [])
        self.assertTrue(same(self.m, v))
        self.assertEqual(h, tr.head_id)

    def test_audit_crash(self):
        tr = WeightVersionTree(self.m)
        tr.commit_deltas("good", [delta()])
        h = tr.head_id
        v = values(self.m)

        def boom(m):
            raise RuntimeError("interruption")

        with self.assertRaises(RuntimeError):
            tr.audit_chain(LiveChain(boom))
        self.assertTrue(same(self.m, v))
        self.assertEqual(h, tr.head_id)

    def test_restore_keeps_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree.commit_deltas("pass", [delta()])
            self.tree.save_ledger(tmp)
            new = WeightVersionTree(model(), chain=self.gate)
            new.restore_ledger(tmp)
            self.assertIs(new.chain, self.gate)
            with self.assertRaises(ValueError):
                new.commit_deltas("regress", [delta(amplitude=9.0)])

    def test_hf(self):
        class Tok:
            eos_token_id = 2

            def __call__(self, s, **kw):
                return {"input_ids": torch.tensor([[5]])}

            def decode(self, seq, **kw):
                return "yes"

        class Mock:
            generation_config = types.SimpleNamespace(eos_token_id=None)
            config = types.SimpleNamespace(is_encoder_decoder=False)

            def get_input_embeddings(self):
                return types.SimpleNamespace(weight=torch.zeros(1))

            def generate(self, **kw):
                return torch.tensor([[5, 1, 2]])

        observer = hf_observer(
            Tok(),
            [dict(id="case", prompt="yes?", expected="yes")],
            tokenizer_id="tok",
            context="new",
            grade=lambda c, x: x == c["expected"],
            grade_id="test",
        )
        self.assertEqual(observer(Mock())[0]["ids"], [1, 2])

    def test_hf_margins(self):
        class Tok:
            def __call__(self, s, **kw):
                return {"input_ids": torch.tensor([[5]])}

            def decode(self, seq, **kw):
                return "yes"

            def convert_ids_to_tokens(self, seq):
                return ["tok" + str(t) for t in seq]

        class Mock:
            generation_config = types.SimpleNamespace(eos_token_id=2)
            config = types.SimpleNamespace(is_encoder_decoder=False)

            def get_input_embeddings(self):
                return types.SimpleNamespace(weight=torch.zeros(1))

            def generate(self, **kw):
                return types.SimpleNamespace(
                    sequences=torch.tensor([[5, 1, 2]]),
                    scores=[
                        torch.tensor([[1.0, 4.0, 0.0]]),
                        torch.tensor([[0.0, 1.0, 2.0]]),
                    ],
                )

        case = dict(id="case", prompt="test", expected="yes")
        args = dict(
            tokenizer_id="tok",
            context="reset",
            grade_id="test",
            token_scores=True,
            grade=lambda c, x: True,
        )
        row = hf_observer(Tok(), [case], **args)(Mock())[0]
        self.assertEqual(row["pieces"], ["tok1", "tok2"])
        self.assertEqual(row["scores"][0]["logits"], [4.0, 1.0])
        with self.assertRaises(ValueError):
            hf_observer(Tok(), [case, dict(case, id="second")], **args)(Mock())

    def test_events(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trial"
            gate = LiveChain(answers, directory=path)
            tx(self.m, delta()).commit_with_kl_guard(anchor, chain=gate)
            run = json.loads((path / "000000.json").read_bytes())
            self.assertEqual(len(run["replay"]["rows"]), 3)
            self.assertTrue(run["verdict"]["accepted"])
            self.assertEqual(len(run["trace"]), 2)


if __name__ == "__main__":
    unittest.main()
