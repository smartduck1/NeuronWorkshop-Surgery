import copy
import types
import unittest
import torch
from wsp_tools.wsp_live_surgery import LiveChain, trace, hf_observer, checked, decision
from wsp_tools.wsp_schedules import trace_schedules
from wsp_tools.wsp_chaintrace import compare


def row(i, ok, **kw):
    return dict(
        dict(
            id="one",
            context="blind",
            tokenizer="t",
            rubric="m",
            answer=str(i),
            prompt_ids=[1],
            ids=[i],
            ok=ok,
            free=True,
            stop="stop",
            checks=[ok],
        ),
        **kw,
    )


def gen(rows):
    return (dict(name=k, parent=p, rows=[r]) for k, p, r in rows)


def grid(v):
    return {s: [[copy.deepcopy(v)] for _ in range(2)] for s in ("one", "mix")}


class History(unittest.TestCase):
    def test_cap(self):
        a, b, c = row(3, True), row(4, False, stop="length"), row(5, False)
        v = decision([a], [b])
        self.assertFalse(v["eligible"])
        self.assertEqual(v["pending"], ["one"])
        self.assertFalse(v["input_losses"])
        self.assertEqual(compare(a, b)["verdict"], "review")
        u = trace(gen([("a", None, a), ("b", "a", b), ("c", "b", c)]))
        self.assertEqual(u[1]["review"], ["one"])
        self.assertFalse(u[1]["open_losses"] or u[1]["input_open_losses"])
        self.assertFalse(u[2]["open_losses"]["one"]["adjacent"])
        self.assertEqual(u[2]["input_open_losses"][0]["first_observed_bad"], "c")

    def test_layout_tree(self):
        wrong, ok, other = row(1, False), row(2, True), row(3, True)
        r = grid(wrong)
        bad = grid(other)
        bad["mix"][0] = [wrong]
        n = [
            dict(name="a", parent=None, rows=r),
            dict(name="b", parent="a", rows=grid(ok)),
            dict(name="c", parent="b", rows=bad),
            dict(name="d", parent="a", rows=r),
            dict(name="e", parent="c", rows=grid(other)),
        ]
        t = trace_schedules(n)
        self.assertEqual(t[1]["retention"]["gains"], ["one"])
        self.assertEqual(t[2]["retention"]["missing"], ["one"])
        self.assertFalse(t[3]["retention"]["missing"])
        self.assertFalse(t[3]["by_run"]["1/mix"]["open_losses"])
        self.assertEqual(t[4]["by_run"]["1/mix"]["restored"][0]["first_observed_bad"], "c")
        self.assertTrue(t[4]["retention"]["clear"])
        self.assertNotIn("eligible", t[4]["retention"])
        for nodes in ([], n[1:], n + n[:1]):
            with self.assertRaises(ValueError):
                trace_schedules(nodes)
        self.assertEqual(
            trace_schedules(n, protected=(grid(ok),))[3]["retention"]["missing"], ["one"]
        )

    def test_bad_settings(self):
        for kw in (dict(force=[]), dict(force=None), dict(forced=0)):
            with self.assertRaises(ValueError):
                checked([row(2, True, **kw)])
        with self.assertRaises(ValueError):
            LiveChain(None)
        with self.assertRaises(ValueError):
            LiveChain(lambda _: [], repeat_check=0)
        with self.assertRaises(ValueError):
            LiveChain(lambda _: []).assess(None, [], "bad", limits="false")

    def test_decoder(self):
        class Token:
            def __call__(self, *args, **kw):
                return {"input_ids": torch.tensor([[77]])}

            def decode(self, x, **kw):
                return str(x)

        class Mock:
            generation_config = types.SimpleNamespace(decoder_start_token_id=2, eos_token_id=2)
            config = types.SimpleNamespace(is_encoder_decoder=True)

            def get_input_embeddings(self):
                return types.SimpleNamespace(weight=torch.zeros(1))

            def generate(self, **kw):
                seq = torch.tensor([[2, 1, 2]])
                if not kw["return_dict_in_generate"]:
                    return seq
                return types.SimpleNamespace(
                    sequences=seq,
                    scores=(torch.tensor([[0.5, 3.0, 1.0]]), torch.tensor([[0.0, 1.0, 2.0]])),
                )

        m = Mock()

        def run(m, tr=False):
            return hf_observer(
                Token(),
                [dict(id="encoder", prompt="x", expected="[1, 2]")],
                tokenizer_id="token",
                context="match",
                grade_id="ok",
                token_scores=tr,
                grade=lambda case, answer: answer == case["expected"],
            )(m)[0]

        a = run(m)
        self.assertTrue(a["ok"])
        self.assertEqual(compare(a, run(m, True))["state"], "equal")
        m.generation_config.repetition_penalty = 1.25
        with self.assertRaises(ValueError):
            compare(a, run(m))
        m.generation_config.forced_eos_token_id = 2
        with self.assertRaises(ValueError):
            run(m)
