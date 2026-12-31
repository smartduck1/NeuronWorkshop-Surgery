"""Unit tests for the function runner and hidden inputs, including near misses and unsupported code."""

import unittest, json
from wsp_tools.code_checks import tasks, assessment, input_trace
from wsp_tools.live_results import mark


class Functional(unittest.TestCase):
    def setUp(self):
        self.deck = tasks()

    def test_equivalents(self):
        for code in [
            "def f(xs):\n return [x**2 for x in xs if x%2]",
            "def f(xs):\n out=[]\n for i in xs:\n  if i%2 != 0: out.append(i*i)\n return out",
        ]:
            result = assessment(self.deck["code.odd"], code, "stop")
            self.assertEqual(result["passed"], 16)

    def test_reference_programs(self):
        examples = {
            "running": "def f(xs):\n s=0\n a=[]\n for x in xs:\n  s += x\n  a.append(s)\n return a",
            "first": "def f(s):\n for i,c in enumerate(s):\n  if s.count(c)==1: return i\n return -1",
            "overlap": "def f(a,b,c,d):\n return max(0,min(b,d)-max(a,c))",
            "stable": "def f(xs):\n return list(dict.fromkeys(xs))",
            "second": "def f(xs):\n s=sorted(set(xs),reverse=True)\n return s[1] if len(s)>1 else None",
            "runs": "def f(s):\n last=None\n n=0\n best=0\n for c in s:\n  n=n+1 if c==last else 1\n  best=max(best,n)\n  last=c\n return best",
            "balance": "def f(xs):\n return next((i for i in range(len(xs)) if sum(xs[:i])==sum(xs[i+1:])), -1)",
            "odd": "def f(xs):\n return [i*i for i in xs if i%2]",
        }
        for name, code in examples.items():
            row = mark(self.deck["code." + name], code, "stop")
            self.assertTrue(row["ok"], (name, row))
            self.assertEqual(row["passed"], 16)

    def test_misses(self):
        for code in [
            "def f(xs):\n return sorted(set(xs))",
            "def f(xs):\n return xs",
            "def f(xs):\n return xs[1:]",
            "def f(xs):\n return None",
        ]:
            row = mark(self.deck["code.stable"], code, "stop")
            self.assertIs(row["ok"], False)
            self.assertLess(row["passed"], 16)

    def test_review(self):
        for code in [
            "import os\ndef f(xs): return xs",
            "def f(xs): return unknown(xs)",
            "def f(xs): return xs.__class__",
            "def f(xs):\n while True: pass",
            "def f(xs):return [0]*10000000",
        ]:
            self.assertIsNone(mark(self.deck["code.stable"], code, "stop")["ok"])
        self.assertIsNone(
            mark(self.deck["code.stable"], "def f(xs): return xs", "length")["ok"]
        )
        self.assertFalse(
            mark(self.deck["code.stable"], "def f(xs): return )", "stop")["ok"]
        )

    def test_distinct(self):
        for item in tasks(suite="both").values():
            self.assertEqual(len({json.dumps(x[0]) for x in item["examples"]}), 16)
        self.assertTrue(all("examples" not in r["prompt"] for r in self.deck.values()))

    def test_harder(self):
        deck = tasks(suite="challenge")
        self.assertEqual(len(deck), 4)
        examples = {
            "bounded": "def f(xs,k):\n best=None\n for i in range(len(xs)):\n  s=0\n  for j in range(i,min(len(xs),i+k)):\n   s+=xs[j]\n   if best is None or s>best: best=s\n return best",
            "ring": "def f(xs):\n best=cur=0\n for v in xs+xs:\n  cur=cur+1 if v else 0\n  best=max(best,cur)\n return min(best,len(xs))",
            "pairs": "def f(xs):\n s=0\n d={}\n for v in xs:\n  s+=d.get(-v,0)\n  d[v]=d.get(v,0)+1\n return s",
            "leaders": 'def f(xs):\n best=float("-inf")\n out=[]\n for i in range(len(xs)-1,-1,-1):\n  if xs[i]>best:\n   out.append(i)\n   best=xs[i]\n return out[::-1]',
        }
        for key, f in examples.items():
            self.assertTrue(mark(deck["code." + key], f, "stop")["ok"], key)

    def test_partial(self):
        item = self.deck["code.odd"]
        a, b, c = [
            dict(answer="def f(xs): return " + s, stop="stop")
            for s in [
                "[x*x for x in xs if x%2 and x>0]",
                "[x*x for x in xs if x%2]",
                "[x*x for x in xs if x%2 and x<0]",
            ]
        ]
        obs = input_trace(item, [a, b, c])
        self.assertTrue(obs["change"]["gains"] and obs["change"]["losses"])
        self.assertFalse(obs["original"]["losses"])
        self.assertTrue(obs["repair"]["losses"])

    def test_counter_no_promotion(self):
        item = self.deck["code.first"]
        a = dict(
            answer="def f(s):\n from collections import Counter\n c=Counter(s)\n for i,ch in enumerate(s):\n  if c[ch]==1:return i\n return -1",
            stop="stop",
        )
        self.assertIsNone(mark(item, **a)["ok"])
        b = dict(a, answer=a["answer"].replace("from collections", "from unknown"))
        obs = input_trace(item, [a, a, b])
        self.assertTrue(obs["original"]["relaxed"])
        self.assertEqual(sum(obs["observed"][0]["flags"]), 16)
        self.assertIsNone(obs["change"])

    def test_two_oracles_and_shrinking(self):
        from wsp_tools.code_witness import reference, exact
        from wsp_tools.code_checks import live_grade

        for seed in range(12):
            for key, item in tasks(seed, "both").items():
                for args, want in item["examples"]:
                    self.assertTrue(exact(reference(item, args), want), key)
        item = tasks(suite="challenge")["code.leaders"]
        a = dict(
            answer="def f(xs): return [i for i,x in enumerate(xs) if all(x>y for y in xs[i+1:])]",
            stop="stop",
        )
        b = dict(answer="def f(xs): return list(range(len(xs)))", stop="stop")
        obs = input_trace(item, [a, b, a])
        self.assertEqual(obs["witness"]["outcomes"], ["pass", "[0, 1]", "pass"])
        self.assertEqual(obs["witness"]["arguments"], [[0, 0]])
        self.assertEqual(
            live_grade(item, b["answer"])["checks"], obs["observed"][1]["flags"]
        )
        self.assertEqual(live_grade(item, b["answer"], "length")["checks"], [None] * 16)
        self.assertTrue(live_grade(item, a["answer"])["ok"])


if __name__ == "__main__":
    unittest.main()
