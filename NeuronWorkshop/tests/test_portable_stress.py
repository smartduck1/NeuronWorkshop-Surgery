"""Check reference problems independently and reject malformed response formats."""
import json
import re
import unittest
from workshop_core.evaluation import _grade
from wsp_tools.wsp_count_plan_bench import build
from wsp_tools.wsp_stress_bench_v2 import stress


class Stress(unittest.TestCase):
    def test_splits_and_counting(self):
        seen=set()
        for split in ("train","validation","test"):
            cases=build(split=split,size=4,difficulty=8)["cases"]
            for c in cases:
                self.assertNotIn(c["input"],seen)
                seen.add(c["input"])
                if c["grade"]=="items":
                    answer=c["accept"][0]
                    self.assertTrue(_grade(c,json.dumps(answer))[0])
                    self.assertFalse(_grade(c,"answer "+json.dumps(answer))[0])
                    self.assertFalse(_grade(c,json.dumps(answer+[0]))[0])
                    self.assertFalse(_grade(c,"[NaN]")[0])
                    wrong=list(answer)
                    wrong[-1]+=1
                    self.assertEqual(_grade(c,json.dumps(wrong))[1],[True]*(len(wrong)-1)+[False])
                if c["group"]=="overlap":
                    needle,haystack=re.findall("[ACGT]{3,}",c["input"])
                    total=len(re.findall(f"(?={needle})",haystack))
                    self.assertEqual([total],c["accept"])

    def test_long_context_and_schedules(self):
        task=stress(seed=321,size=4,groups=["recurrence","routes","retrieval","prerequisites"])
        self.assertEqual(task,stress(seed=321,size=4,groups=["recurrence","routes","retrieval","prerequisites"]))
        for c in task["cases"]:
            text=c["input"]
            if c["group"]=="retrieval":
                table=dict((int(k),int(v))for k,v in re.findall(r"(\d+)=(\d+)",text))
                ids=json.loads(re.search(r"\[\d+(?:, \d+)*\]",text)[0])
                expected=[table[k]for k in ids]
            elif c["group"]=="routes":
                edges=json.loads(text[text.index("[["):text.index("]]")+2])
                start=int(re.search(r"Starting at (\d+)",text)[1])
                goals=json.loads(text[text.rindex("["):text.rindex("]")+1])
                dist={start:0}
                for _ in range(len(edges)):
                    for a,b,cost in edges:
                        dist[b]=min(dist.get(b,10**7),dist.get(a,10**7)+cost)
                expected=[dist[k]for k in goals]
            elif c["group"]=="recurrence":
                seed,series,factor,mod=re.search(r"s = (\d+).*?(\[.*?\]).*?of \((\d+) .*?divided by (\d+)",text).groups()
                values=json.loads(series)
                expected=sum(v*pow(int(factor),p)for p,v in enumerate(reversed([int(seed),*values])))%int(mod)
            else:
                jobs=json.loads(text[text.index("{"):text.index("}")+1])
                order=json.loads(text[text.rindex("["):text.rindex("]")+1])
                def finish(tag):
                    duration,deps=jobs[str(tag)]
                    return duration+max((finish(k)for k in deps),default=0)
                expected=[finish(t)for t in order]
            self.assertEqual(c["accept"],[expected])
