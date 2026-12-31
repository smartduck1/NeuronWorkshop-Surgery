"""Recorded evidence and recoveries across arbitrary profiles without a native runner."""
import json,tempfile,unittest,copy
from pathlib import Path
import numpy as np
from workshop_core.common import json_new
from workshop_lab.evidence import deck,calibrate,clock,equivalence,health,identify,portability,triplets
from workshop_lab.recovery import deck as recovery_deck,dose,eval as replay,lineage,response,witness,review
from workshop_lab.live.q_native import asbf,asfloat


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p=Path(tmp.name)
        self.rows=[dict(id="r"+str(i),group="g"+str(i),domain="numeric",kind="int",prompt=str(i)+"+1",
                 expected=i+1,split="fresh"if i else "anchor")for i in range(12)]
    def test_sham_and_anchors(self):
        bank=deck.register(self.rows,["edge"],echoes=2)
        json_new(self.p/"register.json",bank)
        self.assertEqual(deck.sha(self.p/"register.json"),recovery_deck.sha(self.p/"register.json"))
        tables=recovery_deck.collect(bank,{"edge":(lambda s:"1",lambda s:"**"+str(1+int(s.split('+')[0]))+"**")})
        settings=calibrate.calibration(bank,tables)
        self.assertTrue(all(item["expectation_met"]for item in settings["synthetic"].values()))
        self.assertEqual(settings["synthetic"]["duplicate"]["decision"],"hold")
        self.assertEqual(settings["empirical"]["edge"]["max_sham_magnitude"],0)
        self.assertEqual(equivalence.sensitivity(bank,tables)["edge"]["blockers"],[])
        bank["rows"][0]["expected"]=2
        with self.assertRaises(ValueError):deck.collect(bank,{})
        with self.assertRaises(ValueError):calibrate.calibration(bank,tables)
        with self.assertRaises(ValueError):deck.register(self.rows+[self.rows[-1]],["hot"])
    def test_two_runtimes(self):
        folders=[]
        for index,engine in enumerate(("desktop","phone")):
            p=self.p/engine
            folders.append(p)
            p.mkdir()
            json_new(p/"config.json",dict(engine=engine,panel="same"))
            answers=[dict(id="r0",ids=[1+index],answer="1.00"if index else "1",stop="stop"),
                     dict(id="r1",ids=[5],answer="2",done="DONE trial x y z "+("length"if index else "stop"))]
            (p/"raw.jsonl").write_text("".join(json.dumps(x)+"\n"for x in answers),encoding="utf8")
            self.assertEqual(identify.grades(self.rows[:2],answers),{"r0":1,"r1":1-index})
            self.assertEqual(clock.tokens(p),[[1+index],[5]])
        x=portability.compare_runs(*folders,self.rows[:2])
        self.assertEqual(x["engines"],["desktop","phone"])
        self.assertEqual((x["same_tokens"],x["same_text"],x["grade_changes"]),(1,1,1))
        self.assertEqual(x["changes"][0]["id"],"r1")
        with self.assertRaises(ValueError):portability.stop_reason(dict(done="?"))
        with self.assertRaises(ValueError):portability.compare_runs(folders[0],folders[0],self.rows[:2])
        a=[dict(row,change="fixed")for row in self.rows[:3]]
        b=[dict(row,change="lost"if i!=1 else "fixed")for i,row in enumerate(self.rows[:3])]
        diffs=portability.directions(a,b)
        self.assertEqual(diffs["fixed"],["r1"])
        self.assertEqual(diffs["disagreement"],["r2"])
    def test_profile_fingerprints(self):
        left=dict(control_clean=True,cases=[dict(id="a",values=[0,1,0,1]),dict(id="b",values=[0,0,1,1])])
        right=copy.deepcopy(left)
        right["present"]=[0,1,3]
        report=identify.design(left,right,platforms=("laptop","device"))
        self.assertEqual(len(report["paths"]),7)
        self.assertEqual(report["tree"]["depth"],2)
        findings=identify.locate(report["keys"],report["signatures"],{"a":0,"b":1})
        self.assertEqual(findings["compatible"],["laptop-2"])
        self.assertEqual(len(identify.locate(report["keys"],report["signatures"],{"a":1},errors=1)["compatible"]),7)
        edges=portability.portable_edges(left,right)
        self.assertEqual(len(edges),2)
        self.assertEqual(edges[0]["gains"],["a"])
    def test_clock_profiles(self):
        records={p+"t"+str(ms):dict(cases=[dict(id="x",answers=["a","b"],expected="t",
                   scores=[0,0]if ms==5 else [1,1])])for p in ("engineA","engineB")for ms in (5,17)}
        x=clock.compare(records,{"engineA":2,"engineB":[True,False]},steps=[5,17],reference=17)
        self.assertFalse(x["control_ok"])
        self.assertEqual(x["profiles"]["engineB"]["sensitive"],["x"])
        records["engineAt17"]["cases"][0]["scores"]=[0,1]
        x=clock.compare(records,{"engineA":2,"engineB":2},steps=[5,17],reference=17)
        self.assertEqual(x["profiles"]["engineA"]["unstable"],["x"])
        with self.assertRaises(ValueError):clock.compare(records,{"engineA":2},steps=[5,17],reference=17)
        data=[dict(study="x",engine="one",run=i,id="a",tokens=5,prompt_ms=t,wall_s=t/1000)for i,t in enumerate([20,35,2500.])]
        self.assertEqual(health.summarize(data)["flagged_runs"],[2])
        with self.assertRaises(ValueError):health.summarize(data+[data[0]])
    def test_explanations_and_variations(self):
        signed=dict(self.rows[1],group="signed")
        self.assertTrue(review.review(signed,"Sum = 2")[0])
        self.assertFalse(review.review(signed,"Sum = 2 or 3")[0])
        self.assertFalse(review.review(signed,"Sum = 2","length")[0])
        profiles={"alpha":("9","old"),"beta":("8","repair")}
        rows=[dict(id=str(i),group="one",block="s",expected=v)for i,v in enumerate([1,1,2])]
        runs={triplets.tag(name,o,profiles):{r["id"]:dict(ok=int(name=="beta"or i!=2),answer="x")
              for i,r in enumerate(rows)}for name in profiles for o in "abc"}
        x=triplets.summarize(rows,runs,profiles=profiles,orders=list("abc"))
        self.assertEqual(x["profiles"]["alpha"]["missed_change"],1)
        self.assertEqual(x["comparisons"]["alpha-beta"]["net"],1)
        self.assertEqual(len(x["profiles"]["alpha"]["correct"]),3)
        self.assertTrue(triplets.stable([[1,1,1],[1,1,1],[1,0,1]])["order_flip"])
    def test_rounding_and_branches(self):
        a,b=[asbf(v).tobytes()for v in ([1.,2.,-1.],[1.015625,3.,0.])]
        d=dose.blend(a,b,50)
        witness.nearest(a,b,d,50)
        self.assertEqual(dose.split("f50_branch"),("branch",50))
        np.testing.assert_array_equal(asfloat(np.frombuffer(d,dtype="<u2")),[1.0078125,2.5,-.5])
        with self.assertRaises(ValueError):witness.nearest(a,b,a,50)
        with self.assertRaises(ValueError):witness.nearest(a,b,a[:2],50)
        self.assertEqual(lineage.transition(lineage.classify([0,0]),lineage.classify([1,1])),"recovery")
        self.assertEqual(lineage.transition("pass","mixed"),"unsettled")
        self.assertEqual(len(response.transitions({0:0,1:1,2:0,3:1})),3)
    def test_repeated_comparison(self):
        a={r["id"]:dict(r,ok=int(i!=2),answer="one",tokens=[1])for i,r in enumerate(self.rows[:3])}
        b={k:dict(row,answer="changed",tokens=[2],ok=1)for k,row in a.items()}
        history=[{"a":a,"b":b},{"b":b,"a":a}]
        measured=replay.matched(history,"a","b")
        self.assertEqual(measured["stats"]["all"]["fixed"],["r2"])
        self.assertEqual(measured["stats"]["all"]["rewrites"],2)
        self.assertEqual(replay.clock_summary(history[0],baseline="a")["b"]["losses"],[])
        with self.assertRaises(ValueError):replay.matched(history[:1],"a","b")
