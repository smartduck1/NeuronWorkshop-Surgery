"""Restore a shared model and follow per-case changes from a real saved experiment."""
import importlib.util,unittest,tempfile
from pathlib import Path
import numpy as np
from workshop_lab.vision import history,store
from workshop_lab.storage import gate,attribution
from workshop_lab.storage.replay import EvidenceTable
from workshop_lab.device import impact,rescue
from workshop_lab.cross import repeat
from workshop_lab.frontier import score
from workshop_core import Project
from workshop_core.common import json_new,hashfile
from workshop_core.runners import Sequential
from workshop_core.campaign import Campaign
from workshop_core.evaluation import evaluate
from wsp_tools.wsp_live_surgery import LiveChain


class Journal(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.p=p=Path(t.name)
        self.j=history.History(p/"graph")
        self.cases=[dict(id=k,group=k,accept=["a","A"],exact=True)for k in ("x","y","z")]
    def test_merge_loss_and_rescue(self):
        h=self.j
        h.suite("test",self.cases)
        for name,parents,answers in [
          ("q",(),"bba"),("l",("q",),"aba"),("r",("q",),"bab"),("j",("l","r"),"aaA")]:
            h.save(name,name.encode()*23,name,parents=parents,suffix=".bits",share=True)
            h.record("test",name,dict(zip(("x","y","z"),answers)))
        self.assertEqual(h.doctor()["nodes"],4)
        self.assertEqual(h.compare("test","q","j")["changed_correct"],["z"])
        self.assertEqual(h.trace("test","j","z")["losses"][0]["child"],"r")
        self.assertEqual(h.scan("test","j")["ever_worse"],["z"])
        self.assertEqual(impact.report(h,"test","q",["l","r","j"])["avoidable_losses"],["z"])
        self.assertEqual(len(rescue.compare(h,"test","q")["matrix"]),12)
        res=attribution.explain(h,"test",dict(factors=["one","two"],members=dict(zip("0123","qlrj"))))
        from workshop_lab.speech.interactions import interaction
        replay=interaction(h,"test","q","l","r","j")
        self.assertEqual(replay["patterns"]["1101"],["z"])
        self.assertEqual(replay["recovered_parent_loss"],["z"])
        self.assertEqual(replay["rescued_by_merge"],[])
        self.assertEqual(res["counts"]["recovered_loss"],1)
        self.assertEqual(res["cases"]["z"]["minimal_harms"],["r"])
        self.assertEqual(sum(res["shapley"].values()),2.)
        plan=dict(schema=1,base="q",loss_limit=0,minimum_groups=1,minimum_labels=0,
                  suites=dict(test=dict(n=3,run=gate.fingerprint(h,"test","q"))))
        self.assertEqual(gate.evaluate(h,plan,"j")["decision"],"meets_configured_checks")
        self.assertEqual(gate.evaluate(h,plan,"r")["decision"],"hold")
        with self.assertRaises(FileExistsError):h.save("q",b"x","overwrite")
        with self.assertRaises(ValueError):h.names("../outside")
        copied=store.compact(h.root,self.p/"new")
        self.assertTrue(copied["verified"])
        replica=history.History(self.p/"new")
        self.assertEqual(replica.answers("test","r",True),h.answers("test","r",True))
        with self.assertRaises(ValueError):store.compact(h.root,h.root/"inside")
    def test_aliases_are_explicit(self):
        c=dict(id="language10",prompt="Return a unit",expected="A",group="language",kind="word")
        spec=repeat.spec(c)
        self.assertEqual(spec["accept"],["A"])
        self.assertFalse(history.grade(spec,"Ampere (A)"))
        b=repeat.spec(dict(c,id="my case",expected=["A","ampere"]))
        self.assertTrue(history.grade(b,"Ampere"))
        self.assertFalse(history.grade(dict(number=9007199254740992),"9007199254740993"))
        self.assertFalse(score.grade("9007199254740993",dict(number=9007199254740992)))
        case=dict(c,id="check",expected=[1,2],kind="array")
        self.assertEqual(repeat.score_input(case,{"answer":"[1, 2]","stop":"stop"}),"[1,2]")
        self.assertTrue(repeat.score_input(case,{"answer":"[1, 2]","stop":"length"}).startswith("[incomplete"))
        same=repeat.stable_effect(dict(x=b),[dict(x="No")]*2,[dict(x="A"),dict(x="ampere")])
        self.assertEqual(same["fixed"],["x"])
        self.assertEqual(same["same_config_rewrites"],["x"])
        with self.assertRaises(ValueError):repeat.stable_effect(dict(x=b),[dict(x="No")]*2,[dict(x="A")]*3)
        self.assertEqual(history.error_cost(dict(accept=["Hello THERE"],metric="wer"),"hello there"),0)
    @unittest.skipUnless(importlib.util.find_spec("safetensors"),"SafeTensors")
    def test_parts_and_recovery(self):
        from safetensors.numpy import save,load
        from workshop_lab.cross.safepool import fragments
        h=self.j
        rng=np.random.default_rng(8)
        fixed=rng.normal(size=(1024,32)).astype("f")
        hashes=[]
        for i,label in enumerate(("base","change")):
            raw=save(dict(common=fixed,edit=np.full((8,),i,dtype="f")))
            self.assertEqual(b"".join(fragments(raw)),raw)
            hashes.append(history.sha(raw))
            h.save(label,raw,"change one tensor",parents=["base"]if i else [],
                   suffix=".safetensors",share=True)
        del raw
        self.assertLess(store.size(h.root),fixed.nbytes*1.5)
        h.checkout("change",self.p/"restored.safetensors")
        self.assertEqual(hashfile(self.p/"restored.safetensors"),hashes[1])
        recovered=load((self.p/"restored.safetensors").read_bytes())
        np.testing.assert_array_equal(recovered["common"],fixed)
        np.testing.assert_array_equal(recovered["edit"],1)
        self.assertEqual(history.sha(h.model("base")),hashes[0])
        with self.assertRaises(FileExistsError):h.checkout("base",self.p/"restored.safetensors")
    def test_evaluation_bridge(self):
        p=self.p
        np.savez(p/"m.npz",weight=np.array([[1,1,1],[0,0,0]],dtype="f"))
        j=Project(p/"m.npz",p/"history")
        bank=dict(split="validation",batches=[1,3],repeats=2,
                  cases=[dict(id=str(i),input=v.tolist(),accept=[int(i!=2)])
                         for i,v in enumerate(np.eye(3))])
        def edit(delta):return dict(target="weight",op="add",slice=[1,None],value=delta)
        plan=dict(groups=[dict(name="east",edits=[edit([2,0,2])]),dict(name="west",edits=[edit([0,2,-2])])])
        runner=Sequential([dict(weight="weight")])
        c=Campaign(j,p/"campaign",plan,bank,runner)
        c.run(3)
        grouped=EvidenceTable.campaign(c)
        explanation=grouped.explain()
        self.assertEqual(explanation["counts"]["recovered_loss"],1)
        self.assertEqual(explanation["scope"],"validation")
        last=explanation["order"][-1]
        self.assertEqual(grouped.node(last)["physical_parents"],["base"])
        self.assertEqual(len(grouped.node(last)["parents"]),2)
        self.assertEqual(grouped.variants(last)["0"],[1])
        self.assertEqual(grouped.compare()["impact"]["avoidable_losses"],["2"])
        report=evaluate(j,last,bank,runner)
        json_new(p/"measure.json",report)
        h=LiveChain.evidence_table(j,p/"measure.json")
        self.assertEqual(h.ancestors(last),["base",last])
        self.assertEqual(h.compare()["impact"]["stats"][0]["better"],2)
        report["payload"]["runtime"]="different"
        with self.assertRaises(ValueError):EvidenceTable(j,report)
