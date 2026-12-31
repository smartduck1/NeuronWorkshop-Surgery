"""Journal recovery, restart independence and checks against prompt leakage."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.evaluation import observe,panel_spec
from workshop_core.runners import response,Transformer
from workshop_core.teacher import refine
from wsp_tools.wsp_recursive_thought_rewriter import RewriteRun
from wsp_tools.wsp_thinking_lessons import teach


class Rewrite(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.panel=dict(split="train",cases=[dict(id="one",input="Return twice six",accept=[12],grade="numeric")])

    def test_resume_skip_notes_and_leakage(self):
        d=self.root/"task"
        job=RewriteRun(d,self.panel,"named teacher",attempts=3,rounds=3)
        calls=[]
        def agent(q):
            calls.append((q["attempt"],q["round"]))
            self.assertNotIn("accept",q)
            if not q["round"]:self.assertIsNone(q["previous"])
            else:
                self.assertNotIn("secret",str(q["previous"]))
                self.assertEqual(q["previous"]["correct"],q["round"]==2)
            answer=["<note>secret</note>9","12","12.0"if q["attempt"]else "8"][q["round"]]
            return dict(answer=answer,stop="stop")
        a=job.run(agent,steps=2)
        self.assertFalse(a["complete"])
        with self.assertRaises(WorkshopError):job.export(self.root/"lessons")
        with self.assertRaises(WorkshopError):RewriteRun(d,self.panel,"another teacher")
        with self.assertRaisesRegex(RuntimeError,"failed"):
            job.run(lambda _q:(_ for _ in ()).throw(RuntimeError("failed")))
        (d/"STOP").touch()
        self.assertEqual(job.run(agent),a)
        (d/"STOP").unlink()
        resumed=RewriteRun(d,self.panel,"named teacher",attempts=3,rounds=3)
        report=resumed.run(agent)
        self.assertEqual(len(calls),9)
        self.assertEqual(len(set(calls)),9)
        self.assertTrue(report["complete"])
        self.assertEqual(report["transitions"],{"lost":1,"correct alternative":2,"recovered":3})
        self.assertEqual(len(report["lessons"][0]["alternatives"]),2)
        self.assertEqual(report["pairs"][0]["rejected"],"9")
        self.assertFalse(any("secret"in f.read_text("utf8")for f in d.rglob("*.json")))
        self.assertEqual(resumed.export(self.root/"lessons")["pairs"],1)
        first=d/"observations/000000000/answer.json"
        first.write_bytes(first.read_bytes().replace(b'"9"',b'"8"'))
        with self.assertRaisesRegex(WorkshopError,"Damaged"):
            job.report()

    def test_repeats_in_one_chain_do_not_count_as_multiple_votes(self):
        run=RewriteRun(self.root/"task",self.panel,"teacher",attempts=2,rounds=6,feedback=False)
        def agent(q):
            if q["round"]:self.assertNotIn("correct",q["previous"])
            return dict(answer="12"if not q["attempt"]else "<think>12",stop="stop")
        report=run.run(agent)
        self.assertFalse(report["lessons"])
        self.assertEqual(report["review"][0]["pending"],1)
        report=refine(self.panel,lambda x,last,i,j:dict(answer="12"if j==0 else "1",stop="stop"),rounds=4)
        self.assertFalse(report["lessons"])
        with self.assertRaises(WorkshopError):
            RewriteRun(self.root/"other",dict(self.panel,split="test"),"model")

    def test_real_runner_envelope(self):
        np.savez(self.root/"m.npz",a=np.array([1.],np.float32))
        project=Project(self.root/"m.npz",self.root/"history")
        class Runtime:
            identity="test runtime"
            def __call__(self,path,request):
                with np.load(path,allow_pickle=False)as z:assert z["a"][0]==1
                text=request["items"][0]["input"]
                assert "12"not in text and "accept"not in str(request)
                value="12"if "Did not pass"in text else "6"
                return response(request,[dict(id="question",answer=value,stop="stop")])
        summary=teach(project,"base",self.panel,Runtime(),self.root/"teaching",
                    output=self.root/"saved",attempts=2)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["pairs"],1)
        records=json.loads((self.root/"saved/pairs.jsonl").read_bytes())
        self.assertEqual((records["chosen"],records["rejected"]),("12","6"))

    def test_one_model_load_multiple_fresh_requests(self):
        runner=Transformer(max_tokens=7)
        panel=panel_spec(dict(self.panel,repeats=5))
        def predict(model,tok,request,**kw):
            return response(request,[dict(id="one",answer=12,stop="stop")])
        with patch("workshop_core.text_model.checkpoint",return_value=(object(),object())) as setup,\
             patch("workshop_core.text_model.greedy",side_effect=predict)as generate:
            observe(self.root,runner,panel)
            self.assertEqual(setup.call_count,1)
            self.assertEqual(generate.call_count,5)
            self.assertEqual([c.args[2]["repeat"]for c in generate.call_args_list],list(range(5)))

    def test_command_names_unique_across_editions(self):
        root=Path(__file__).resolve().parents[1]
        labels=[]
        for path in (root/"workshop.py",root/"workshop_core/cli.py"):
            for f in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(f,ast.Call)and (getattr(f.func,"attr",None)=="add_parser" or getattr(f.func,"id",None)=="cmd"):
                    if f.args and isinstance(f.args[0],ast.Constant):
                        labels.append(f.args[0].value)
        self.assertEqual(len(labels),len(set(labels)))
        self.assertIn("teach",labels)
        self.assertIn("review-answers",labels)
