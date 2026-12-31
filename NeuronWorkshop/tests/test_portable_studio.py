"""End-to-end local Workshop, cross-panel safeguards and local HTTP boundary."""
from pathlib import Path
import http.client
import json
import tempfile
import threading
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.common import WorkshopError
from workshop_core.consensus import ReplaySuite,fingerprint
from workshop_core.evaluation import evaluate
from workshop_core.history import verify_bake
from workshop_core.runners import Sequential
from workshop_core.server import LocalServer
from workshop_core.studio import Studio


class Session(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.studio=Studio(self.root)
        self.base=self.studio.inputs/"model.npz"
        np.savez(self.base,w=np.diag([1.,.5]),aux=np.array([4.,5.]))
        self.plan=dict(label="version one",edits=[dict(target="w",op="add",slice=[1,1],value=1.)])
        self.settings=dict(type="dense",layers=[dict(weight="w")],trace=True)
        self.panel=dict(split="test",batches=[1,2],cases=[dict(id="x",input=[1,1],accept=[1]),
                                                            dict(id="y",input=[0,1],accept=[1])])
        self.job("create",kind="tensor",model=self.base.name)
        self.ref=self.job("stage",plan=self.plan)["revision"]

    def job(self,action,**kw):
        return self.studio.run(dict(action=action,project="A",**kw))

    def grade(self,name="First",ref=None,panel=None):
        return self.job("grade",name=name,revision=ref or self.ref,runtime=self.settings,panel=panel or self.panel)

    def test_predict_stage_and_trace_other_models(self):
        plan=dict(layers=self.settings["layers"],toward=self.ref,scales=[-.1,.25,.75,1.])
        local=dict(self.panel,split="validation")
        out=self.job("screen_path",plan=plan,panel=local,check_all=True)
        self.assertIsNone(out["revision"])
        self.assertEqual(out["selected"],2)
        self.assertEqual(len(self.job("open")["history"]),1)
        trial=self.job("screen_path",plan=plan,panel=local,stage=True)
        rev=trial["revision"]
        self.assertEqual(len(self.job("open")["history"]),2)
        self.assertEqual(trial["rows"][2]["gains"],["x"])
        with self.assertRaises(ValueError):self.grade("Leaked",rev)
        path=self.job("transmission",plan=dict(maps={"S":{"weight":"w"}},
                      routes=[["S","S"]]),revision=rev,against="base")
        for k,value in [("before",.5),("after",1.25)]:
            f=path[k]["routes"][0]["final"]["prefix_frobenius"]
            self.assertAlmostEqual(f,(1+value**4)**.5)

    def test_detached_recovery_and_reopen(self):
        self.assertTrue(self.grade()["summary"]["eligible"])
        self.studio=Studio(self.root)
        self.assertEqual(self.studio.run({"action":"inventory"})["projects"][0]["name"],"A")
        self.assertEqual(self.job("open")["results"][0]["revision"],self.ref)
        rec=self.job("bake",name="Ready",report="First",revision=self.ref)
        self.assertTrue(rec["replayed"])
        self.assertEqual(len(rec["tests"]),1)
        expected=self.base.read_bytes()
        self.base.unlink()
        self.assertEqual(self.job("recovery")["children"]["exports"],["Ready"])
        self.assertEqual(self.job("verify",export="Ready")["status"],"graded")
        self.assertEqual(self.job("evidence",report="First")["summary"]["gains"],["x"])
        self.assertEqual(self.job("branch",name="Share",revision=self.ref)["ancestors"],0)
        restored=self.job("undo",export="Ready",name="Original")
        self.assertTrue(restored["exact_files"])
        self.assertEqual((Path(restored["output"])/self.base.name).read_bytes(),expected)
        with self.assertRaises(WorkshopError):
            self.job("undo",export="Ready",name="Original")

    def test_same_weights_conflicting_panel(self):
        good=self.grade()
        other=self.job("stage",plan=dict(self.plan,label="alternate"))["revision"]
        self.assertNotEqual(self.ref,other)
        # Additional inputs can expose a loss that was missing from the original test.
        more=dict(self.panel,cases=[dict(id="p",input=[1,0.9],accept=[0]),
                                    dict(id="q",input=[1.1,1],accept=[1])])
        self.assertFalse(self.grade("More",other,more)["summary"]["eligible"])
        reports=self.job("open")["results"]
        self.assertEqual(reports[0]["conflicts"],["More"])
        self.assertEqual(reports[0]["weights"],reports[1]["weights"])
        self.assertEqual(reports[0]["id"],good["id"])
        with self.assertRaisesRegex(WorkshopError,"same weights"):
            self.job("bake",revision=self.ref,name="Bad",report="First")
        self.assertFalse((self.root/"Projects"/"A"/"exports"/"Bad").exists())
        result=self.job("bake",revision=self.ref,name="Research",weights_only=True)
        self.assertEqual(result["status"],"storage-only")
        self.assertEqual(result["tests"],[])

    def test_two_passes_through_detour(self):
        good=self.grade()
        def aux(parent,x):
            return self.job("stage",revision=parent,plan=dict(edits=[dict(
                        target="aux",op="add",slice=[0],value=x)]))["revision"]
        candidate=aux(aux(self.ref,2),-2)
        second=self.grade("Alternate history",candidate)
        self.assertTrue(second["summary"]["eligible"])
        result=self.job("bake",revision=self.ref,name="Paid",report="First")
        self.assertEqual([r["id"]for r in result["tests"]],[good["id"],second["id"]])
        path=Path(result["receipt"])
        record=json.loads(path.read_bytes())
        record["tests"]["reports"].pop()
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(WorkshopError,"test-set"):
            verify_bake(path.parent)

    def test_cannot_add_unrelated_panel(self):
        j=Project(self.base,self.root/"Projects"/"A"/"history",create=False)
        runner=Sequential(self.settings["layers"],trace=True)
        other=j.stage(dict(edits=[dict(target="w",op="add",slice=[1,1],value=2)]))
        self.assertNotEqual(fingerprint(j.ledger,self.ref),fingerprint(j.ledger,other))
        a,b=(evaluate(j,r,self.panel,runner)for r in (self.ref,other))
        with self.assertRaisesRegex(WorkshopError,"different weights"):
            ReplaySuite(j,self.ref,a,runner,additional=[(b,runner)])
        with self.assertRaisesRegex(WorkshopError,"Primary"):
            ReplaySuite(j,self.ref,b,runner,additional=[(a,runner)])

    def test_studio_grade_excludes_executables_and_invalid_paths(self):
        for name in ("..","D:/bogus","hello/../../file","CON","a.b","NUL","a "):
            with self.subTest(name=name),self.assertRaises((OSError,WorkshopError)):
                self.studio.run(dict(action="create",kind="tensor",model=self.base.name,project=name))
        with self.assertRaises(WorkshopError):
            self.job("grade",revision=self.ref,name="no",panel=self.panel,runtime={"type":"process","command":["never"]})
        with self.assertRaises(WorkshopError):
            self.job("stage",plan=str(self.root/"plan.json"))
        with self.assertRaises(WorkshopError):
            self.job("preset",file="../other.json")
        with self.assertRaises(WorkshopError):
            self.job("stage",plan=dict(edits=[dict(target="w",op="add",value=dict(file="../hidden.dat"))]))
        with self.assertRaises(WorkshopError):
            self.job("bake",name="out",revision=self.ref,weights_only="yes",report="none")

    def test_diagnostics_and_lock(self):
        info=self.job("inspect",tensor="w",revision=self.ref,against="base")
        self.assertEqual(info["changed"],1)
        self.assertEqual(info["peaks"][0]["index"],[1,1])
        self.assertEqual(self.job("diff",revision=self.ref,against="base")["tensors"][0]["changed"],1)
        with self.studio.lock:
            with self.assertRaises(WorkshopError):
                self.job("open")
            self.assertTrue(self.job("pause")["pausing"])
            self.assertTrue(self.studio.pause.is_set())
            self.assertIn("active",self.job("status"))
        self.job("open")
        self.assertFalse(self.studio.pause.is_set())

    def test_archive_aliases(self):
        altered=self.studio.inputs/"altered"
        altered.mkdir()
        prev=self.studio.inputs/"old"
        prev.mkdir()
        (prev/"run.dat").write_bytes(b"old")
        (altered/"run.dat").write_bytes(b"new")
        def job(k,**kw):return self.studio.run(dict(action=k,project="Native",**kw))
        job("create",kind="archive",model="old")
        rev=job("capture",label="change",candidate="altered")["revision"]
        self.assertEqual(job("diff",revision=rev,against="base")["modified"],["run.dat"])
        ready=job("bake",revision=rev,name="Release",weights_only=True)
        self.assertEqual((Path(ready["output"])/"run.dat").read_bytes(),b"new")
        self.assertEqual(job("verify",export="Release")["revision"],rev)
        self.assertEqual(job("branch",revision=rev,name="Copy")["kind"],"structural")
        prev.rename(self.root/"moved")
        out=job("undo",export="Release",name="Recovered")
        self.assertEqual((Path(out["output"])/"run.dat").read_bytes(),b"old")


class BrowserProtocol(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        s=self.server=LocalServer(Studio(folder.name))
        self.addCleanup(s.server_close)
        serving=threading.Thread(target=s.serve_forever,kwargs={"poll_interval":.02},daemon=True)
        serving.start()
        self.addCleanup(serving.join,2.)
        self.addCleanup(s.shutdown)
        self.headers={"Content-Type":"application/json","Origin":s.origin,"X-Workshop-Session":s.capability}

    def call(self,path="/api",*,headers=None,body=b'{"action":"inventory"}',method="POST"):
        c=http.client.HTTPConnection("127.0.0.1",self.server.server_port,timeout=180)
        try:
            c.request(method,path,body=body,headers=headers if headers is not None else self.headers)
            r=c.getresponse()
            return r.status,r.read(),r.headers
        finally:c.close()

    def test_browser_cannot_fetch_local_secrets_or_run_commands(self):
        status,raw,headers=self.call()
        self.assertEqual(status,200)
        self.assertIn("input_folder",json.loads(raw)["result"])
        self.assertEqual(headers["Cache-Control"],"no-store")
        self.assertIn("frame-ancestors 'none'",headers["Content-Security-Policy"])
        for name in ("/","/workshop.css","/mark.svg","/workshop.js","/library.js"):
            status,raw,_=self.call(name,method="GET",body=None)
            self.assertEqual(status,200)
            self.assertNotIn(self.server.capability.encode(),raw)
        for name in ("/../history.json","/api","/workshop_core/server.py","/index.html?x=1"):
            self.assertEqual(self.call(name,method="GET",body=None)[0],404)
        for headers in ({},dict(self.headers,Host="example.org"),dict(self.headers,Origin="null"),
                        dict(self.headers,Origin="https://example.org"),
                        {**self.headers,"X-Workshop-Session":"missing"}):
            self.assertEqual(self.call(headers=headers)[0],403)
        for body in (b'[]',b'{"action":"unknown"}',b'{"action":"status","action":"inventory"}',b'{bad',b'{"action":false}'):
            self.assertEqual(self.call(body=body)[0],400)
        self.assertEqual(self.call(headers={**self.headers,"Content-Type":"text/plain"})[0],400)

    def test_local_example_fresh_fold_and_recovery(self):
        def query(action,**params):
            status,raw,_=self.call(body=json.dumps(dict(action=action,project="Study",**params)).encode())
            result=json.loads(raw)
            self.assertEqual(status,200,result.get("error"))
            return result["result"]
        ref=query("create",kind="example")["revision"]
        original=query("open")
        def preset(name):return query("preset",file=name+".json")
        options=dict(name="Shortlist",runtime=original["runtime"])
        trial=query("campaign",steps=1,plan=preset("groups"),panel=preset("validation"),**options)
        self.assertEqual(trial["measured"],1)
        self.assertTrue(query("freeze",**options)["eligible"])
        result=query("confirm",panel=preset("test"),report="unseen",**options)
        self.assertFalse(result["summary"]["eligible"])
        self.assertGreater(result["summary"]["candidate"],result["summary"]["baseline"])
        self.assertTrue(result["summary"]["losses"])
        matches=query("open")["results"]
        self.assertIn("unseen",next(x for x in matches if x["revision"]==ref)["conflicts"])
