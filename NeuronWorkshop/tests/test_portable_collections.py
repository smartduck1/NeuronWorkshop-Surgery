"""Check deployment receipts, grouped robustness and classification guards."""
import hashlib
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from workshop_lab.storage import distribution,plan,reuse,wire
from workshop_lab.speech import gain,reserve,interactions
from workshop_lab.sweep import paired,pages


class Packs(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name)

    def test_dedup_after_exact_transport(self):
        root=self.root
        p=root/"state"
        encoded=root/"state.wsp"
        original=bytes(range(23))*60031
        p.write_bytes(original)
        meta=wire.pack(p,encoded)
        self.assertEqual(meta,wire.pack(p))
        self.assertEqual(wire.restore(encoded,meta,root/"restored"),hashlib.sha256(original).hexdigest())
        self.assertEqual(original,(root/"restored").read_bytes())
        with self.assertRaises(FileExistsError):wire.restore(encoded,meta,root/"restored")
        row=dict(path="model/state",sha256=meta["sha256"],size=len(original))
        catalog=dict(packs=[dict(id="core",files=[row],required=True),dict(id="other",files=[row])])
        self.assertEqual(len(distribution.inventory(catalog)),1)
        chosen,stats=plan.plan(catalog,{"packs/model/state":meta})
        self.assertEqual(chosen[row["path"]]["size"],encoded.stat().st_size)
        self.assertEqual(stats["listed"],2*len(original))
        self.assertEqual(stats["installed"]["before"],len(original))
        self.assertEqual(wire.delta({"new":meta},{"old":meta})["new_blocks"],0)
        for r in (dict(meta,wire=1),dict(meta,chunks=[]),dict(meta,wire_sha256="f"*64)):
            with self.assertRaises(ValueError):wire.restore(encoded,r,root/"bad")
            self.assertFalse((root/"bad").exists())
        encoded.write_bytes(encoded.read_bytes()[:-1])
        with self.assertRaises(ValueError):wire.restore(encoded,meta,root/"truncated")
        with self.assertRaises(ValueError):distribution.inventory(dict(packs=catalog["packs"]*2))

    def test_names_and_duplicates(self):
        a=dict(sha256="1"*64,size=5)
        b=dict(sha256="2"*64,size=8)
        r=reuse.plan({"original":a},{"copy":a,"second":b,"third":b})
        self.assertEqual(r["added_bytes"],8)
        self.assertEqual(r["reuse"],{"copy":"original","third":"second"})
        for x in ("Original","original/child","../bad","c:bad","nul.bin"):
            with self.assertRaises(ValueError):reuse.plan({"original":a},{x:a})
        with self.assertRaises(ValueError):reuse.plan({"original":a},{"original":b})

    def test_page_roundtrip(self):
        keys=[-2**31,-65539,-1,*range(256),300,2**31-1]
        payload=b"LID1"+pages.pack32(1,1)+b"de"+pages.pack32(len(keys))+struct.pack("<%di"%len(keys),*keys)+bytes(i%256 for i in keys)
        compact,stats=pages.transcode(payload,True)
        self.assertEqual(stats["dense_pages"],1)
        self.assertEqual(pages.transcode(compact,False)[0],payload)
        with self.assertRaises(ValueError):pages.transcode(compact[:-2],False)


class Analyses(unittest.TestCase):
    def test_sign_and_grouping(self):
        rows=[("one","a",1,0,1,1),("one","b",1,0,1,0),("two","a",1,1,1,0)]
        r=paired.stats(iter(rows))
        self.assertEqual(r["cautious"]["group_wins"],1)
        self.assertEqual(r["broad"]["group_losses"],1)
        self.assertEqual(r["broad"]["sign_p"],1)
        self.assertEqual(reserve.error_interval(iter([("a",0,2),("a",3,3)]),repeats=22),[60,60])
        with self.assertRaises(ValueError):paired.stats(rows*2)
        with self.assertRaises(ValueError):reserve.error_interval([("a",1,0)])

    def test_analytical_gains(self):
        rng=np.random.default_rng(719)
        a,b=rng.integers(-6,6,(2,505,7))
        y=rng.integers(0,7,len(a))
        before=a.argmax(1)==y
        grid=np.arange(-32,97)/32
        for m in (np.ones(len(a),dtype=bool),rng.random(len(a))<.5):
            fixed,lost=gain.sweep(a,b,y,grid,mask=m)
            for i,t in enumerate(grid):
                right=(a+t*(b-a)).argmax(1)==y
                self.assertEqual((fixed[i],lost[i]),((~before&right&m).sum(),(before&~right&m).sum()))

    def test_history_aliases(self):
        from workshop_lab.vision import history
        from workshop_lab.device import history as h1
        from workshop_lab.storage import history as h2
        from workshop_lab.cross import history as h3
        from workshop_lab.speech import history as h4
        for lib in (h1,h2,h3,h4):
            self.assertIs(lib.History,history.History)
            self.assertTrue(lib.grade(dict(accept=["b"]), "b"))

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"SciPy")
    def test_sound(self):
        from workshop_lab.sweep import conditions
        from workshop_lab.speech import difficulty,cases
        from workshop_core.common import json_new
        with tempfile.TemporaryDirectory()as t:
            p=Path(t)
            np.savez(p/"split.npz",h=np.eye(2),k=np.eye(2))
            json_new(p/"integrity.json",dict(hashes=dict(split=difficulty.digest(p/"split.npz"))))
            result=cases.read(p,"split")
            self.assertEqual(len(result),2)
            records=[dict(split="test",file="split.npz",fields=["h","k"],source="a",label=0)]
            self.assertEqual(next(difficulty.banks(p,records))[2].shape,(2,2,2))
            (p/"split.npz").write_bytes(b"wrong")
            with self.assertRaises(ValueError):cases.read(p,"split")
        for n in [128,48000]:
            x=np.sin(np.arange(n)*.2).astype("f")
            a=conditions.variants(x,"source-A")
            b=conditions.variants(x,"source-A")
            np.testing.assert_array_equal(a["packet"],b["packet"])
            np.testing.assert_array_equal(a["clean"],x)
            self.assertTrue(all(np.isfinite(f).all()and f.shape==(n,)for f in a.values()))
            self.assertEqual(len(difficulty.variants(x,7)),4)
        with self.assertRaises(ValueError):conditions.variants([2,np.inf],"s")

    @unittest.skipUnless(all(importlib.util.find_spec(k)for k in ("onnx","onnxruntime","scipy")),"ONNX tools")
    def test_class_preservation(self):
        from workshop_lab.speech import diagnose,protect
        from test_portable_graph import head,run
        a=np.roll(np.eye(4,3,dtype='f'),1,axis=1)
        b=np.eye(4,3,dtype="f")
        x=np.eye(4)
        base,new=head(a),head(b)
        p,q=run(base,x),run(new,x)
        changed=protect.protect(base,new,["one"],labels=["zero","one","two"])
        np.testing.assert_array_equal(run(changed,x),np.where((p.argmax(1)==1)[:,None],p,q))
        y=np.array([0,1,0,0])
        rows=[dict(group=str(i//2),source="clean",view=str(i),accept=[str(t)])for i,t in enumerate(y)]
        r=diagnose.discrimination(q,y,p,rows,watch=[0])
        self.assertEqual((r["fixed"],r["lost"],r["changed"]),(2,1,3))
        self.assertEqual(r["watch_rows"],3)
        with self.assertRaises(ValueError):diagnose.discrimination(q,y,p*2,rows)
