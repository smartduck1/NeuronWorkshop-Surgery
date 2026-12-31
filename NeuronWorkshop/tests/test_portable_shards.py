"""Shards can split a number. An unedited byte may belong to a header or a string."""
import json
import tempfile
import struct
from pathlib import Path
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.formats import open_model
from workshop_core.history import undo
from workshop_core.common import WorkshopError


class SplitFiles(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.r=Path(d.name)

    def tf(self,raw,weights,cuts):
        keys=[]
        for i,(lo,hi)in enumerate(zip([0]+cuts,cuts+[len(raw)])):
            name=f"s{i}.bin"
            (self.r/name).write_bytes(raw[lo:hi])
            keys.append(name)
        p=self.r/"model.json"
        js=dict(weightsManifest=[dict(paths=keys,weights=weights)],format="layers-model",modelTopology={})
        p.write_text(json.dumps(js))
        return p

    def test_uneven_shards_and_strings(self):
        prefix=struct.pack("<I",5)+b"short"
        a=np.arange(30,dtype="<f4").reshape(5,6)
        tail=struct.pack("<i",-92)
        specs=[dict(name="title",shape=[1],dtype="string"),
               dict(name="kernel",shape=[5,6],dtype="float32"),
               dict(name="state",shape=[1],dtype="int32")]
        file=self.tf(prefix+a.tobytes()+tail,specs,[1,1,6,17,18,24,111,130])
        p=Project(file,self.r/"trial")
        self.assertEqual(p.model.raw("title"),prefix)
        self.assertEqual(p.model.raw("state"),tail)
        self.assertFalse(p.model.slot("state",edit=False).editable)
        for length in [1,3,7,48,84,123]:
            pieces=list(p.model.blocks("kernel",length))
            self.assertEqual(b"".join(pieces),a.tobytes())
            self.assertTrue(all(len(x)==length for x in pieces[:-1]))
        rev=p.stage(dict(edits=[dict(op="add",target="kernel",slice=[0,None],value=4,broadcast=True)]))
        p.bake(rev,self.r/"out",weights_only=True)
        m=open_model(next((self.r/"out").rglob("model.json")))
        a[0]+=4
        np.testing.assert_array_equal(m.read("kernel"),a)
        self.assertEqual(m.raw("title"),prefix)
        self.assertEqual(m.raw("state"),tail)
        undo(self.r/"out",self.r/"trial",self.r/"recovered")
        self.assertEqual(p.model.snapshot(),open_model(next((self.r/"recovered").rglob("model.json"))).snapshot())

    def test_affine_ranges_and_noop_bits(self):
        for dtype,code in (("uint8","u1"),("uint16","<u2")):
            a=np.array([0,7,11,14,22,34],dtype=code)
            spec=dict(name="w",shape=[2,3],dtype="float32",
                      quantization=dict(min=-2.0,scale=.125,dtype=dtype))
            file=self.tf(a.tobytes(),[spec],[1,3,5])
            p=Project(file,self.r/(dtype+"-history"))
            rev=p.stage(dict(edits=[dict(op="add",target="w",slice=[0,1],value=.125)]))
            a[1]+=1
            self.assertEqual(p.overlay(rev).resolve("w"),a.tobytes())
            with self.assertRaisesRegex(WorkshopError,"range"):
                p.stage(dict(edits=[dict(op="add",target="w",slice=[0,0],value=-.125)]))

    def test_tfjs_refusals(self):
        weights=[dict(name="w",shape=[2],dtype="float32")]
        p=self.tf(b"\0"*8,weights,[2])
        body=json.loads(p.read_bytes())
        for patch in [dict(paths=["s0.bin","s0.bin"]),dict(paths=["../outside.bin"]),
                      dict(paths=["s0.bin"]),dict(paths=["model.json"]),dict(weights=[]),
                      dict(weights=[dict(weights[0],shape=[1])]),
                      dict(weights=[dict(weights[0],quantization=dict(dtype="uint8"))])]:
            p.write_text(json.dumps(dict(weightsManifest=[body["weightsManifest"][0]|patch])))
            with self.assertRaises(WorkshopError):open_model(p)

    def test_constants_and_zeros(self):
        data=b"\x08"*4+np.arange(2,dtype="<f2").tobytes()
        w=[dict(name="a",shape=[4],dtype="float32",quantization=dict(dtype="uint8",min=2,scale=0)),
           dict(name="b",shape=[2],dtype="float32",quantization=dict(dtype="float16"))]
        m=open_model(self.tf(data,w,[1,5]))
        self.assertFalse(m.slot("a",edit=False).editable)
        np.testing.assert_array_equal(m.read("b"),[0.,1.])

    def test_multifile_layout_streamed_scatter_and_protected_bytes(self):
        x=np.arange(1048576,dtype="<f4")
        raw=x.tobytes()
        entries=[]
        for i,(start,end) in enumerate([(0,3),(3,8689),(8689,1048575),(1048575,len(raw))]):
            f=self.r/f"{i}.weights"
            f.write_bytes(b"magic"+raw[start:end]+b"last")
            entries.append(dict(file=f.name,offset=5,size=end-start))
        file=self.r/"multi.wsp.json"
        body=dict(format="workshop.binary.v2",tensors=dict(w=dict(shape=[len(x)],dtype="F32",parts=entries)))
        file.write_text(json.dumps(body))
        p=Project(file,self.r/"project")
        rev=p.stage(dict(edits=[dict(target="w",op="scatter",indices=[[0],[262143],[1048575]],value=[4,4,4])]))
        p.bake(rev,self.r/"delivery",weights_only=True)
        m=open_model(next((self.r/"delivery").rglob("multi.wsp.json")))
        self.assertEqual(m.read("w")[0],4)
        for v in entries:
            raw=m.files[v["file"]].read_bytes()
            self.assertEqual((raw[:5],raw[-4:]),(b"magic",b"last"))
        undo(self.r/"delivery",self.r/"project",self.r/"undo")
        self.assertEqual(open_model(next((self.r/"undo").rglob("multi.wsp.json"))).snapshot(),p.model.snapshot())
        entries[0].update(file=entries[1]["file"])
        file.write_text(json.dumps(body))
        with self.assertRaisesRegex(WorkshopError,"Overlapping"):open_model(file)
