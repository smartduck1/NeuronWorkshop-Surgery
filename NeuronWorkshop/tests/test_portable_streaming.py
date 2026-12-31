import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import zlib
import json
import numpy as np

from workshop_core import Project,open_model
from workshop_core.history import undo
from workshop_core.model import Model
from workshop_core.common import WorkshopError,hashfile
from workshop_core.streaming import _patch


class Tiled(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.d=Path(f.name)
        self.rng=np.random.default_rng(539)
        self.a=self.rng.normal(size=(1100,513)).astype("f4")
        self.p=self.d/"test.wsp.json"
        (self.d/"block.dat").write_bytes(b"prefix"+self.a.tobytes()+b"suffix")
        self.p.write_text(json.dumps(dict(format="workshop.binary.v1",
                  tensors=dict(tensor=dict(dtype="F32",shape=list(self.a.shape),file="block.dat",offset=6)))))
        self.j=Project(self.p,self.d/"history")
        self.scatter=dict(target="tensor",op="scatter",indices=[[5,7],[610,219],[1099,512]],
                          value=[-4,1,2])

    def test_branches_without_large_reads(self):
        src=hashfile(self.d/"block.dat")
        # Fail if a direct read tries to load the complete tensor anywhere in the cycle.
        with patch.object(Model,"raw",side_effect=AssertionError("Unexpected eager weight read")):
            a=self.j.stage(dict(edits=[self.scatter,dict(target="tensor",op="set",slice=[2,2],value=.125)]))
            self.assertLess(self.j.ledger.payload(a,0).stat().st_size,100)
            b=self.j.stage(dict(edits=[dict(target="tensor",op="scale",slice=[2,2],scale=2)]),parent=a)
            c=self.j.stage(dict(edits=[dict(target="tensor",op="add",slice=[555,111],value=9.)]),parent=a)
            self.assertEqual(self.j.compare("base",a)["tensors"][0]["changed"],4)
            self.assertEqual(self.j.compare(c,b)["tensors"][0]["index"],[555,111])
            self.assertEqual(self.j.verify(b)["revision"],b)
            self.assertEqual(self.j.logical_id(c),self.j.logical_id(c))
            self.j.bake(b,self.d/"baked",weights_only=True)
            info=undo(self.d/"baked",self.j.root,self.d/"back")
            self.assertTrue(info["exact_files"])
        expected=self.a.copy()
        expected[5,7]-=4
        expected[610,219]+=1
        expected[1099,512]+=2
        expected[2,2]=.25
        np.testing.assert_array_equal(open_model(self.d/"baked/model/test.wsp.json").read("tensor"),expected)
        self.assertEqual(hashfile(self.d/"back/model/block.dat"),src)

    def test_native_and_transposed_rank(self):
        a,b=self.rng.normal(size=(3,513)).astype("f4"),self.rng.normal(size=(1100,3)).astype("f4")
        for transposed in (False,True):
            left,right=(a.T,b.T)if transposed else (b,a)
            edits=[dict(target="tensor",op="low_rank",B=left,A=right,alpha=1.5,transpose=transposed),
                   dict(target="tensor",op="clamp",lower=-4.,upper=4.)]
            rev=self.j.stage(dict(edits=edits))
            np.testing.assert_allclose(self.j.read("tensor",rev),np.clip(self.a+.5*(b@a),-4.,4.),
                                       atol=2.e-6,rtol=2.e-6)
            row=self.j.ledger.read(rev)["changes"][0]
            self.assertGreater(self.j.ledger.payload(rev,0).stat().st_size,1<<20)
            self.assertEqual(row["metrics"]["elements"],self.a.size)

    def test_sparse_cancellation_limits(self):
        no=dict(self.scatter,scale=0.)
        with self.assertRaisesRegex(WorkshopError,"No numerical"):
            self.j.stage(dict(edits=[no]))
        with self.assertRaisesRegex(WorkshopError,"Exceeded"):
            self.j.stage(dict(edits=[self.scatter],limits={"changed":2}))
        for field in [{"indices":[[0,0]]*3},{"mode":"replace"},{"typo":True},
                      {"value":[4,5]},{"indices":[[2,1],[3,1],[-1,0]]}]:
            with self.assertRaises(WorkshopError):
                self.j.stage(dict(edits=[self.scatter|field]))
        self.assertFalse(self.j.ledger.list())

    def test_sparse_bounds(self):
        from workshop_core.streaming import _SPAN,_SPARSE
        f=self.d/"tiny.xor"
        def decode(raw):
            f.write_bytes(_SPARSE+raw)
            return b"".join(_patch(f,dict(bytes=18,xor=hashfile(f)),4))
        ok=_SPAN.pack(2,8)+b"Position"
        self.assertEqual(decode(ok),b"\0\0Position"+b"\0"*8)
        for buf in (b"",ok+b"!",ok[:-1],ok+_SPAN.pack(9,3)+b"bad",_SPAN.pack(15,4)+b"test",
                    _SPAN.pack(0,0),_SPAN.pack(6,2**31)):
            with self.assertRaises(WorkshopError):
                decode(buf)

    def test_compressed_stream_boundaries(self):
        f=self.d/"input.xor"
        data=self.rng.bytes(196613)
        raw=zlib.compress(data)
        def decode(buf,n):
            f.write_bytes(buf)
            return b"".join(_patch(f,dict(bytes=n,xor=hashfile(f)),65536))
        self.assertEqual(decode(raw,len(data)),data)
        for buf,n in [(raw[:-2],len(data)),(raw+b"!",len(data)),(raw,len(data)-1),(raw,len(data)+1),
                      (zlib.compress(b"x"*(10<<20)),10)]:
            with self.assertRaises(WorkshopError):
                decode(buf,n)

    def test_multi_axis_and_mismatched_sources(self):
        a=self.a.reshape(11,100,513)
        data=json.loads(self.p.read_bytes())
        data["tensors"]["tensor"]["shape"]=list(a.shape)
        self.p.write_text(json.dumps(data))
        new=Project(self.p,self.d/"3D")
        rev=new.stage(dict(edits=[dict(target="tensor",op="scatter",indices=[[9,6,99]],value=[.25])]))
        self.assertEqual(new.compare("base",rev)["tensors"][0]["index"],[9,6,99])
        with self.assertRaises(WorkshopError):
            self.j.verify_base()
