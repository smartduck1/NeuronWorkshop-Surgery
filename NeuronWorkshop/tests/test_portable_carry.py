"""Full experiment transfers, including recovery of byte-unstable containers without the host."""
import importlib.util
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np

from workshop_core import Project,ArchiveProject
from workshop_core.carry import carry,check,resume
from workshop_core.common import WorkshopError,hashfile


class Transfers(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d=Path(t.name)
        self.base=self.d/"odd name.npz"
        np.savez_compressed(self.base,array=np.arange(42,dtype="f4"),label=np.array([99]))
        self.h=self.d/"work"
        self.j=Project(self.base,self.h)
        self.v1=self.edit(self.j,"base",10)
        self.v2=self.edit(self.j,self.v1,32)
        self.bad=self.edit(self.j,self.v1,14)
        self.out=self.d/"transfer"
        self.baked=self.d/"baked"

    def edit(self,j,ref,i):
        return j.stage(dict(edits=[dict(op="add",target="array",slice=[i],value=3)]),parent=ref)

    def recover(self,j,rev,*,trusted=False):
        digest=hashfile(j.model.path)
        j.bake(rev,self.baked,weights_only=True)
        carry(j,rev,self.out,baked=self.baked)
        j.model.path.unlink()
        self.assertEqual(check(self.out,trusted=trusted)["revision"],rev)
        restored=resume(self.out,self.d/"edited",trusted=trusted)
        self.assertEqual(hashfile(restored["model"]),digest)
        r=Project(restored["model"],restored["history"],create=False,trusted=trusted)
        self.assertEqual(r.base_id,j.base_id)
        r.verify(rev)
        return r

    def test_container_exact_recovery_and_continue(self):
        r=self.recover(self.j,self.v2)
        self.assertTrue(check(self.out)["repair"])
        next_rev=self.edit(r,self.v2,9)
        self.assertEqual(len(r.ledger.path(next_rev)),3)
        self.assertFalse((r.root/"revisions"/self.bad).exists())
        self.assertFalse((self.out/"history"/"revisions"/next_rev).exists())

    def test_plain_deferred(self):
        carry(self.j,self.v2,self.out)
        self.base.unlink()
        data=resume(self.out,self.d/"fresh")
        p=Project(data["model"],data["history"],create=False)
        self.assertEqual(p.base_id,self.j.base_id)
        self.assertEqual(len(p.ledger.list(deep=True)),2)
        p.bake(self.v2,self.d/"late",weights_only=True)

    def test_modified_and_extra(self):
        carry(self.j,self.v2,self.out)
        f=self.out/"unexpected"
        f.write_bytes(b'x')
        with self.assertRaisesRegex(WorkshopError,"payload"):
            check(self.out)
        f.unlink()
        item=next((self.out/"history").rglob("*.xor"))
        item.write_bytes(b"bad")
        with self.assertRaises(WorkshopError):
            resume(self.out,self.d/"bad")
        self.assertFalse((self.d/"bad").exists())

    def test_reject_wrong_branch(self):
        self.j.bake(self.bad,self.baked,weights_only=True)
        with self.assertRaisesRegex(WorkshopError,"differ"):
            carry(self.j,self.v2,self.out,baked=self.baked)
        self.assertFalse(self.out.exists())

    def test_structural_file_to_folder(self):
        original=self.d/"bare.bin"
        original.write_bytes(b"native")
        p=ArchiveProject(original,self.d/"archive")
        candidate=self.d/"wider"
        candidate.mkdir()
        (candidate/"features.bin").write_bytes(b"features")
        (candidate/"more.bin").write_bytes(b"extra")
        rev=p.stage(candidate)
        p.bake(rev,self.baked,weights_only=True)
        carry(p,rev,self.out,baked=self.baked)
        original.unlink()
        result=resume(self.out,self.d/"resumed")
        fresh=ArchiveProject(result["model"],result["history"],create=False)
        self.assertEqual(fresh.base_id,p.base_id)
        self.assertEqual(fresh.model.path.read_bytes(),b"native")
        fresh.verify(rev)

    def test_custom_layout(self):
        source=self.d/"f.wsp.json"
        weight=self.d/"f.bin"
        weight.write_bytes(np.array([1,2,3],dtype="f4").tobytes())
        source.write_text(json.dumps(dict(format="workshop.binary.v1",tensors=dict(
             array=dict(dtype="F32",file=weight.name,offset=0,shape=[3])))))
        project=Project(source,self.d/"map")
        rev=self.edit(project,"base",1)
        r=self.recover(project,rev)
        self.assertIsNone(check(self.out)["repair"])
        self.assertEqual(set(r.model.files),{source.name,weight.name})

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_torch_no_unsafe_auto_trust(self):
        import torch
        file=self.d/"data.pt"
        torch.save({"array":torch.arange(33,dtype=torch.float32)},file)
        j=Project(file,self.d/"torch",trusted=True)
        rev=self.edit(j,"base",23)
        r=self.recover(j,rev,trusted=True)
        self.assertEqual(r.base_id,j.base_id)
        with self.assertRaisesRegex(WorkshopError,"trust"):
            check(self.out)
