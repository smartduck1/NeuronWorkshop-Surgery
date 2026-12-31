"""Independent, no-framework recovery, also for changing topology and unknown storage."""
import tempfile
import unittest
from pathlib import Path
import random

from workshop_core.archive import ArchiveProject,Artifact,verify_archive,undo_archive,_multiset
from workshop_core.evaluation import evaluate,replay_check
from workshop_core.runners import response


class Reader:
    identity="test.private.runtime/v1"
    def __call__(self,path,request):
        data=path.read_bytes()
        return response(request,[dict(id=q["id"],stop="stop",answer=data[q["input"]])for q in request["items"]])


class Structure(unittest.TestCase):
    def setUp(self):
        f=tempfile.TemporaryDirectory()
        self.addCleanup(f.cleanup)
        self.root=Path(f.name)
        self.h=self.root/"history"

    def file(self,path,content):
        p=self.root/path
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(content)
        return p

    def test_three_generations_and_removed_sources(self):
        data=random.Random(13).randbytes(3<<20)
        self.file("v1/params",data)
        self.file("v1/vocabulary",b"old words")
        self.file("v1/empty",b"")
        self.file("v2/updated/layout",data)
        self.file("v2/updated/rename",data)
        self.file("v2/vocabulary",b"old words and 5 new")
        self.file("v3/params",data[:17159]+b"new projector"+data[17159:])
        self.file("v3/notes",b"different file")
        self.file("v3/empty",b"")
        old=[Artifact(self.root/f"v{i}").snapshot()for i in (1,2,3)]
        p=ArchiveProject(self.root/"v1",self.h)
        r=p.stage(self.root/"v2")
        s=p.stage(self.root/"v3",parent=r)
        self.assertEqual(s,p.stage(self.root/"v3",parent=r))
        self.assertEqual(len(p.ledger.list(deep=True)),2)
        self.assertLess(sum(f.stat().st_size for f in (self.h/"blobs").iterdir()),len(data)//2)
        self.assertEqual(p.compare(r,s)["removed"],["updated/layout","updated/rename","vocabulary"])
        self.assertEqual(p.verify(s)["files"],3)
        for version in (2,3):
            (self.root/f"v{version}").rename(self.root/f"unused{version}")
        p=ArchiveProject(self.root/"v1",self.h)
        out=self.root/"finished"
        receipt=p.bake(s,out,weights_only=True)
        self.assertEqual(receipt["snapshot"],old[2])
        (self.root/"v1").rename(self.root/"unused1")
        undo_archive(out,self.h,self.root/"back")
        undo_archive(out,self.h,self.root/"middle",to=r)
        self.assertEqual(Artifact(self.root/"back/model").snapshot(),old[0])
        self.assertEqual(Artifact(self.root/"middle/model").snapshot(),old[1])
        self.assertEqual(verify_archive(out)[0],receipt)

    def test_arbitrary_file_runtime_guards(self):
        a=self.file("a.objdata",bytes([0,1,2,4]))
        b=self.file("b.unnamed",bytes([0,1,3,4,5]))
        bad=self.file("z.abc",bytes([0,1,3,0,1]))
        j=ArchiveProject(a,self.h)
        g=j.stage(b,label="add channel")
        f=j.stage(bad,label="failed update",parent=g)
        panel=dict(batches=[1,2],cases=[dict(id=f"id{i}",input=i,accept=[v])
                      for i,v in enumerate([0,1,3,4])])
        good=evaluate(j,g,panel,Reader())
        fail=evaluate(j,f,panel,Reader())
        self.assertTrue(good["summary"]["eligible"])
        self.assertEqual(fail["summary"]["losses"],["id3"])
        with self.assertRaises(ValueError):j.bake(f,self.root/"blocked",evidence=fail)
        with self.assertRaises(ValueError):j.bake(f,self.root/"wrong",evidence=good)
        j.bake(g,self.root/"model",evidence=good,replay=replay_check(good,Reader()))
        self.assertEqual((self.root/"model/model/b.unnamed").read_bytes(),b.read_bytes())
        undo_archive(self.root/"model",self.h,self.root/"back")
        self.assertEqual((self.root/"back/model/a.objdata").read_bytes(),a.read_bytes())

    def test_unrecorded_changes(self):
        a=self.file("a",b"abcdef")
        b=self.file("b",b"bcdefg")
        j=ArchiveProject(a,self.h)
        r=j.stage(b)
        def change(p):
            (p.parent/"sidecar.txt").write_text("unexpected",encoding="utf8")
            return True
        with self.assertRaisesRegex(ValueError,"modified"):
            j.bake(r,self.root/"edited",weights_only=True,replay=change)
        self.assertFalse((self.root/"edited").exists())
        j.bake(r,self.root/"out",weights_only=True)
        (self.root/"out/model/b").write_bytes(b"bad")
        with self.assertRaises(ValueError):verify_archive(self.root/"out")
        blob=next((self.h/"blobs").iterdir())
        blob.write_bytes(blob.read_bytes()+b"bad")
        with self.assertRaises(ValueError):j.verify(r)
        with self.assertRaises(ValueError):j.bake(r,self.root/"bad",weights_only=True)

    def test_rename_only_and_empty(self):
        a=self.file("a.abc",b"")
        b=self.file("b.xyz",b"")
        j=ArchiveProject(a,self.h)
        r=j.stage(b)
        j.bake(r,self.root/"out",weights_only=True)
        undo_archive(self.root/"out",self.h,self.root/"recover")
        self.assertEqual((self.root/"recover/model/a.abc").stat().st_size,0)
        self.assertFalse(list((self.h/"blobs").iterdir()))
        with self.assertRaises(ValueError):j.stage(a)
        with self.assertRaises(ValueError):j.bake(r,self.root/"out",weights_only=True)

    def test_portable_tree_constraints_and_corrupt_records(self):
        a=self.file("v1/kernel",b"123")
        with self.assertRaises(ValueError):ArchiveProject(a.parent,a.parent/"history")
        journal=ArchiveProject(a.parent,self.h)
        b=self.file("v2/kernel",b"345")
        r=journal.stage(b.parent)
        for name in ("../bad","a:b","CON.cfg","x. ","/bad","a//b","a\\b"):
            obj=journal.ledger.snapshot(r)
            obj["files"][name]=obj["files"].pop("kernel")
            with self.assertRaises(ValueError):_multiset(obj)
        for name in ("Kernel","kernel/f"):
            obj=journal.ledger.snapshot(r)
            obj["files"][name]=obj["files"]["kernel"]
            with self.assertRaises(ValueError):_multiset(obj)
        f=self.h/"revisions"/r/"record.json"
        f.write_bytes(f.read_bytes().replace(b'kernel',b'KERNEL'))
        with self.assertRaises(ValueError):journal.verify(r)
