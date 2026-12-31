"""Install and reverse real file changes without requiring a model loader on the target."""
import hashlib,os,struct,tempfile,unittest,shutil,subprocess
from pathlib import Path

import numpy as np

from workshop_core import ArchiveProject,Project
from workshop_core.delivery import apply_delta,build_delta,install,preview_delta,seal
from workshop_core.common import hashfile,load


class Delivery(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="test portable paths ")
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
    def test_roundtrip(self):
        p=self.path
        rng=np.random.default_rng(131)
        for i,(size,length) in enumerate([(0,0),(0,10),(3,12),(16,1),(5,5),(1148576,1048580),(1572882,1572882)]):
            a=rng.bytes(size)
            b=bytearray(a[:length].ljust(length,b"\x00"))
            if len(b):
                b[-1]^=123
                b[0]^=17
            if length>100:
                b[2:15000]=rng.bytes(14998)
                b[-65534]^=4
            if i==4:b[:]=a
            left,right=p/f"a{i}",p/f"b{i}"
            left.write_bytes(a)
            right.write_bytes(b)
            patch=p/f"{i}.nwd"
            info=build_delta(left,right,patch)
            self.assertEqual(info["sha256"],hashfile(patch))
            out=p/f"{i} delivered"
            self.assertEqual(apply_delta(left,patch,out,sha256=info["sha256"])["result"],hashfile(right))
            self.assertEqual(out.read_bytes(),b)
            self.assertEqual(apply_delta(out,patch,p/f"{i} back",reverse=True)["result"],hashfile(left))
            if length:
                specs=[(length-1,1),(0,length),(max(0,length-2),min(length,2)),(0,1)]
                result,data=preview_delta(left,patch,specs)
                self.assertEqual(data,[b[s:s+n]for s,n in specs])
                self.assertEqual(result["result"],info["after"])
    def test_tamper(self):
        p=self.path
        a,b,patch,out=[p/name for name in ("a","b","file.nwd","out")]
        a.write_bytes(b"X"*5000)
        b.write_bytes(b"1"*5001)
        build_delta(a,b,patch)
        raw=patch.read_bytes()
        def sign(blob):
            return blob[:-32]+hashlib.sha256(blob[:-32]).digest()
        for blob in [raw[:50],raw[:-1],raw+b"more",raw[:50]+b"x"+raw[51:],
                     sign(raw[:128]+struct.pack(">QI",9000,3)+raw[140:]),
                     sign(raw[:136]+struct.pack(">I",0)+raw[140:]),
                     sign(raw[:128]+raw[-32:])]:
            patch.write_bytes(blob)
            with self.assertRaises(ValueError):apply_delta(a,patch,out)
            self.assertFalse(out.exists())
        patch.write_bytes(raw)
        with self.assertRaisesRegex(ValueError,"digest"):apply_delta(a,patch,out,sha256="0"*64)
        a.write_bytes(b"Z"*5000)
        with self.assertRaisesRegex(ValueError,"starting"):apply_delta(a,patch,out)
        self.assertFalse(out.exists())
        with self.assertRaises(ValueError):apply_delta(a,patch,a)
        with self.assertRaises(ValueError):apply_delta(b,patch,out)
    def test_cross_file_set_and_deletion(self):
        p=self.path
        for v in ("l","r"):
            base=p/v
            (base/"模型").mkdir(parents=True)
            (base/"模型"/"a.bin").write_bytes(os.urandom(777))
            (base/"unchanged").write_text("keep")
        (p/"l"/"x").write_text("gone")
        (p/"r"/"new").write_bytes(bytes(399))
        (p/"r"/"empty").touch()
        j=ArchiveProject(p/"l",p/"history")
        revision=j.stage(p/"r")
        j.bake(revision,p/"export",weights_only=True)
        info=seal(j,revision,p/"export",p/"delivery")
        self.assertEqual(info["changed"],4)
        shutil.rmtree(p/"history")
        shutil.rmtree(p/"export")
        with self.assertRaises(ValueError):
            install(p/"l",p/"delivery",p/"bad",sha256="1"*64)
        install(p/"l",p/"delivery",p/"dest",sha256=info["sha256"])
        install(p/"dest",p/"delivery",p/"undo",sha256=info["sha256"],reverse=True)
        def files(d):return {f.relative_to(d):f.read_bytes()for f in d.rglob("*")if f.is_file()}
        self.assertEqual(files(p/"dest"),files(p/"r"))
        self.assertEqual(files(p/"undo"),files(p/"l"))
        (p/"l"/"unchanged").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            install(p/"l",p/"delivery",p/"bad",sha256=info["sha256"])
        self.assertFalse((p/"bad").exists())
    def test_tensors(self):
        p=self.path
        np.save(p/"plain.npy",np.ones((512,1024),np.float32))
        j=Project(p/"plain.npy",p/"changes")
        rev=j.stage(dict(edits=[dict(target=next(iter(j.model.slots)),op="add",slice=[256,3],value=4)]))
        j.bake(rev,p/"weights",weights_only=True)
        info=seal(j,rev,p/"weights",p/"update")
        self.assertLess(info["bytes"],200)
        self.assertEqual(info["revision"],rev)
        row=load(p/"update"/"delivery.json")["files"][0]
        apply_delta(p/"plain.npy",p/"update"/row["patch"],p/"updated.npy",sha256=row["sha256"])
        self.assertEqual(np.load(p/"updated.npy")[256,3],5)
        result=install(p/"updated.npy",p/"update",p/"prior",reverse=True,sha256=info["sha256"])
        self.assertEqual(hashfile(p/"prior"/result["entry"]),hashfile(p/"plain.npy"))


CLIENTS=Path(__file__).resolve().parents[1]/"clients"


class IndependentClients(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(prefix="native deployment ")
        self.addCleanup(temp.cleanup)
        self.path=Path(temp.name)
    def check_client(self,cmd):
        root=self.path
        a,b,patch,fresh,back,fail=[root/n for n in ("source.bin","dest.bin","actual.nwd","new data.bin","back.bin","failure.bin")]
        left=bytearray(os.urandom(1_188_004))
        right=left.copy()
        right[1]^=3
        right[180000]^=231
        right[960777:1050001]=bytes(1050001-960777)
        right.extend(bytes(2_099_900))
        right[-1]=77
        a.write_bytes(left)
        b.write_bytes(right)
        tag=build_delta(a,b,patch)["sha256"]
        def test(direction,src,dest,pin=tag,ok=True):
            result=subprocess.run([*cmd,direction,src,patch,dest,pin],capture_output=True,cwd=root,
                                  timeout=180,stdin=subprocess.DEVNULL)
            self.assertEqual(result.returncode==0,ok,result.stderr[-512:])
        test("apply",a,fresh)
        self.assertEqual(hashfile(fresh),hashfile(b))
        test("reverse",fresh,back)
        self.assertEqual(hashfile(a),hashfile(back))
        test("reverse",fresh,back,ok=False)
        self.assertEqual(hashfile(a),hashfile(back))
        test("apply",a,fail,"1"*64,False)
        self.assertFalse(fail.exists())
        left[3]^=1
        a.write_bytes(left)
        test("apply",a,fail,ok=False)
        self.assertFalse(fail.exists())

    @unittest.skipUnless(shutil.which("node"),"Optional Node client")
    def test_node(self):
        self.check_client([shutil.which("node"),CLIENTS/"delta.mjs"])
    @unittest.skipUnless(shutil.which("java")and shutil.which("javac"),"Optional JDK client")
    def test_java(self):
        cmd=[shutil.which("javac"),"--release","11","-d",self.path,CLIENTS/"WorkshopDelta.java"]
        subprocess.run(cmd,timeout=120,check=True,stdin=subprocess.DEVNULL,cwd=self.path)
        self.check_client([shutil.which("java"),"-cp",self.path,"WorkshopDelta"])
    @unittest.skipUnless(os.environ.get("WORKSHOP_TEST_DELTA_CLIENT"),"Optional native client")
    def test_compiled(self):
        self.check_client([os.environ["WORKSHOP_TEST_DELTA_CLIENT"]])
