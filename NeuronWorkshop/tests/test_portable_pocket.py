"""Cross-check the zero-install browser/Node engine against the Python disk path."""
from pathlib import Path
import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from workshop_core import Project
from workshop_core.common import hashfile
from workshop_core.delivery import apply_delta, build_delta
from workshop_core.formats import open_model

NODE = shutil.which("node")
CLIENT = Path(__file__).resolve().parents[1] / "clients"


@unittest.skipUnless(NODE, "Optional Node.js client")
class Pocket(unittest.TestCase):
    def setUp(self):
        wd=tempfile.TemporaryDirectory(prefix="portable kit ")
        self.addCleanup(wd.cleanup)
        self.path=Path(wd.name)

    def write(self,name,obj):
        f=self.path/name
        f.write_text(json.dumps(obj,ensure_ascii=False), encoding="utf8")
        return f

    def node(self,*args,fail=False):
        proc=subprocess.run([NODE,str(CLIENT/"pocket.mjs"),*map(str,args)],cwd=self.path,
                            capture_output=True,timeout=50)
        self.assertEqual(proc.returncode!=0,fail,proc.stderr.decode("utf8","replace"))
        if not fail:return json.loads(proc.stdout)
        return proc.stderr.decode("utf8","replace")

    def script(self,text):
        proc=subprocess.run([NODE,"-e",text],cwd=CLIENT,capture_output=True,timeout=50)
        self.assertEqual(proc.returncode,0,proc.stderr.decode("utf8","replace"))
        return proc.stdout

    def test_digest_and_finite_float_bits(self):
        # Includes every finite sign, subnormal, normal, midpoint carry and exponent boundary.
        self.script(r"""
const k=require("./pocket.js"), crypto=require("node:crypto"), assert=require("node:assert/strict");
for(const n of [0,1,7,54,55,56,57,63,64,65,128,257,1048599]){
 const b=Buffer.alloc(n,43);
 assert.equal(k.hex(k.hashBytes(b)),crypto.createHash("sha256").update(b).digest("hex"));
}
for(const t of ["BF16","F16"])for(let n=0;n<65536;n++){
 const raw=Uint8Array.of(n&255,n>>8),val=k.decode(t,raw);
 if(Number.isFinite(val))assert.deepEqual(k.encode(t,val),raw);
 else assert.throws(()=>k.encode(t,val));
}
assert.equal(k.decode("F16",k.encode("F16",1+1/2048)),1);
assert.equal(k.decode("F16",k.encode("F16",1+3/2048)),1+2/1024);
assert.equal(k.decode("F16",k.encode("F16",2**-25)),0);
assert.throws(()=>k.encode("F16",65520));
assert.throws(()=>k.parse('{"x":2,"\\u0078":5}'));
assert.throws(()=>k.parse('{"x":1e309}'));
assert.throws(()=>k.parse('{"x":1,}'));
assert.equal(k.parse('{"__proto__":{"x":2}}').__proto__.x,2);
assert.equal(Object.prototype.x,undefined);
""")

    def test_pocket_to_desktop_branches(self):
        w=self.path/"案例.safetensors"
        bits=np.array([1,0,0,1],dtype="<f4").tobytes()
        metadata={"proj.α":{"shape":[2,2],"dtype":"F32","data_offsets":[0,len(bits)]},
                  "__metadata__":{"name":"plain weights"}}
        hdr=json.dumps(metadata,ensure_ascii=False).encode()
        hdr+=b" "*(-len(hdr)%8)
        w.write_bytes(struct.pack("<Q",len(hdr))+hdr+bits)
        before=hashfile(w)
        self.assertEqual(self.node("inspect",w)["sha256"],before)
        ops=[dict(target="proj.α",index=[0,0],op="scale",value=-2)]
        a=self.write("op1.json",ops)
        self.node("stage",w,a,"a.json")
        self.node("stage",w,a,"b.json","--resume","a.json")
        self.node("stage",w,a,"c.json","--resume","b.json","--head","0")
        row=json.loads((self.path/"c.json").read_bytes())
        self.assertEqual([n["parent"]for n in row["nodes"]],[0,1,0])
        self.assertEqual(row["head"],3)
        spec=self.write("config.json",dict(type="dense",layers=[dict(weight="proj.α")]))
        panel=self.write("panel.json",dict(version=1,repeats=3,batches=[1,8],cases=[
            dict(id="a",input=[1,0],accept=[1]),dict(id="b",input=[1,-1],accept=[0]),
            dict(id="c",input=[1,0],accept=[0,1]),dict(id="d",input=[0,1],accept=[1])]))
        report=self.node("preview",w,"c.json",spec,panel)
        self.assertEqual([r["status"]for r in report["cases"]],["gain","loss","rewrite","retained"])
        self.assertEqual(report["runs"],1)
        self.assertEqual(self.node("preview",w,"c.json",spec,panel,"--head","2")["losses"],0)
        dest=self.path/"export"
        delivery=self.node("bake",w,"c.json",dest)
        self.assertEqual(delivery["status"],"weights-only")
        out=dest/"model"/w.name
        self.assertEqual(hashfile(out),delivery["model"])
        self.assertEqual(open_model(out).read("proj.α")[0,0],-2)
        interim=self.path/"from-node"
        apply_delta(w,dest/"changes.nwd",interim,sha256=delivery["delta"])
        self.assertEqual(interim.read_bytes(),out.read_bytes())
        apply_delta(interim,dest/"changes.nwd",self.path/"undo",sha256=delivery["delta"],reverse=True)
        self.assertEqual(hashfile(self.path/"undo"),before)
        project=Project(w,self.path/"history")
        rev=project.stage(dest/"recipe.json")
        with self.assertRaisesRegex(ValueError,"only to the original"):
            project.stage(dest/"recipe.json",parent=rev)
        project.bake(rev,self.path/"native",weights_only=True)
        self.assertEqual(out.read_bytes(),(self.path/"native"/"model"/w.name).read_bytes())
        # Corrupt an early step, change only the original, and try an existing output directory.
        row["nodes"][0]["edits"][0]["after"]="11111111"
        self.node("bake",w,self.write("bad.json",row),"fail",fail=True)
        self.assertFalse((self.path/"fail").exists())
        self.node("bake",w,"c.json",dest,fail=True)
        self.assertEqual(hashfile(w),before)
        w.write_bytes(w.read_bytes()[:-1]+b"\x00")
        self.node("bake",w,"a.json","wrong",fail=True)
        with self.assertRaisesRegex(ValueError,"Wrong Pocket"):
            Project(w,self.path/"other").stage(dest/"recipe.json")

    def test_npy_and_binary(self):
        for dtype in ("<f2","<f4","<f8"):
            w=self.path/("weights-"+dtype[1:]+".npy")
            x=np.arange(12,dtype=dtype).reshape((3,4))
            np.save(w,x)
            a=self.write("two.json",[dict(target="array",index=[1,2],op="add",value=0.1),
                                     dict(target="array",index=[2,3],op="set",value=3.5)])
            self.node("stage",w,a,w.name+".json")
            dest=self.path/("bake-"+dtype[1:])
            self.node("bake",w,w.name+".json",dest)
            x[1,2]=6.1
            x[2,3]=3.5
            np.testing.assert_array_equal(x,np.load(dest/"model"/w.name))
        raw=self.path/"part.bin"
        raw.write_bytes(b"untouched\x00"+b"\x00\x00\x80\x3f")
        data=dict(format="workshop.binary.v1",tensors=dict(x=dict(file=raw.name,dtype="F32",offset=10,shape=[1])))
        self.node("stage",raw,self.write("op.json",[dict(target="x",index=[0],op="set",value=9)]),
                  "r.json","--map",self.write("map.json",data))
        self.node("bake",raw,"r.json","raw")
        self.assertEqual((self.path/"raw/model/part.bin").read_bytes(),b"untouched\x00"+struct.pack("<f",9))
        data["tensors"]["other"]=dict(data["tensors"]["x"])
        self.node("inspect",raw,"--map",self.write("overlap.json",data),fail=True)
        np.save(self.path/"obj.npy",np.array([{}],dtype=object))
        self.node("inspect","obj.npy",fail=True)

    def test_desktop_to_pocket_with_length_change(self):
        p=self.path
        old=p/"a"
        for name in ("grows","shrinks"):
            x=np.random.default_rng(370).bytes(4*1024**2+431)
            y=x[:2]+bytes(1500)+x[1502:]+b"more\x00\x00"
            if name=="shrinks":x,y=y,x
            old.write_bytes(x)
            other=p/"b"
            other.write_bytes(y)
            patch=p/(name+".nwd")
            pin=build_delta(old,other,patch)["sha256"]
            out=p/name
            self.node("apply",old,patch,pin,out)
            self.assertEqual(hashfile(out),hashlib.sha256(y).hexdigest())
            self.node("apply",out,patch,pin,p/(name+"-back"),"--reverse")
            self.assertEqual((p/(name+"-back")).read_bytes(),x)
            self.node("apply",old,patch,"0"*64,"wrong",fail=True)
            self.node("apply",old,patch,pin,old,fail=True)
            self.assertEqual(old.read_bytes(),x)

    def test_cross_stack_browser_and_desktop(self):
        from workshop_core import partition
        from workshop_core.pocket import import_book
        from workshop_core.studio import Studio
        from wsp_tools.wsp_live_surgery import LiveChain
        app=Studio(self.path/"Notebook test")
        w=app.inputs/"model.npy"
        np.save(w,np.arange(20,dtype="<f8").reshape(4,5))
        j=LiveChain.project(w,self.path/"start")
        train=partition.training_keys([[1,2,3]])
        seen=partition.training_keys([[9,8,5]])
        p=j.stage(dict(edits=[dict(op="add",target="array",value=0.5,slice=[1,0])],exclude=train))
        q=j.stage(dict(edits=[dict(op="scale",target="array",scale=1.5)],validation=seen),parent=p)
        r=j.stage(dict(edits=[dict(op="set",target="array",value=-0.00000002,slice=[3,2])],
                       limits=dict(max_abs=300),label="路線 🎐"),parent=p)
        original=app.inputs/"book.pocket.json"
        d=LiveChain.to_pocket(j,r,original,also=[q])
        self.assertEqual([x["parent"]for x in d["nodes"]],[0,1,1])
        self.assertEqual(d["head"],2)
        ops=[dict(target="array",index=[3,4],op="add",value=2.019e-7)]
        branch=app.inputs/"after.pocket.json"
        self.node("stage",w,self.write("edit.json",ops),branch,"--resume",original,"--head",3)
        result=LiveChain.from_pocket(w,branch,self.path/"native")
        self.assertEqual(result["head"],4)
        h=Project(w,self.path/"native",create=False)
        for head,revision in enumerate(["base",p,r,q]):
            np.testing.assert_array_equal(h.read("array",result["checkpoints"][head]),j.read("array",revision))
        self.assertEqual(partition.reserved(h.ledger,result["revision"]),dict(exclude=train,validation=seen))
        self.assertEqual(partition.reserved(h.ledger,result["checkpoints"][2]),dict(exclude=train,validation=[]))
        imported=app.run(dict(action="create",kind="pocket",project="test",model=w.name,notebook=branch.name))
        back=app.run(dict(action="pocket",project="test",revision=imported["revision"],include_others=True))
        self.assertEqual(len(back["nodes"]),4)
        node=self.node("bake",w,self.write("again.json",back),"to-file")
        h.bake(result["revision"],self.path/"desktop",weights_only=True)
        self.assertEqual(hashfile(self.path/"desktop"/"model"/w.name),node["model"])
        # Re-sign a lying row. A checksum alone must never authorize an incorrect op or parent.
        from workshop_core.pocket import fingerprint
        moved=json.loads(branch.read_bytes())
        del moved["digest"]
        moved["nodes"][-1]["parent"]=0
        moved["digest"]=fingerprint(moved)
        with self.assertRaises(ValueError):import_book(w,moved,self.path/"wrong-parent")
        self.assertFalse((self.path/"wrong-parent").exists())
        for key,value in [("after","00"*8),("before","00"*8),("offset",0),("value",0.6)]:
            changed=json.loads(branch.read_bytes())
            del changed["digest"]
            changed["nodes"][0]["edits"][0][key]=value
            changed["digest"]=fingerprint(changed)
            with self.assertRaises(ValueError):import_book(w,changed,self.path/"bad")
            self.assertFalse((self.path/"bad").exists())

    def test_raw_policies_bf16_and_large_values(self):
        from workshop_core.pocket import export_book,import_book
        w=self.path/"embedding.bin"
        dtype=np.array([1.,0.,1.01,-4.,5.,2.],dtype="<f4")
        w.write_bytes(b"XX"+(dtype.view("<u4")>>16).astype("<u2").tobytes()+b"end")
        name="readout.🙂"
        raw=dict(format="workshop.binary.v1",
                 tensors={name:dict(file=w.name,dtype="BF16",offset=2,shape=[2,3])})
        desc=self.write("raw.wsp.json",raw)
        j=Project(desc,self.path/"origin")
        r=j.stage(dict(edits=[dict(op="set",target=name,value=1e20,slice=[0,2])]))
        export_book(j,r,self.path/"native.json")
        ops=[dict(target=name,index=[0,1],op="set",value=1.00390625001),
             dict(target=name,index=[1,2],op="add",value=2.9)]
        self.node("stage",w,self.write("ops.json",ops),"mobile.json","--resume","native.json")
        a=import_book(desc,self.path/"mobile.json",self.path/"import")
        h=Project(desc,self.path/"import",create=False)
        h.bake(a["revision"],self.path/"local",weights_only=True)
        b=self.node("bake",w,"mobile.json","mobile")
        self.assertEqual(hashfile(self.path/"local/model/embedding.bin"),b["model"])


class PortableBridge(unittest.TestCase):
    def test_offline_no_node_required(self):
        from workshop_core.pocket import export_book,import_book
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            m=p/"base.npy"
            np.save(m,np.ones((1025,500),dtype="<f4"))
            j=Project(m,p/"before")
            rev=j.stage(dict(edits=[dict(op="add",target="array",slice=[1024,499],value=0.5)]))
            book=export_book(j,rev)
            self.assertEqual(book["nodes"][0]["edits"][0]["index"],[1024,499])
            after=import_book(m,book,p/"after")
            self.assertEqual(Project(m,p/"after").read("array",after["revision"])[1024,499],1.5)
            dense=j.stage(dict(edits=[dict(op="scale",target="array",scale=0.5)]))
            with self.assertRaisesRegex(ValueError,"8,192"):
                export_book(j,dense)
            with self.assertRaisesRegex(ValueError,"already exists"):
                import_book(m,book,p/"after")
