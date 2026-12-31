"""Independent bitstream checks plus compact Strata fixtures for pairing, editing, baking and rejection."""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
from unittest import TestCase,skipUnless
from unittest.mock import patch

import numpy as np

from workshop_core import open_model,Project
from workshop_core.strata import pair_codebook
from workshop_core.strata_codes import StrataGrid,decode_blocks
from workshop_core.history import undo,verify_bake
from workshop_core.diagnostics import inspect_tensor


def _pack(values,width):
    return sum((int(a)&((1<<width)-1))<<(width*i)for i,a in enumerate(values)).to_bytes(len(values)*width//8,"little")

def _codes(bits,seed=0):
    rng=np.random.default_rng(42+seed)
    low=2 if bits<=3 else 4
    array=rng.integers(0,1<<bits,256)
    length=32*bits
    if bits==8:
        payload=array.astype("u1").tobytes()
        values=array.astype("u1").view("i1").astype("f")
    else:
        payload=_pack(array,low)
        if bits>low:payload+=_pack(array>>low,bits-low)
        values=array.astype("f")-((1<<bits)-1)/2.
    assert len(payload)==length
    coeffs=[255,237,99,3]
    return (struct.pack("<e4B",.03125,*coeffs)+payload,
             values*(np.repeat(np.asarray(coeffs,"f")*np.float32(1./255.),64)*np.float32(.03125)))

def _book(wrong=False):
    a=np.zeros((256,8),dtype="u1")
    a[:]=np.arange(8)+1
    a[0,0]=1+int(wrong)
    a[1,0]=3
    a[2,1]=11
    a[3,1]=12
    return a.tobytes()

def _vector():
    return struct.pack("<e4B",.25,255,255,255,255)+bytes(64)

def _manifest(folder,*,mtp=False,wrong=False,bad_reference=False,no_table=False,bad_id=False,offset=32):
    import zstandard
    s1=bytearray()
    trunk=[]
    def add(key,shape,kind,data):
        trunk.append({"name":key,"shape":shape,"format":kind,"bytes":len(data),"offset":len(s1)})
        s1.extend(data)
    add("shared_expert.down_proj.weight",[16,16],"F32",np.eye(16,dtype="<f4").tobytes())
    add("mlp.gate.weight",[2,16],"F16",np.ones((2,16),dtype="<f2").tobytes())
    add("embedding",[5,7],"Q8_ROW",np.arange(1,6,dtype="<f4").tobytes()+bytes(range(35)))
    if not mtp and not no_table:add("sq.e8p_tables",[256,8],"U8",_book(wrong))
    manifest=dict(format="strata_v1.2" if offset==32 else "strata-v1.1",trunk_tensors=trunk)
    if mtp:manifest.update(shard_role="mtp_drafter_1L",num_experts=2)
    else:manifest.update(config=dict(text_config=dict(num_hidden_layers=1,num_experts=2,hidden_size=16,intermediate_size=16)))
    encoded=zstandard.ZstdCompressor().compress(json.dumps(manifest).encode())
    directory=bytearray()
    experts=bytearray()
    for eid in (1,0):
        start=len(experts)
        if not mtp and eid:
            code=down=15
            experts.extend(struct.pack("<ffff",1.,8.,1.,4.))
            experts.extend(bytes([0x31])*256+bytes([56])*32)
            cut=len(experts)-start
            experts.extend(bytes([0x52])*128+bytes([56])*16)
        else:
            code=7 if mtp else 5
            down=3
            if not mtp:experts.extend(np.ones(16,dtype="<f2").tobytes())
            experts.extend((_vector()if mtp else _codes(5)[0])*2)
            cut=len(experts)-start
            experts.extend(_codes(3)[0])
        experts.extend(b"spare")
        directory.extend(struct.pack("<HBBHHQIIII",1 if bad_id else eid,code,down,0,0,start,len(experts)-start,cut,0,0))
    footer=b""
    if mtp:
        results=np.tile(np.arange(1,9),32).astype("<f2")*.25
        if bad_reference:results[0]+=1
        example=dict(code="S2_E8P",code_id=7,n_elems=256,enc_offset=0,dec_f16_offset=70,enc_bytes=70,sb_bytes=70)
        spec=json.dumps(dict(records=[example])).encode()
        footer=struct.pack("<I",len(spec))+spec+_vector()+results.astype("<f2").tobytes()
    header=bytearray(4096)
    header[:8]=b"STRATA\0\1"
    struct.pack_into("<H",header,14,6)
    for i,raw in enumerate([encoded,s1,b"",directory,experts,footer]):
        struct.pack_into("<QQ32sIIQ",header,offset+64*i,len(header),len(raw),hashlib.sha256(raw).digest(),i,0,0)
        header.extend(raw)
        header.extend(b"pad")
    p=folder/("draft.strata" if mtp else "base.strata")
    p.write_bytes(header)
    return p


class Codec(TestCase):
    def test_independent_bit_packing(self):
        for bits in (2,3,4,5,6,8):
            raw1,expected1=_codes(bits)
            raw2,expected2=_codes(bits,seed=7)
            raw=raw1+raw2
            kind=f"S{bits}_K"
            s=StrataGrid("W",(2,256),kind,"test",0,len(raw))
            target=np.stack((expected1,expected2))
            np.testing.assert_array_equal(s.decode(raw),target)
            self.assertEqual(s.encode(target,raw),raw)
            wanted=target.copy()
            wanted[1,18]*=-1.
            edited=s.encode(wanted,raw,protect=True)
            np.testing.assert_array_equal(s.decode(edited),wanted)
            self.assertEqual(edited[:len(raw1)+6],raw[:len(raw1)+6])
            self.assertEqual(s.encode(target,edited),raw)
        with self.assertRaises(ValueError):decode_blocks(b"x","S5_K")

    def test_vector_coupling(self):
        s=StrataGrid("W",(2,256),"S2_E8P","test",0,140,table=_book())
        raw=_vector()*2
        x=s.decode(raw)
        # The second coordinate can reach 11 and 12 only via coupled code indices.
        x[0,0]=.75
        x[1,4]*=-1.
        x[1,1]=-3
        b=s.encode(x,raw)
        self.assertEqual(b[6],1)
        self.assertEqual(b[76],3)
        np.testing.assert_array_equal(s.decode(b),x)
        self.assertEqual(s.encode(s.decode(raw),b),raw)
        with self.assertRaisesRegex(ValueError,"coupled"):s.round_point([0,0],[0.,1.])


@skipUnless(importlib.util.find_spec("zstandard"),"Needs zstandard")
class StrataFiles(TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d=Path(t.name)

    def test_streamed_sections_scales_and_exact_undo(self):
        for offset in [16,32]:
            folder=self.d/str(offset)
            folder.mkdir()
            source=_manifest(folder,offset=offset)
            original=source.read_bytes()
            j=Project(source,folder/"history")
            e="layers.0.experts."
            items={"embedding":(4,3),e+"0.gate_up":(10,7),e+"1.down":(13,6),e+"1.gate_up":(26,15)}
            self.assertEqual(j.read(e+"1.down")[0,0],.25)
            self.assertEqual(j.read(e+"1.gate_up")[0,1],.1875)
            self.assertEqual(j.read("embedding")[4,3],155)
            ops=[]
            for name,index in items.items():
                v=float(j.read(name)[index])
                s=j.model.slot(name)
                np.testing.assert_array_equal(s.round_point(index,[v,-v]),[v,-v])
                ops.append(dict(op="set",slice=list(index),target=name,value=-v))
            with patch("workshop_core.streaming.ELEMENTS",32):
                rev=j.stage(dict(edits=ops,limits=dict(collateral=0,erased=0,max_rounding=0)))
                for name in items:
                    self.assertEqual(inspect_tensor(j,name,rev,against="base")["changed"],1)
                j.bake(rev,folder/"edited",weights_only=True)
            _,new=verify_bake(folder/"edited")
            self.assertEqual(source.read_bytes(),original)
            self.assertEqual([i for i in range(6)if j.model.rows[i]!=new.rows[i]],[1,4])
            for key,index in items.items():
                self.assertEqual(new.read(key)[index],-j.read(key)[index])
            self.assertTrue(undo(folder/"edited",j.root,folder/"before")["exact_files"])

    def test_paired_export_survives_absent_host(self):
        host=_manifest(self.d)
        draft=_manifest(self.d,mtp=True)
        key="layers.0.experts.1.gate_up"
        self.assertFalse(open_model(draft).slots[key].editable)
        r=pair_codebook(draft,host,self.d/"paired")
        self.assertTrue(r["examples"][0]["match"])
        host.unlink()
        draft.unlink()
        entry=self.d/"paired"/r["entry"]
        j=Project(entry,self.d/"history")
        recipe={"edits":[{"op":"set","slice":[0,0],"target":key,"value":-.75}]}
        rev=j.stage(recipe)
        j.bake(rev,self.d/"edited",weights_only=True)
        _,b=verify_bake(self.d/"edited")
        self.assertEqual(b.read(key)[0,0],-.75)
        self.assertTrue(undo(self.d/"edited",j.root,self.d/"old")["exact_files"])

    def test_reject_unrelated_table_damage_and_duplicates(self):
        for params in (dict(wrong=True),dict(no_table=True),{}):
            p=_manifest(self.d,**params)
            d=_manifest(self.d,mtp=True,bad_reference=not bool(params))
            with self.assertRaises(ValueError):pair_codebook(d,p,self.d/"failed")
            self.assertFalse((self.d/"failed").exists())
        p=_manifest(self.d,bad_id=True)
        with self.assertRaises(ValueError):open_model(p)
        p=_manifest(self.d)
        m=open_model(p)
        for index in [0,1,3,4]:
            raw=bytearray(p.read_bytes())
            raw[m.rows[index][0]+2]^=1
            old=p.read_bytes()
            p.write_bytes(raw)
            with self.assertRaises(ValueError):open_model(p).snapshot()
            p.write_bytes(old)
