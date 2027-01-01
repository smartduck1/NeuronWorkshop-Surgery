"""Fixtures for read-only packed scans. Never modify a user model."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
import wsp_binary as binary
from wsp_density import scan

def ggstr(s):
    data=s.encode('utf8')
    return struct.pack('<Q',len(data))+data

def gguf(rows,alignment=32):
    head=bytearray(struct.pack('<4sIQQ',b'GGUF',3,len(rows),2))
    head+=ggstr('general.alignment')+struct.pack('<II',4,alignment)
    head+=ggstr('tokens')+struct.pack('<IIQ',9,8,2)+ggstr('foo')+ggstr('🍵')
    data=bytearray()
    for key,dims,code,b in rows:
        data+=bytes((-len(data))%alignment)
        head+=ggstr(key)+struct.pack('<I',len(dims))+struct.pack('<'+'Q'*len(dims),*dims[::-1])
        head+=struct.pack('<IQ',code,len(data))
        data+=b
    return bytes(head)+bytes((-len(head))%alignment)+bytes(data)

def strata(pos=16,noise=0,zero=False,extra=False,half=True):
    import zstandard as zstd
    trunk=struct.pack('<4f',0.,.25,1.5,-.5)
    record={'name':'layers.0.scale','shape':[4],'dtype':'float32','offset':0,'bytes':16}
    cfg=dict(text_config=dict(num_hidden_layers=1,num_experts=1,hidden_size=16,moe_intermediate_size=16))
    m={'format':'strata-v1.1','trunk_tensors':[record],'config':cfg}
    header=bytearray(4096)
    struct.pack_into('8s',header,0,b'STRATA\0\1')
    struct.pack_into('<H',header,14,6)
    content=zstd.ZstdCompressor().compress(json.dumps(m).encode())
    prefix=struct.pack('<16e',*([0. if zero else .5]*16)) if half else b''
    block=struct.pack('<e4B',1.,0,255,255,0)+bytes([0x35]*128)
    gate=prefix+2*block
    payload=gate+block+bytes(8)
    directory=struct.pack('<HBBHHQIIII',0,4,4,0,0,0,len(payload),len(gate)+noise,0,0)
    if extra:directory+=bytes(32)
    for k,part in enumerate((content,trunk,b'aux',directory,payload,b'')):
        addr=len(header)
        struct.pack_into('<QQ32sIIQ',header,pos+64*k,addr,len(part),hashlib.sha256(part).digest(),k,0,0)
        header.extend(part)
    return bytes(header)

class Files(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir=Path(self.tmp.name)
    def save(self,kind,data):
        f=self.dir/('test.'+kind)
        f.write_bytes(data)
        return f
    def test_header_both_section_positions(self):
        for pos in (16,32):
            raw=strata(pos,extra=True)
            path=self.save('strata',raw)
            s=scan(path)
            self.assertEqual(s['sha256'],hashlib.sha256(raw).hexdigest())
            self.assertEqual(s['metadata']['smoothing_count'],16)
            self.assertEqual(s['metadata']['expert_directory_extra'],32)
            self.assertEqual(s['metadata']['experts'],1)
            self.assertEqual(s['totals']['elements'],772)
            self.assertEqual(s['totals']['active'],387)
            self.assertEqual(s['totals']['invalid'],0)
            self.assertEqual(s['rows'][1]['layer'],0)
            self.assertEqual(s['rows'][1]['dead_channels'],16)
            self.assertEqual(path.read_bytes(),raw)
    def test_bad_envelope_is_not_diagnosed_as_nan_weights(self):
        for pos in (16,32):
            raw=bytearray(strata(pos))
            for i in (0,4096,-102):
                edited=raw.copy()
                edited[i]^=255
                with self.assertRaises(ValueError):scan(self.save('strata',edited))
            wrong=raw.copy()
            struct.pack_into('<Q',wrong,pos+64,4096)
            with self.assertRaisesRegex(ValueError,'overlap'):scan(self.save('strata',wrong))
        for raw in [strata(noise=-1),strata(zero=True),strata(half=False),strata()[:-1]]:
            with self.assertRaises(ValueError):scan(self.save('strata',raw))
    def test_gguf_alignment_and_block_sizes(self):
        q4=struct.pack('<e',2.)+bytes([0x88]*16)
        q8=struct.pack('<e',.5)+bytes([2]*32)
        rows=[('blk.0.a',(2,32),2,q4*2),('blk.0.b',(2,32),8,q8*2),
              ('last',(2,),0,struct.pack('<2f',1.,float('nan')))]
        for alignment in (32,128):
            raw=gguf(rows,alignment)
            s=scan(self.save('gguf',raw))
            self.assertEqual(s['totals']['elements'],130)
            self.assertEqual(s['totals']['active'],65)
            self.assertEqual(s['totals']['invalid'],1)
            self.assertEqual(s['rows'][0]['dead_channels'],2)
            self.assertEqual(s['rows'][1]['rms'],1.)
            self.assertEqual(s['rows'][0]['zero_blocks'],2)
            self.assertEqual(s['rows'][1]['zero_blocks'],0)
            self.assertFalse(s['rows'][2]['exact_fp16'])
            self.assertEqual(s['sha256'],hashlib.sha256(raw).hexdigest())
    def test_bad_gguf(self):
        r=('q',(2,32),2,bytes(36))
        raw=gguf([r])
        for b in (raw[:-1],b'GGUF',gguf([r,r]),gguf([r],30),gguf([('m',(33,),2,bytes(36))]),raw[:24]+b'\xff'*20+raw[44:]):
            with self.assertRaises(ValueError):scan(self.save('gguf',b))
        with self.assertRaisesRegex(ValueError,"overlap"):
            list(binary.checked_layout([binary.Layout('m',(1,),30,8,'F32','test'),
                binary.Layout('q',(3,),36,12,'F32','test')],30,48))
    def test_known_encodings(self):
        def item(typ,raw,shape=(2,2),outer=None):
            t=binary.Layout('q',shape,0,len(raw),typ,'test')
            return binary.decode_tensor(io.BytesIO(raw),t,outer=outer)
        for typ,data in [('F16',struct.pack('<4e',0,0,1.,-1.)),('BF16',struct.pack('<4H',0,0,16256,49024)),
                         ('Q8_ROW',struct.pack('<2f4b',.5,.25,0,0,4,-4))]:
            s=item(typ,data)
            self.assertEqual(s['active'],2)
            self.assertEqual(s['dead_channels'],1)
            self.assertAlmostEqual(s['rms'],.5**.5)
        sf=bytes([0x22]*16+[0,56])
        s=item('SF4',sf,(2,16),.5)
        self.assertEqual(s['active'],16)
        self.assertEqual(s['zero_blocks'],1)
        self.assertEqual(s['peak'],.5)
        self.assertIn('skipped',item('S2_E8P',bytes(70),(1,256)))
        cb=np.ones((256,8),np.uint8)
        raw=struct.pack('<e4B',1.,255,255,255,255)+bytes([0,170]*32)
        x=binary.sk_decode(raw,7,cb)
        self.assertEqual(x.tolist(),[1.,-1.]*128)
    def test_stream_count_with_bad_and_empty_rows(self):
        x=np.array([[0.,-0.],[np.nan,np.inf],[-1.,1.]],'f')
        t=binary.Layout('q',x.shape,0,x.nbytes,'F32','test')
        for stripe in (1,5,700):
            s=binary.stream_metrics(io.BytesIO(x.tobytes()),t,1,4,lambda b,*_:np.frombuffer(b,'f'),stripe=stripe)
            self.assertEqual((s['dead_channels'],s['zero'],s['invalid'],s['active']),(1,2,2,2))
            self.assertAlmostEqual(s['energy_fraction'],1/3)
            json.dumps(s,allow_nan=False)
    @unittest.skipUnless(os.getenv('WSP_TEST_KERNEL'),'optional native kernel not requested')
    def test_kernels_vs_python(self):
        from gguf import GGMLQuantizationType as Q
        fast=binary.load_kernel(os.environ['WSP_TEST_KERNEL'])
        rng=np.random.default_rng(8703)
        def compare(a,b):
            for k in ['active','zero','dead_channels','zero_blocks','invalid','block_size','peak']:self.assertEqual(a[k],b[k],k)
            for k in ['energy_fraction','rms']:np.testing.assert_allclose(a[k],b[k],rtol=2e-9,atol=1e-14)
        for code in (2,3,4,5,6,8,15):
            rows,width=32,1152
            size=(rows*width//256*binary.SK_BYTES[code] if code!=15 else rows*width*9//16)
            raw=rng.bytes(size)
            t=binary.Layout('sample',(rows,width),0,size,binary.SK_NAME[code],'test')
            compare(binary.decode_tensor(io.BytesIO(raw),t,outer=.75),fast(io.BytesIO(raw),t,.75))
        for typ,sz,block in [('Q4_0',18,32),('IQ4_NL',18,32),('Q8_0',34,32),('Q6_K',210,256)]:
            raw=rng.bytes(513*256//block*sz)
            f=self.save('gguf',gguf([('q',(513,256),int(Q[typ]),raw)]))
            a=scan(f)['rows'][0]
            b=scan(f,fast_kernel=os.environ['WSP_TEST_KERNEL'])['rows'][0]
            compare(a,b)
if __name__=='__main__':unittest.main()
