"""Measure stored weight density and energy concentration, including Constant and packed tensors.

Use the per-tensor report to choose interventions, then verify each change and its combinations
on real activations. Zero counts alone cannot establish the effect of removing a weight.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
import argparse, hashlib, math, json
import numpy as np
import onnx
from onnx import AttributeProto as A, numpy_helper as nh

def insist(ok,why):
    if not ok:raise ValueError(why)

def digest(path):
    with open(path,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

@dataclass
class Static:
    key:str
    source:str
    tensor:object
    consumers:list
    siblings:dict
    base:Path
    dims:tuple|None=None
    indirect:tuple|None=None
    def array(self):
        return nh.to_array(self.tensor,base_dir=str(self.base))

def inventory(graph,base,prefix=''):
    """Enumerate unique stored tensors through identity aliases and graph-valued attributes."""
    tensors={}
    readers=defaultdict(list)
    alias={}
    def add(key,mode,tensor,dims=None):
        insist(key and key not in tensors,'empty or repeated tensor '+key)
        tensors[key]=Static(prefix+key,mode,tensor,readers[key],tensors,base,dims)
    for t in graph.initializer:add(t.name,'initializer',t)
    for s in graph.sparse_initializer:add(s.values.name,'sparse',s.values,tuple(s.dims))
    for idx,node in enumerate(graph.node):
        if node.op_type=='Constant' and not node.domain:
            for a in node.attribute:
                if a.type==A.TENSOR:add(node.output[0],'constant',a.t)
                if a.type==A.SPARSE_TENSOR:add(node.output[0],'sparse_constant',a.sparse_tensor.values,tuple(a.sparse_tensor.dims))
        if node.op_type=='Identity' and node.input:
            alias[node.output[0]]=alias.get(node.input[0],node.input[0])
        else:
            for j,s in enumerate(node.input):
                if s:readers[alias.get(s,s)].append((idx,node,j))
        for a in node.attribute:
            if a.type==A.GRAPH:yield from inventory(a.g,base,f'{prefix}{idx}/{a.name}/')
            elif a.type==A.GRAPHS:
                for j,g in enumerate(a.graphs):yield from inventory(g,base,f'{prefix}{idx}/{a.name}/{j}/')
    # Quantized embeddings can be gathered and transposed before their first
    # DequantizeLinear. Only scalar offsets commute with every such operation.
    # An unaccounted branch or graph output makes the interpretation ambiguous.
    exposed={alias.get(o.name,o.name) for o in graph.output}
    def reached(key):
        todo=[key];seen=set();targets=[]
        while todo:
            name=todo.pop()
            if name in seen:continue
            seen.add(name)
            if name in exposed or not readers[name]:return None
            for _,n,j in readers[name]:
                if j!=0 or n.domain not in ('','ai.onnx'):return None
                if n.op_type=='DequantizeLinear':
                    targets.append(n)
                elif n.op_type in ('Gather','Transpose','Reshape','Squeeze','Unsqueeze','Flatten') and len(n.output)==1:
                    todo.append(n.output[0])
                else:return None
        return tuple(targets) or None
    for key,t in tensors.items():
        if t.tensor.data_type in (onnx.TensorProto.INT8,onnx.TensorProto.UINT8) and any(
            j==0 and n.op_type in ('Gather','Transpose','Reshape','Squeeze','Unsqueeze','Flatten')
            for _,n,j in t.consumers):
            t.indirect=reached(key)
        yield t

def attributes(n):
    return {a.name:a.i for a in n.attribute if a.type==A.INT}

def nbit(t):
    return next((n for _,n,i in t.consumers if i==1 and n.op_type=='MatMulNBits'),None)
def nbit_values(t,b):
    """Decode ORT block-packed 4/8-bit codes, excluding last-block padding for each row."""
    node=nbit(t)
    cfg=attributes(node)
    n,k,group,bits=[cfg.get(x)for x in ('N','K','block_size','bits')]
    insist(bits in (4,8) and n and k and group and group%2==0 and b.dtype==np.uint8,'unsupported packed layout')
    count=math.ceil(k/group)
    if bits==8:
        insist(b.size==n*count*group,'packed byte length')
        z=128
        if len(node.input)>3 and node.input[3]:
            key=node.input[3]
            insist(key in t.siblings,'dynamic zero points')
            zero=t.siblings[key].array()
            insist(zero.dtype==np.uint8 and zero.size==n*count,'non-byte zero points')
            z=zero.reshape(n,count,1).astype('i2')
        return (b.reshape(n,count,group).astype('i2')-z).reshape(n,-1)[:,:k]
    insist(b.size==n*count*(group//2),'packed byte length')
    data=b.reshape(n,count,group//2)
    z=8
    if len(node.input)>3 and node.input[3]:
        key=node.input[3]
        insist(key in t.siblings,'dynamic zero points')
        zero=t.siblings[key].array()
        insist(zero.dtype==np.uint8 and zero.size==n*math.ceil(count/2),'non-nibble zero points')
        zp=zero.reshape(n,-1)
        z=np.stack([zp&15,zp>>4],axis=-1).reshape(n,-1)[:,:count,None].astype('i1')
    raw=np.stack([data&15,data>>4],axis=-1).reshape(n,count,group).astype('i1')
    return (raw-z).reshape(n,-1)[:,:k]

def axis_of(t,ndim):
    axes=set()
    if ndim<2:return None
    for _,node,j in t.consumers:
        if node.op_type in ('Conv','ConvInteger') and j==1:axes.add(0)
        if node.op_type=='QLinearConv' and j==3:axes.add(0)
        if node.op_type=='ConvTranspose' and j==1 and attributes(node).get('group',1)==1:axes.add(1)
        if node.op_type in ('MatMul','MatMulInteger') and j==1:axes.add(ndim-1)
        if node.op_type=='Gemm' and j==1:axes.add(0 if attributes(node).get('transB') else 1)
        if node.op_type=='MatMulNBits' and j==1:axes.add(0)
    return axes.pop() if len(axes)==1 else None

def centered(t,a):
    """Return represented quantization codes before scaling, or None when zero is unknown."""
    if nbit(t) is not None:
        values=nbit_values(t,a)
        return values,'q%d_centered'%attributes(nbit(t))['bits']
    if a.dtype not in (np.int8,np.uint8):return a,'value'
    match=None
    consumers=t.consumers if not t.indirect else [(0,n,0)for n in t.indirect]
    for _,n,j in consumers:
        zpos={('MatMulInteger',1):3,('ConvInteger',1):3,('QLinearConv',3):5,
              ('QLinearMatMul',3):5,('DynamicQuantizeLSTM',1):9,('DynamicQuantizeLSTM',2):11,
              ('DequantizeLinear',0):2}.get((n.op_type,j))
        if zpos is None:return a,'stored_only'
        if n.op_type=='DynamicQuantizeLSTM' and (n.domain!='com.microsoft' or a.ndim!=3):return a,'stored_only'
        key=n.input[zpos] if len(n.input)>zpos else ''
        if not key:
            if n.op_type=='DynamicQuantizeLSTM':return a,'stored_only'
            zp=np.array(0,dtype=a.dtype)
        elif key in t.siblings:zp=t.siblings[key].array()
        else:return a,'stored_only'
        if zp.dtype!=a.dtype or not zp.size:return a,'stored_only'
        if n.op_type=='DynamicQuantizeLSTM':
            if zp.shape==(a.shape[0],):zp=zp[:,None,None]
            elif zp.shape==(a.shape[0],a.shape[2]):zp=zp[:,None,:]
            else:return a,'stored_only'
        elif zp.size>1:
            if t.indirect or attributes(n).get('block_size',0):return a,'stored_only'
            axis=(attributes(n).get('axis',1)if n.op_type=='DequantizeLinear' else a.ndim-1 if n.op_type in ('MatMulInteger','QLinearMatMul') else 0)
            if not -a.ndim<=axis<a.ndim or zp.size!=a.shape[axis]:return a,'stored_only'
            shape=[1]*a.ndim;shape[axis]=zp.size;zp=zp.reshape(shape)
        else:zp=zp.reshape(())
        if match is not None and not np.array_equal(match,zp):return a,'stored_only'
        match=zp
    if match is None:return a,'stored_only'
    if not np.any(match):return a,'int8_centered'
    return a.astype('i2')-match.astype('i2'),'int8_centered'

def role(t):
    """Separate offset and scale arrays from weight matrices in depth charts."""
    positions={'MatMulInteger':((),(2,3)),'ConvInteger':((),(2,3)),
     'DynamicQuantizeLSTM':((8,10),(9,11)), 'MatMulNBits':((2,),(3,)),
     'QLinearConv':((1,4,6),(2,5,7)), 'QLinearMatMul':((1,4,6),(2,5,7)),
     'QuantizeLinear':((1,),(2,)), 'DequantizeLinear':((1,),(2,))}
    roles=set()
    for _,n,j in t.consumers:
        scale,offset=positions.get(n.op_type,((),()))
        roles.add('zero_point' if j in offset else 'scale' if j in scale else 'tensor')
    return next(iter(roles)) if len(roles)==1 else 'tensor'

def sample_metrics(a,total=None,axis=None):
    """One pass for exact zeros, energy, nonfinite counts and exact FP16 round trips.
    Participation ratio is normalized by logical parameter count and stays in [0,1].
    """
    total=a.size if total is None else total
    insist(total>=a.size,'bad sparse dimensions')
    x=a.reshape(-1)
    size=1<<19
    ss=qq=peak=0.
    nonzero=bad=rail=0
    exact=a.dtype==np.float32
    for start in range(0,len(x),size):
        part=x[start:start+size]
        if part.dtype in (np.int8,np.uint8):
            limits=np.iinfo(part.dtype);rail+=int(((part==limits.min)|(part==limits.max)).sum())
        v=part.astype('f8')
        valid=np.isfinite(v)
        if not valid.all():
            bad+=int(len(v)-valid.sum());v=v[valid];exact=False
        nonzero+=int(np.count_nonzero(v))
        if v.size==0:continue
        v=np.abs(v)
        m=float(v.max());peak=max(peak,m)
        if exact and (m>65504 or not np.array_equal(v,v.astype('f2').astype('f8'))):exact=False
        with np.errstate(under='ignore',over='ignore'):
            v*=v
            ss+=float(v.sum())
            v*=v
            qq+=float(v.sum())
    dead=None
    if axis is not None and a.ndim>1 and a.size:
        dead=int(np.sum(~np.any(a,axis=tuple(i for i in range(a.ndim)if i!=axis))))
    ok=math.isfinite(ss) and math.isfinite(qq)
    return dict(elements=int(total),active=nonzero,invalid=bad,zero=int(total-nonzero-bad),
                density=nonzero/max(1,total),energy_fraction=(min(1.,(ss/qq)*ss/max(1,total))if qq else 0.) if ok else None,
                rms=math.sqrt(ss/max(1,total)) if ok else None,peak=peak,dead_channels=dead,axis=axis,
                rail=rail if a.dtype in (np.int8,np.uint8) else None,exact_fp16=bool(exact and a.size>0))

def detail(t):
    a=t.array()
    if a.dtype.kind not in 'fui' and a.dtype.name!='bfloat16':return None
    if a.dtype.kind in 'iu' and a.dtype.itemsize>1:return None # shape and index constants
    if a.size==0:return None
    try:
        values,kind=centered(t,a)
    except ValueError as exc:
        return dict(key=t.key,source=t.source,bytes=int(a.nbytes),dtype=a.dtype.name,skipped=str(exc))
    dims=t.dims or values.shape
    axis=None if t.dims else axis_of(t,len(dims))
    props=sample_metrics(values,math.prod(dims),axis)
    if a.dtype in (np.int8,np.uint8) and kind=='int8_centered':
        bounds=np.iinfo(a.dtype);props['rail']=int(((a==bounds.min)|(a==bounds.max)).sum())
    if nbit(t) is not None:props['rail']=None
    # Common INT8 speech encoders compare with +inf. Attention masks use -inf as a
    # Where branch. Keep the exact counts, separate from invalid trainable tensors.
    sentinel=bool(a.size==1 and np.isinf(a).all() and t.consumers and
                  all(n.op_type=='Equal' or (n.op_type=='Where' and j in (1,2))
                      for _,n,j in t.consumers))
    return dict(key=t.key,source=t.source,shape=list(dims),bytes=int(a.nbytes),
                dtype='int4' if kind=='q4_centered'else a.dtype.name,zero_basis=kind,control_inf=sentinel,
                role='control' if sentinel else role(t),indirect_offset=bool(t.indirect and kind=='int8_centered'),
                ops=sorted({f'{i}:{n.op_type}'for i,n,j in t.consumers})[:8],**props)

def summarize(rows):
    by=Counter()
    sources=Counter()
    known=[r for r in rows if 'elements'in r]
    for r in rows:by[r['dtype']]+=r['bytes'];sources[r['source']]+=1
    elements=sum(r['elements'] for r in known)
    nz=sum(r['active']for r in known)
    comparable=[r for r in known if r.get('zero_basis')!='stored_only']
    logical=sum(r['elements'] for r in comparable)
    core=[r for r in known if r.get('role','tensor')=='tensor']
    supported=[r for r in core if r.get('zero_basis')!='stored_only']
    count=sum(r['elements'] for r in supported)
    return dict(tensors=len(rows),bytes_by_dtype=dict(by),tensors_by_source=dict(sources),elements=elements,
                active=nz,invalid=sum(r['invalid']for r in known if not r.get('control_inf')),
                control_inf=sum(r['invalid']for r in known if r.get('control_inf')),density=nz/max(1,elements),
                comparable_elements=logical,logical_density=sum(r['active']for r in comparable)/logical if logical else None,
                skipped=len(rows)-len(known),storage_only=len(known)-len(comparable),
                properties_by_role=dict(Counter(r.get('role','tensor')for r in known)),
                comparable_core=count,unknown_core=sum(r['elements']for r in core)-count,
                core_density=sum(r['active']for r in supported)/count if count else None,
                all_zero=sum(r['zero']==r['elements'] for r in known),bit_exact_fp16_bytes=sum(r['bytes']//2 for r in known if r['exact_fp16']))

def scan(path,*,companion=None,fast_kernel=None):
    path=Path(path)
    info=path.stat()
    rows=[];ops=Counter()
    metadata={}
    if path.suffix.lower() in ('.gguf','.strata'):
        if __package__:
            from . import wsp_binary
        else:
            import wsp_binary
        if path.suffix.lower()=='.gguf':
            rows.extend(wsp_binary.gguf_scan(path,fast_kernel))
        else:
            rows.extend(wsp_binary.strata_scan(path,metadata,companion=companion,fast_kernel=fast_kernel))
    elif path.suffix.lower()=='.onnx':
        m=onnx.load(path,load_external_data=False)
        ops.update(n.op_type for n in m.graph.node)
        for t in inventory(m.graph,path.parent):
            entry=detail(t)
            if entry:rows.append(entry)
    elif path.suffix.lower()=='.safetensors':
        from safetensors import safe_open
        with safe_open(str(path),framework='pt',device='cpu')as f:
            for name in f.keys():
                v=f.get_tensor(name)
                if not v.is_floating_point():continue
                data=v.float().numpy()if str(v.dtype)=='torch.bfloat16'else v.numpy()
                props=sample_metrics(data,axis=0 if v.ndim>=2 else None)
                if v.element_size()!=4:props['exact_fp16']=False
                rows.append(dict(key=name,shape=list(v.shape),bytes=v.element_size()*v.numel(),zero_basis='value',source='safetensors',dtype=str(v.dtype).split('.')[-1],ops=[],**props))
    else:raise ValueError('expected ONNX, safetensors, GGUF, or Strata')
    sha=metadata.pop('sha256',None) or digest(path)
    current=path.stat()
    insist((current.st_size,current.st_mtime_ns,current.st_ino)==(info.st_size,info.st_mtime_ns,info.st_ino),'model changed during scan')
    report=dict(name=path.name,sha256=sha,bytes=path.stat().st_size,totals=summarize(rows),top_ops=ops.most_common(5),rows=rows)
    if metadata:report['metadata']=metadata
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sources',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--summary-only',action='store_true')
    ap.add_argument('--strata-companion',type=Path,help="Base model with the E8P table for a dependent drafter")
    ap.add_argument('--fast-kernel',type=Path,help="Optional trusted library built from wsp_moments.cpp")
    args=ap.parse_args()
    insist(not args.out.exists(),'use a new output')
    results={}
    for i,root in enumerate(args.sources):
        files=[root] if root.is_file()else sorted(p for p in root.rglob('*')if p.is_file()and p.suffix.lower() in ('.onnx','.safetensors','.gguf','.strata'))
        insist(files,'missing source or no models')
        for f in files:
            key=str(i)+'/'+(f.name if root.is_file()else f.relative_to(root).as_posix())
            s=scan(f,companion=args.strata_companion,fast_kernel=args.fast_kernel)
            if args.summary_only:s.pop('rows')
            results[key]=s;t=s['totals']
            print(key,t['tensors'],t['elements'],round(t['density'],6),t['invalid'],t['skipped'],flush=True)
    with args.out.open('x',encoding='utf8',newline='\n')as f:
        json.dump(results,f,allow_nan=False,separators=(',',':'))
if __name__=='__main__':main()
