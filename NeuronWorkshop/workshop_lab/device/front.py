"""Search for structurally equivalent, smaller speech frontends. Verify outputs on paired recordings."""
from __future__ import annotations
import math
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as oh
from onnx import numpy_helper as nh
from workshop_lab.device.history import sha

from workshop_core.common import require,as_int,number,inside,is_link
from pathlib import Path


def _downstream(g,out,filters,ts):
    """Reject any path that exposes or mixes bins before the named projection."""
    public={k.name for k in g.output}
    pending=set(out)
    reached=0
    for node in g.node:
        active=[k for k in node.input if k in pending]
        if not active:continue
        if node.op_type=="MatMul" and list(node.input)==[filters,active[0]]:
            reached+=1
            continue
        require(node.domain==""and node.op_type in {"Abs","Sqrt","Add","Mul","Pow","Div","Sub","Identity","Relu"}
            and all(k in pending or k in ts and math.prod(ts[k].dims)==1 for k in node.input),
            "Unverified filter-bank consumer")
        pending.update(node.output)
    require(reached and not public&pending,"Exposed or unused filter bank")
    return pending


def trim(raw,rim,bins=0,fuse=False,*,filters=("cosk","sink"),projection="mel"):
    """Remove zero boundary taps, optionally trim unused edge bins or fuse aligned 1D filters.

    Only VALID unpadded stride-compatible banks without biases are accepted.
    Rerun the actual runtime with compare before shipping a compact graph.
    """
    as_int(rim,"boundary taps")
    as_int(bins,"edge bins")
    require(type(filters)in (list,tuple)and len(set(filters))==len(filters)==2 and
        type(fuse)is bool and projection not in filters,"Choose two distinct bank names and a projection")
    m=onnx.load_model_from_string(raw)
    g=m.graph
    op=next((x.version for x in m.opset_import if not x.domain),0)
    require(op>=11 and not any(t.external_data for t in g.initializer),"Use inline ONNX opset 11 or newer")
    onnx.checker.check_model(m)
    ts={t.name:t for t in g.initializer}
    changed=set(filters)|({projection}if bins else set())
    require(changed<=set(ts)and not changed.intersection(x.name for x in (*g.input,*g.output)),
            "Select private, inline filter constants")
    require(not any(at.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS)
                       for node in g.node for at in node.attribute),"Use a straight-line filter block")
    symbols=set(ts)|{v for n in g.node for v in (*n.input,*n.output)}
    require(not any(x.startswith("trim.")for x in symbols),"Existing trim name")
    conv=[]
    for key in filters:
        refs=[n for n in g.node if key in n.input]
        require(len(refs)==1 and refs[0].op_type=="Conv"and not refs[0].domain and
                len(refs[0].input)==2 and refs[0].input[1]==key,"Expected one no-bias Conv per bank")
        conv.append(refs[0])
    conv.sort(key=lambda n:list(g.node).index(n))
    attrs=[{a.name:oh.get_attribute_value(a) for a in node.attribute}for node in conv]
    a=attrs[0]
    require(a==attrs[1]and a.get("group",1)==1 and a.get("auto_pad",b"NOTSET")in (b"NOTSET",b"VALID")
        and not any(a.get("pads",[]))and a.get("dilations",[1])==[1]and conv[0].input[0]==conv[1].input[0],
        "Expected identical unpadded, non-dilated convolutions")
    ws=[nh.to_array(ts[n.input[1]])for n in conv]
    require(ws[0].ndim==3 and ws[0].shape==ws[1].shape and ws[0].dtype==ws[1].dtype and
            all(v.dtype.kind=="f" and np.isfinite(v).all()for v in ws),"Incompatible filter tensors")
    count,channels,width=ws[0].shape
    require(2*rim<width and 2*bins<count,"Trim exceeds filter dimensions")
    precursor=[]
    name=conv[0].input[0]
    out=[v.output[0]for v in conv]
    if rim:
        for key,x in [("start",rim),("end",-rim),("axis",2)]:
            g.initializer.append(nh.from_array(np.array([x],np.int64),"trim."+key))
        precursor.append(oh.make_node("Slice",[name,"trim.start","trim.end","trim.axis"],["trim.audio"]))
        name="trim.audio"
    if bins:
        mel=nh.to_array(ts[projection])
        require(mel.ndim==2 and mel.shape[1]==count and np.isfinite(mel).all() and
            not (mel[:,:bins].any() or mel[:,count-bins:].any()),"Invalid projection or active edge bin")
        require(sum(projection in n.input for n in g.node)==1,"Shared projection is unsupported")
        pending=_downstream(g,out,projection,ts)
        ts[projection].CopyFrom(nh.from_array(mel[:,bins:-bins].copy(),projection))
        for t in g.value_info:
            if t.name in pending:
                dims=t.type.tensor_type.shape.dim
                require(len(dims)==3,"Expected rank-three bin observations")
                dims[1].dim_value=count-2*bins
    banks=[]
    for node,bank in zip(conv,ws):
        key=node.input[1]
        require(not (bank[:,:,:rim].any()or bank[:,:,width-rim:].any()),"Active boundary taps")
        data=bank[bins:count-bins,:,rim:width-rim].copy()
        banks.append(data)
        node.input[0]=name
        for attr in node.attribute:
            if attr.name=="kernel_shape":attr.ints[0]=data.shape[-1]
        ts[key].CopyFrom(nh.from_array(data,key))
    i=list(g.node).index(conv[0])
    if fuse:
        for key in filters:g.initializer.remove(ts[key])
        g.initializer.append(nh.from_array(np.concatenate(banks),"trim.filters"))
        conv[0].input[1]="trim.filters"
        conv[0].output[0]="trim.bank"
        g.node.remove(conv[1])
        split=oh.make_node("Split",["trim.bank"],out,axis=1,**({"num_outputs":2}if op>=18 else {}))
        g.node.insert(i+1,split)
    for node in precursor:g.node.insert(i,node)
    onnx.checker.check_model(m,full_check=True)
    return m.SerializeToString()


def session(raw, threads):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.enable_cpu_mem_arena = False
    opt.add_session_config_entry('session.intra_op.allow_spinning', '0')
    opt.add_session_config_entry('session.set_denormal_as_zero', '1')
    return ort.InferenceSession(raw, opt, providers=['CPUExecutionProvider'])

def sound(root,limit,*,rate=16000,lengths=(9600,32000,65537,128000,256000)):
    """Read a folder of local audio or FLEURS-style language folders. Never resample silently."""
    import soundfile as sf
    root=Path(root).resolve(strict=True)
    as_int(limit,"recordings per group",1)
    require(lengths and all(as_int(n,"length",1)for n in lengths)and as_int(rate,"rate",1),"Invalid audio policy")
    folders=sorted(p for p in root.iterdir()if not is_link(p)and p.is_dir()and (p/"test.tsv").is_file())
    for folder in folders or [root]:
        def paths():
            if folders:
                for row in inside(folder,"test.tsv").read_text("utf8").splitlines():
                    fields=row.split("\t")
                    require(len(fields)>1,"Missing FLEURS filename")
                    yield inside(folder,"test/"+Path(fields[1]).with_suffix(".flac").as_posix())
            else:
                for p in sorted(root.iterdir()):
                    if p.suffix.lower()in (".wav",".flac",".ogg",".aiff"):yield inside(root,p.name)
        count=0
        for i,p in enumerate(paths()):
            a,hz=sf.read(p,dtype="float32",frames=max(lengths))
            if hz!=rate or a.ndim!=1 or len(a)<min(lengths)or not np.isfinite(a).all():continue
            yield folder.name+"-"+str(i),np.ascontiguousarray(a[:lengths[count%len(lengths)]][None])
            count+=1
            if count==limit:break
        require(count==limit,f"{folder.name} provided {count}/{limit} recordings")


def edge():
    rng = np.random.default_rng(186)
    for n in (321, 479, 480, 511, 512, 513, 9599, 9600, 15999, 16000, 16001, 32000, 64001, 128000, 257999):
        x = rng.normal(0, 0.06, size=(1, n)).astype('f')
        yield (f'noise-{n}', x)
    for name, x in [('zeros', np.zeros(32000)), ('tone', np.sin(np.arange(64000) * 0.19)), ('dc', np.ones(8000)), ('impulse', np.eye(1, 16000, 13)[0])]:
        yield (name, x.reshape(1, -1).astype('f'))

def fp(values):
    return sha(b"".join(z.tobytes()for z in values))


def compare(original,candidate,examples,*,tolerance=0.,threads=1):
    """Replay the same named input maps on both graphs. Count byte differences separately."""
    require(number(tolerance)>=0,"Use nonnegative tolerance")
    a,b=session(original,threads),session(candidate,threads)
    def signature(meta):return [(i.name,i.type)for i in meta]
    require(signature(a.get_inputs())==signature(b.get_inputs()) and
            signature(a.get_outputs())==signature(b.get_outputs()),"Different graph interfaces")
    records=[]
    for key,feed in examples:
        require(type(feed)is dict,"Supply a named input dictionary")
        left,right=a.run(None,feed),b.run(None,feed)
        peak=0.
        exact=True
        for x,y in zip(left,right,strict=True):
            require(x.shape==y.shape and x.dtype==y.dtype and x.size and np.isfinite(x).all() and
                    np.isfinite(y).all(),"Mismatched or invalid outputs")
            peak=max(peak,float(np.max(np.abs(x.astype(float)-y.astype(float)))))
            exact&=x.tobytes()==y.tobytes()
        records.append(dict(id=key,exact=exact,peak=peak))
    require(records and len({e["id"]for e in records})==len(records),"Use distinct comparison keys")
    return dict(records=records,peak=max(e["peak"]for e in records),
        matched=all(e["peak"]<=tolerance for e in records),exact=all(e["exact"]for e in records))


__all__=["trim","session","sound","edge","fp","compare"]
