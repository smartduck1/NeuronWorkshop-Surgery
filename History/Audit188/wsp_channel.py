"""Paired channel interventions for an ONNX classifier with a linear head.

Calibration searches single edits and interactions. A separately bound challenge
checks the shortlisted models with real ONNX Runtime calls. No file is promoted.
The final result includes every single-channel ablation, activation density across
the trunk, per-case wins/losses, and an append-only replayable branch history.
"""
from pathlib import Path
import sys, argparse, copy, time, math
from collections import Counter
import numpy as np
import onnx
from onnx import helper as oh, numpy_helper as nh, TensorProto as T
from vision_inputs import check,digest,sha,read,write,session

def history_type():
    if (Path(__file__).parent.parent/'lab187_sweep/wsp_history.py').is_file():
        sys.path.insert(0,str(Path(__file__).parent.parent/'lab187_sweep'))
    from wsp_history import History
    return History

def data(folder,split):
    spec=read(folder/(split+'.json'));path=folder/(split+'.npz')
    check(digest(path)==spec['sha'],'sample artifact drift')
    seen=set()
    for prior in ('train','select','challenge'):
        if prior==split:break
        seen.update(x[2]for x in read(folder/(prior+'.json'))['examples'])
    keep=[j for j,r in enumerate(spec['examples'])if r[2]not in seen]
    with np.load(path,allow_pickle=False)as f:
        x=f['pixels'][keep].astype('f')[:,None,:,:]/30
        y=f['y'][keep].astype(np.int64)
    ids=[f"{split}-{j:05d}" for j in keep]
    meta=[spec['examples'][j]for j in keep]
    check(len(ids)==len(y)>0 and x.shape==(len(y),1,24,192) and np.isfinite(x).all(),'unexpected input')
    return x,y,ids,meta

def raw_parameters(model):
    g=model.graph
    check(len(g.node)>0 and len(g.output)==1 and not g.sparse_initializer and
          not model.training_info and not model.functions,'need one dense inference graph and one output')
    check(all(not t.external_data and t.data_location!=T.EXTERNAL for t in g.initializer),
          'require self-contained weights')
    # An If/Loop/Scan body may capture a parameter by name. Reject subgraphs
    # when we cannot prove a head parameter is private to its one consumer.
    check(not any(a.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS)
                  for n in g.node for a in n.attribute),'nested graph can capture the edited weight')
    node=g.node[-1]
    check(node.op_type=='Gemm'and node.domain in ('','ai.onnx')and len(node.output)==1 and
          node.output[0]==g.output[0].name and len(node.input)==3 and len(set(node.input))==3,
          'need a single Gemm classifier output')
    a={x.name:oh.get_attribute_value(x)for x in node.attribute}
    check(len(a)==len(node.attribute) and a.get('transB',0)==1 and not a.get('transA',0)and
          a.get('alpha',1)==1 and a.get('beta',1)==1,'unsupported head transform')
    weights={v.name:v for v in g.initializer}
    check(len(weights)==len(g.initializer),'duplicate initializers')
    for name in node.input[1:]:
        check(name in weights and all(i.name!=name for i in g.input) and
              sum(list(n.input).count(name)for n in g.node)==1 and not any(name in n.output for n in g.node),
              'head is missing, shared or externally mutable')
    w,b=(nh.to_array(weights[k]) for k in node.input[1:])
    check(w.dtype==b.dtype==np.float32 and w.ndim==2 and w.shape[0]==b.size>1 and w.shape[1]>0 and b.ndim==1,'need FP32 class x channel and bias')
    check(np.isfinite(w).all() and np.isfinite(b).all(),'non-finite head')
    return w,b

def _scale(s):
    return isinstance(s,(int,float,np.integer,np.floating))and not isinstance(s,(bool,np.bool_))and 0<=s<=2

def _rescale(x,s):
    check(_scale(s),'multiplier must be a finite number in [0,2]')
    with np.errstate(over='ignore',invalid='ignore'):
        out=x*np.float32(s)
    check(np.isfinite(out).all(),'scaled weights exceed FP32')
    return out

def modify(raw,edits):
    model=onnx.load_model_from_string(raw)
    w,_=raw_parameters(model)
    w=w.copy();used=set()
    for c,scale in edits:
        check(type(c)is int and 0<=c<w.shape[1] and c not in used,'invalid or duplicate channel')
        w[:,c]=_rescale(w[:,c],scale);used.add(c)
    name=model.graph.node[-1].input[1]
    next(t for t in model.graph.initializer if t.name==name).CopyFrom(nh.from_array(w,name))
    onnx.checker.check_model(model,full_check=True)
    return model.SerializeToString()

def inference(raw,x,threads):
    net=session(raw,threads)
    return np.concatenate([net.run(None,{net.get_inputs()[0].name:x[i:i+96]})[0]for i in range(0,len(x),96)])

def probe(raw,x,threads):
    model=onnx.load_model_from_string(raw)
    w,b=raw_parameters(model)
    feature=model.graph.node[-1].input[0]
    conv=[node for node in model.graph.node if node.op_type=='Conv']
    sources={n.output[0]:n for n in model.graph.node if n.op_type=='Relu'}
    weights={t.name:t for t in model.graph.initializer}
    names=[];summary={}
    for name in sources:
        source=next((n for n in conv if n.output[0]==sources[name].input[0]),None)
        if source is None:continue
        weights_name=source.input[1]
        filters=nh.to_array(weights[weights_name])
        axes=tuple(range(1,filters.ndim))
        c=filters.shape[0]
        names.append(name)
        summary[name]=dict(name=name,weight=weights_name,channels=c,total=0,n=0,weight_density=np.count_nonzero(filters,axis=axes)/math.prod(filters.shape[1:]),
            size=np.sqrt((filters.astype('d')**2).sum(axis=axes)),count=np.zeros(c,dtype=np.int64),fires=np.zeros(c,dtype=np.int64),
            ss=np.zeros(c,'d'),peak=np.zeros(c,'f'))
    model.graph.output.extend([oh.make_tensor_value_info(feature,T.FLOAT,[None,w.shape[1]])]+
        [oh.make_tensor_value_info(name,T.FLOAT,[None,summary[name]['channels'],None,None]) for name in names])
    net=session(model.SerializeToString(),threads)
    logits=[];features=[]
    for j in range(0,len(x),64):
        z,f,*stages=net.run(None,{net.get_inputs()[0].name:x[j:j+64]})
        logits.append(z);features.append(f)
        for name,a in zip(names,stages,strict=True):
            check(np.isfinite(a).all()and a.ndim==4,'invalid activation')
            v=summary[name]
            v['n']+=len(a)
            v['total']+=a.size//a.shape[1]
            v['count']+=np.count_nonzero(a,axis=(0,2,3))
            v['fires']+=np.count_nonzero(np.any(a,axis=(2,3)),axis=0)
            v['ss']+=np.einsum('nchw,nchw->c',a,a,dtype=np.float64)
            v['peak']=np.maximum(v['peak'],np.max(a,axis=(0,2,3)))
    layers=[]
    for q in summary.values():
        layers.append(dict(name=q['name'],weight=q['weight'],channels=q['channels'],positions=q['total'],
                     density=float(q['count'].sum()/(q['total']*q['channels'])),
                     dead=int(np.count_nonzero(q['count']==0)),units=[
            dict(index=k,weight_density=float(q['weight_density'][k]),weight_l2=float(q['size'][k]),
                 nonzero=float(q['count'][k]/q['total']),fired=float(q['fires'][k]/q['n']),
                 rms=math.sqrt(float(q['ss'][k])/q['total']),peak=float(q['peak'][k]))for k in range(q['channels'])]))
    z=np.concatenate(logits);f=np.concatenate(features)
    check(np.allclose(z,f@w.T+b,rtol=2e-5,atol=2e-5),'nonlinear head or incompatible readout')
    check(np.isfinite(z).all(),'non-finite scores')
    return z,f,w,b,layers

def paired(old,new,y,ids,meta,labels):
    old,new,y=map(np.asarray,(old,new,y))
    check(len(ids)==len(set(ids))==len(meta)>0 and len(labels)>1 and
          all(a.shape==(len(ids),) and a.dtype.kind in 'iu' and ((0<=a)&(a<len(labels))).all()
              for a in (old,new,y)), 'unpaired, incomplete or invalid comparison')
    fixed=(old!=y)&(new==y)
    lost=(old==y)&(new!=y)
    changed=(old!=new)
    def items(mask):return [ids[i]for i in np.flatnonzero(mask)]
    def subgroup(mask):
        return dict(classes=dict(Counter(labels[y[i]]for i in np.flatnonzero(mask))),
                    languages=dict(Counter(meta[i][0]for i in np.flatnonzero(mask))))
    return dict(n=len(y),before=int((old==y).sum()),after=int((new==y).sum()),fixed=items(fixed),lost=items(lost),
                 changed_wrong=items(changed&~(fixed|lost)),improves=subgroup(fixed),regresses=subgroup(lost))

def search(z,f,w,y,scales=(0.,.75,1.25,2.),batch=24,*,working_mib=128):
    """Screen every single and distinct pair in FP64 around observed logits.

    Cast edits to their stored FP32 coefficients first. A per-example margin
    bound includes both the spread of the edit and loss of significance when
    all logits receive an extremely large common shift. The returned counts
    describe the fixed-feature proxy. Validate the shortlist in the runtime.
    """
    z,f,w,y=map(np.asarray,(z,f,w,y))
    check(w.ndim==2 and y.ndim==1 and y.size>0 and y.dtype.kind in 'iu'and
          z.shape==(len(y),len(w)) and f.shape==(len(y),w.shape[1]),'bad probe shapes')
    check(len(w)>1 and 0<w.shape[1]<=512 and type(batch)is int and batch>0 and
          type(working_mib)is int and working_mib>=1,'bad dimensions or working budget')
    check(all(a.dtype.kind in 'fiu' and np.isfinite(a).all()for a in (z,f,w)) and np.all((0<=y)&(y<len(w))),'invalid score or class')
    scales=tuple(scales)
    check(all(_scale(s)and s!=1 for s in scales)and len(set(map(np.float32,scales)))==len(scales)>0
          and all(np.float32(s)!=1 for s in scales),'invalid or redundant multipliers')
    with np.errstate(over='ignore'):w=w.astype('f',copy=False)
    check(np.isfinite(w).all(),'weights must fit FP32')
    edits=[(i,s)for i in range(w.shape[1])for s in scales]
    z=z.astype('d',copy=False);f=f.astype('d',copy=False)
    old=z.argmax(1)
    changes=np.stack([_rescale(w,s).astype('d')-w for s in scales])
    # Maximum over requested scales for each channel. The two largest
    # channel contributions are a bound for any non-conflicting pair.
    def worst(sizes):
        a=np.abs(f)*sizes[None,:]
        return np.partition(a,max(0,a.shape[1]-2),axis=1)[:,-2:].sum(1)
    with np.errstate(over='ignore',invalid='ignore'):
        radius=worst(np.ptp(changes,axis=1).max(axis=0))
        amplitude=worst(np.abs(changes).max(axis=(0,1)))+np.abs(z).max(1)
        gap=np.partition(z,-2,axis=1)[:,-2:]
        margin=gap[:,1]-gap[:,0]
        limit=radius+np.maximum(1.,amplitude)*(32*np.finfo('d').eps)
    check(np.isfinite(limit).all() and np.isfinite(margin).all(),'logit precision exhausted')
    keep=np.flatnonzero(margin<=limit)
    width=len(scales)
    size=len(edits)
    batch=min(batch,size)
    # Row striping bounds the dominant 3-D temporary on wider heads.
    # The output pair list is still quadratic and checked before allocation.
    ne=w.shape[1]*(w.shape[1]-1)//2*width**2
    check(ne<=5_000_000 and size<=8192,'too many result pairs, reduce the number of scales')
    singles=np.zeros((size,3),np.int64)
    pairs=np.zeros((ne,3),np.int64)
    by_edit=changes.transpose(2,0,1).reshape(size,len(w))
    stripe=max(1,(working_mib<<20)//(8*len(w)*(size+batch*2+4)))
    indices=np.arange(size)//width
    for lo in range(0,len(keep),stripe):
        use=keep[lo:lo+stripe]
        base=z[use];truth=y[use];before=old[use]
        step=f[use].T[indices,:,None]*by_edit[:,None,:]
        ok=before==truth
        def counts(pred):
            correct=pred==truth
            return np.stack([np.count_nonzero(correct&~ok,axis=1),np.count_nonzero(~correct&ok,axis=1),
                            np.count_nonzero(pred!=before,axis=1)],1)
        for i in range(0,size,batch):
            singles[i:i+batch]+=counts((base[None,:,:]+step[i:i+batch]).argmax(2))
        p=0
        for i,(chan,_)in enumerate(edits):
            left=base+step[i]
            for j in range((chan+1)*width,size,batch):
                target=step[j:j+batch]
                pairs[p:p+len(target)]+=counts((left[None,:,:]+target).argmax(2))
                p+=len(target)
        check(p==ne,'misaligned pair scores')
    result=[(i,*map(int,row))for i,row in enumerate(singles)]
    both=[];p=0
    for i,(chan,_)in enumerate(edits):
        for j in range((chan+1)*width,size):
            both.append((i,j,*map(int,pairs[p])));p+=1
    return edits,result,both,len(keep)

def shortlist(edits,single,pairs):
    check(pairs,'need multiple channels')
    def objective(r):
        a,b,u,v,c=r
        return (u-6*v,u-v,-v,-c,-abs(edits[a][1]-1)-abs(edits[b][1]-1),-a,-b)
    best=max(pairs,key=objective)
    net=max(pairs,key=lambda r:(r[2]-r[3],-r[3],-r[4]))
    conflict=max(pairs,key=lambda r:(r[2]-r[3]-(single[r[0]][1]-single[r[0]][2]+single[r[1]][1]-single[r[1]][2]),*objective(r)))
    # Can a second intervention rescue behavior lost by a tempting first one?
    repair=max(pairs,key=lambda r:(int(r[3]==0 and r[2]>0),min(1,max(single[r[0]][2],single[r[1]][2])),*objective(r)))
    choices={}
    for name,c in (('guarded',best),('net',net),('interaction',conflict),('repair',repair)):
        a,b,u,v,ch=c
        if (a,b)not in choices.values():choices[name]=(a,b)
    return choices

def evaluate(model,bank,out,threads=2):
    out.mkdir(exist_ok=False)
    h=history_type()(out/'vault')
    labels=read(bank/'plan.json')['classes']
    check(digest(model/'line.onnx')==read(model/'lock.json')['model'],'reader drift')
    raw=(model/'line.onnx').read_bytes()
    source=sha(raw)
    start=time.monotonic()
    x,y,ids,meta=data(bank,'select')
    z,f,w,b,layers=probe(raw,x,threads)
    check(len(labels)==len(w),'wrong classes')
    check(np.array_equal(z.argmax(1),inference(raw,x,threads).argmax(1)),'observing changed decisions')
    print('Calibration',len(y),'channels',w.shape[1],round(time.monotonic()-start,2),flush=True)
    edits,single,pairs,kept=search(z,f,w,y)
    chosen=shortlist(edits,single,pairs)
    safe=sum(int(u>0 and v==0)for i,j,u,v,ch in pairs)
    rescue=sum(int(u>0 and v==0 and max(single[i][2],single[j][2])>0)for i,j,u,v,ch in pairs)
    write(out/'density.json',layers)
    write(out/'search.json',dict(multipliers=edits,columns=['first','second','fixed','lost','changed'],singles=single,pairs=pairs))
    plan=dict(source=source,script=digest(__file__),calibration=digest(bank/'select.json'),challenge=digest(bank/'challenge.json'),
              selected=chosen,analysed=kept,rows=len(y),edits=len(single),pairs=len(pairs),no_loss_gains=safe,paired_rescues=rescue,
              search=digest(out/'search.json'),density=digest(out/'density.json'),policy='Frozen before opening challenge. Any loss blocks adoption.')
    write(out/'lock.json',plan)
    print('Search locked',len(pairs),safe,rescue,chosen,round(time.monotonic()-start,2),flush=True)
    models={'base':raw}
    h.save('base',raw,'Frozen script classifier before intervention',params={'sha':source},share=True)
    indices=sorted({i for a in chosen.values()for i in a})
    for i in indices:
        name='edit-'+str(i)
        models[name]=modify(raw,[edits[i]])
        h.save(name,models[name],'One channel multiplier',['base'],params={'edit':edits[i]},share=True)
    for tag,(i,j) in chosen.items():
        models[tag]=modify(raw,[edits[i],edits[j]])
        h.save(tag,models[tag],'Joint intervention',['edit-'+str(i),'edit-'+str(j)],params={'edits':[edits[i],edits[j]]},share=True)
    for split in ('select','challenge'):
        if split=='challenge':
            x,y,ids,meta=data(bank,split)
            z,f,w,b,held_layers=probe(raw,x,threads)
            write(out/'held_layers.json',held_layers)
        h.suite(split,[dict(id=key,accept=[labels[int(ref)]],group=info[0],stimulus=info[2]) for key,ref,info in zip(ids,y,meta,strict=True)],context={'bank':digest(bank/(split+'.json'))})
        base=z.argmax(1);evaluated={}
        for node,payload in models.items():
            check(h.model(node)==payload,'checkpoint replay changed bytes')
            true=inference(payload,x,threads)
            ww,bb=raw_parameters(onnx.load_model_from_string(payload))
            proxy=f@ww.T+bb
            guess=true.argmax(1)
            result=paired(base,guess,y,ids,meta,labels)
            result['proxy_drift']=int(np.count_nonzero(guess!=proxy.argmax(1)))
            result['proxy_peak']=float(np.max(np.abs(true-proxy)))
            evaluated[node]=result
            check(h.record(split,node,{k:labels[int(a)]for k,a in zip(ids,guess,strict=True)})==result['after'],'record mismatch')
        for tag,(i,j)in chosen.items():
            a=evaluated['edit-'+str(i)];c=evaluated['edit-'+str(j)];d=evaluated[tag]
            d['fixed_together']=sorted(set(d['fixed'])-set(a['fixed'])-set(c['fixed']))
            d['lost_together']=sorted(set(d['lost'])-set(a['lost'])-set(c['lost']))
            d['losses_recovered']=sorted((set(a['lost'])|set(c['lost']))-set(d['lost']))
            d['trace']=h.scan(split,tag)
            if split=='challenge':print(tag,'held',len(d['fixed']),len(d['lost']),len(d['fixed_together']),len(d['lost_together']),flush=True)
        # Cheap head-only ablation of every channel, each with its own case ids.
        ablations=[]
        for col in range(w.shape[1]):
            v=w.copy();v[:,col]=0
            pred=(f@v.T+b).argmax(1)
            ablations.append(dict(channel=col,**paired(base,pred,y,ids,meta,labels)))
        write(out/(split+'.json'),dict(evaluated=evaluated,ablations=ablations))
    check(digest(model/'line.onnx')==source,'parent was modified')
    write(out/'verification.json',dict(vault=h.doctor(),parent=source,lock=digest(out/'lock.json'),elapsed=time.monotonic()-start))
    print('Verified',len(models),'models',round(time.monotonic()-start,2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model','bank','out'):p.add_argument(k,type=Path)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();evaluate(a.model,a.bank,a.out,a.threads)
