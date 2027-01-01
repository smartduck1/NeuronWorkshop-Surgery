"""Score frozen gap models on both untouched sources, never using the answers in inference."""
from pathlib import Path
import argparse
import numpy as np
from vision_inputs import read,write,digest,check,session
from wsp_gapcodec import readset
from wsp_gapfit import metric
from wsp_interactions import paired

def run(a):
    x,y=readset(a.bank,'test')
    h=read(a.bank/'plan.json')['groups']['test']['news']
    check(0<h<len(x),'separate domains')
    ids=[str(i)for i in range(len(y))]
    allv={}
    a.out.mkdir(exist_ok=False)
    for m in a.net:
        check(digest(m/'gap.onnx')==read(m/'sealed.json')['graph'],'unsealed')
        s=session(m/'gap.onnx')
        z=np.concatenate([s.run(None,{'codes':x[i:i+64]})[0]for i in range(0,len(x),64)])
        check(z.shape==y.shape and np.isfinite(z).all(),'paired')
        target=a.out/(m.name+'.npy')
        with target.open('xb')as f:np.save(f,z,allow_pickle=False)
        e=(((z>0)!=(y>0))&(y>=0)).sum(1)
        if not allv:base=e
        doc=dict(graph=digest(m/'gap.onnx'),scores=digest(target),groups={})
        for k,j in [('news',slice(0,h)),('requests',slice(h,None)),('all',slice(None))]:
            diff=paired(base[j]-e[j],ids[j],0.)
            v=metric(z[j],y[j]);doc['groups'][k]=dict(scores=v,paired=diff)
            print(k,m.name,v['n'],v['exact'],v['fp'],v['fn'],round(v['f1'],5),
              diff['helped'],diff['harmed'],[round(q,4)for q in diff['interval']])
        allv[m.name]=doc
    write(a.out/'result.json',dict(code=digest(__file__),test=digest(a.bank/'test.npy'),
          base=a.net[0].name,models=allv))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bank',type=Path);p.add_argument('out',type=Path)
    p.add_argument('net',nargs='+',type=Path);run(p.parse_args())
