"""Two independently trained image fragments become one native ONNX network.

Use UCI Optical Recognition of Handwritten Digits (Alpaydin and Kaynak, 1998,
https://doi.org/10.24432/C50P49). Provide the official ZIP. No network calls.
Run the prepare phase for all seeds before the score phase.
"""
from __future__ import annotations
import argparse
import io
from pathlib import Path
import sys
import zipfile

import numpy as np

if __name__=="__main__":sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workshop_core import Project,evaluate
from workshop_core.common import (digest,hashfile,json_new,load,publish_dir,require,sha,canonical,write_new)
from workshop_core.weave import build,connect,influence
from workshop_core.crossfit import fit
from workshop_core.resident import checkout
from workshop_core.runners import OnnxRuntime


FILES={"optdigits.tra":"e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
       "optdigits.tes":"6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"}
SEEDS=(813,2971,5039)
SETS=("left","right")
CONDITIONS=dict(batches=[1,32,127],repeats=2)
SOURCE="https://doi.org/10.24432/C50P49"


def data(file,member):
    with zipfile.ZipFile(file)as z:
        require(z.getinfo(member).file_size<1000000,"Unexpected input size")
        raw=z.read(member)
    require(sha(raw)==FILES[member],"Different input release")
    m=np.loadtxt(io.BytesIO(raw),delimiter=",",dtype=np.int64)
    x=m[:,:64].astype("f").reshape(-1,8,8)/16.
    return dict(left=x[:,:,:4].reshape(-1,32),right=x[:,:,4:].reshape(-1,32)),m[:,64]


def subset(x,y,idx):
    return dict(inputs={k:v[idx]for k,v in x.items()},labels={k:y[idx]for k in SETS})


def source(root,name,x,y,widths,seed):
    """Fit each independent MLP on its own 4-by-8 image half."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(32,widths[0]),nn.ReLU(),nn.Linear(*widths),nn.ReLU(),nn.Linear(widths[1],10))
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    x=torch.from_numpy(x)
    y=torch.from_numpy(y)
    rng=np.random.default_rng(seed)
    for epoch in range(48):
        order=rng.permutation(len(x))
        for offset in range(0,len(x),128):
            idx=order[offset:offset+128]
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(net(x[idx]),y[idx])
            loss.backward()
            opt.step()
    np.savez(root/(name+".npz"),**{k:t.detach().numpy().copy()for k,t in net.state_dict().items()})
    return dict(name=name,model=name+".npz",layers=[dict(weight=f"{i}.weight",bias=f"{i}.bias")for i in [0,2,4]])


def prepare(archive,path,seeds=SEEDS):
    """Train and select candidates using only optdigits.tra. Freeze every recipe before scoring."""
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x,y=data(archive,"optdigits.tra")
    idx=np.random.default_rng(43208).permutation(len(y))
    train=subset(x,y,idx[:3100])
    val=subset(x,y,idx[3100:])
    with publish_dir(path)as root:
        arms=[]
        for seed in seeds:
            job=root/str(seed)
            job.mkdir()
            streams=[source(job,key,train["inputs"][key],train["labels"][key],size,seed+i)
                     for i,(key,size) in enumerate(zip(SETS,[(64,40),(48,36)]))]
            spec=dict(streams=streams,layers=[dict(activation="relu"),dict(activation="relu"),{}])
            json_new(job/"design.json",spec)
            build(spec,job/"weave",source_dir=job)
            layout=job/"weave"/"layout.json"
            j=Project(job/"weave"/"combined.onnx",job/"history")
            plan,report=fit(j,layout,train,val,epochs=36,step=.003,seed=seed,retain=.6,loss_cost=2.,limit=.75)
            json_new(job/"links.json",plan)
            json_new(job/"learning.json",report)
            rev=connect(j,layout,plan)["revision"]
            # Report how many bytes of the original coefficient blocks changed.
            desc=load(layout)
            moved=retained=0
            for stage in desc["stages"]:
                initial=j.read(stage["weight"])
                current=j.read(stage["weight"],rev)
                require(initial.shape==current.shape,"Shape change")
                for k in SETS:
                    where=(slice(*stage["outputs"][k]),slice(*stage["inputs"][k]))
                    require(initial[where].tobytes()==current[where].tobytes(),"Original neuron changed")
                    retained+=initial[where].size
                require(j.read(stage["bias"]).tobytes()==j.read(stage["bias"],rev).tobytes(),"Bias changed")
                retained+=len(j.read(stage["bias"]))
                moved+=int(np.count_nonzero(initial!=current))
            info=dict(seed=seed,base=j.base_id,revision=rev,plan=digest(plan),fit=digest(report),
                      original_coefficients=retained,new_nonzero_connections=moved,
                      selected_epoch=report["selected"],validation=report["outcome"]["streams"],
                      layout=hashfile(layout))
            print("Validation",info,flush=True)
            arms.append(info)
        lock=dict(study="workshop.halves.v1",sources=FILES,conditions=CONDITIONS,split_seed=43208,
                  training=3100,selection=len(idx)-3100,arms=arms,script=hashfile(__file__))
        json_new(root/"registration.json",lock)
        print("Registration",digest(lock),flush=True)
    return digest(lock)


def _untouched(folder,model,x):
    """Compare the merged baseline to independent NumPy paths evaluated from the original two files."""
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    s=ort.InferenceSession(str(model),opts,providers=["CPUExecutionProvider"])
    observed=s.run(None,{"input."+tag:x[tag]for tag in SETS})
    result={}
    for tag,scores in zip(SETS,observed):
        with np.load(folder/(tag+".npz"),allow_pickle=False)as a:
            h=x[tag]
            for i in [0,2,4]:
                h=h@a[f"{i}.weight"].T+a[f"{i}.bias"]
                if i!=4:h=np.maximum(h,0)
            result[tag]=dict(disagreements=int(np.count_nonzero(h.argmax(1)!=scores.argmax(1))),
                             max_abs=float(np.abs(h-scores).max()))
            require(result[tag]["disagreements"]==0,"Isolated source responses differ")
    return result


def score(archive,path,output,expected):
    """Score every frozen seed, leaving failed cases visible and withholding graded promotion."""
    root=Path(path)
    lock=load(root/"registration.json")
    require(digest(lock)==expected and lock["script"]==hashfile(__file__),"Use the exact registered script and plan")
    require(lock["conditions"]==CONDITIONS and lock["sources"]==FILES,"Different scoring conditions")
    x,y=data(archive,"optdigits.tes")
    cases=[dict(id=f"digit-{i:04d}",input={"input."+k:t[i].tolist()for k,t in x.items()},
                accept=[int(y[i])],group=str(y[i]))for i in range(len(y))]
    panel=dict(split="test",cases=cases,**CONDITIONS)
    with publish_dir(output)as dest:
        summary=[]
        for arm in lock["arms"]:
            job=root/str(arm["seed"])
            layout=job/"weave"/"layout.json"
            require(hashfile(layout)==arm["layout"] and digest(load(job/"links.json"))==arm["plan"]
                    and digest(load(job/"learning.json"))==arm["fit"],"Candidate materials changed")
            j=Project(job/"weave"/"combined.onnx",job/"history",create=False)
            rev=arm["revision"]
            require(j.base_id==arm["base"],"Different isolated model")
            j.verify(rev)
            parity=_untouched(job,j.model.path,x)
            impact=influence(j,layout,rev,x,shifts=(1,37))
            row=dict(seed=arm["seed"],source_check=parity,influence=impact,outputs={})
            for tag in SETS:
                runner=OnnxRuntime(output="output."+tag)
                result=evaluate(j,rev,panel,runner)
                metrics=result["summary"]
                record={k:metrics[k]for k in ("eligible","questions","passes_per_revision","baseline","candidate")}
                record.update({k:len(metrics[k])for k in ("gains","losses","review")})
                record.update(first_losses=metrics["losses"][:10],report=result["id"])
                write_new(dest/f"{arm['seed']}-{tag}.json",canonical(result))
                row["outputs"][tag]=record
                print("Test",arm["seed"],tag,record,flush=True)
            summary.append(row)
        result=dict(source=SOURCE,registration=expected,protocol=CONDITIONS,test_inputs=len(y),arms=summary)
        json_new(dest/"results.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","score"])
    parser.add_argument("archive",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--registration")
    args=parser.parse_args()
    if args.phase=="prepare":
        prepare(args.archive,args.project)
    else:
        require(args.output and args.registration,"Pass --output and --registration from prepare")
        score(args.archive,args.project,args.output,args.registration)
