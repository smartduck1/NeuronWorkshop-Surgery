"""Local optional Qwen4 C7 matrix run. Keep the live surgery engine and unredistributed donor weights outside the portable kit."""
from pathlib import Path
import json,sys,hashlib,math
import native_q4_base as engine
import q_native as q
from cross_predict import freeze,digest
from cross_value import freeze as outcome
engine.assess=lambda *a:{}
folder=Path(sys.argv[1])
where=folder/"qwen4"
where.mkdir(exist_ok=True)
queries=folder/"queries.json"
rows=json.loads(queries.read_bytes())
path=folder/"native-four"
with q.QSession(path) as runner:
    cfg=json.loads((path/"config.json").read_bytes())
    spec=dict(suite=digest(queries),engine=cfg["engine"],model=cfg["loop"],bundle=cfg["bundle"],reps=2,scale=1.0,limit=48,seed=71,tensors=[list(q.indices[:3]),list(q.indices[3:])])
    profiles=[]
    for i in range(4):
        mix={k:(runner.weights.new if i&(1 if k in q.indices[:3] else 2) else runner.weights.old)[k] for k in q.indices}
        profiles.append(q.packed(mix))
    assert len(set(x[0] for x in profiles))==4
    spec["profiles"]=[x[0] for x in profiles]
    (where/"config.json").write_text(json.dumps(spec,indent=1))
    for k,weights in enumerate(profiles):
        out=[]
        for rep in (0,1):
            for item in (rows if not rep else reversed(rows)):
                row,_=runner.run(dict(item,kind="external"),weights,f"test{k}.{rep}",limit=48)
                if not row["free"] or row["profile"]!=weights[0]:raise ValueError("Profile drift")
                records=[]
                for x in row["scores"]:
                    hi,lo=x["logits"]
                    records.append([x["emitted"],x["preferred"],x["second"],hi,lo])
                out.append(dict(id=item["id"],answer=row["answer"],stop=row["stop"],scores=records,rep=rep,count=len(records)))
            print("Native Q4",k,rep,len(out),flush=True)
        with (where/f"run-{k}.json").open("x") as f:json.dump(out,f,allow_nan=False)
        if k==2:freeze(where);outcome(where)
print("Qwen4 complete",flush=True)
