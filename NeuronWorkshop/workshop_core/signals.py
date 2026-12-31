"""Collect repeated internal responses and route them to the donor matching tools.

Separate model runs by stable event ID. Never pair rows just by their order.
Use source for a shared utterance, clip, document or original scene. A source
may appear in only one split. Supply independent units for the check split.
Treat recordings and derived proposals as private model data.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .campaign import _input_key
from .partition import families,checked
from .common import (as_int,canonical,check_digest,digest,hashfile,inside,json_new,keys,load,loads,
                     name_ok,number,publish_dir,require,sync_file)
from .edits import numeric
from .evaluation import _request,_rows
from .resident import checkout


def _events(rows):
    require(type(rows)is list and rows,"Capture needs cases")
    names=set()
    inputs=set()
    counts={"fit":0,"check":0}
    owners={}
    origins={}
    for row in rows:
        keys(row,["id","split","source","input"],["origins"])
        token=name_ok(row["id"])
        source=name_ok(row["source"])
        part=row["split"]
        require(part in counts,"Choose fit or check for each event")
        require(token not in names,"Repeated signal ID")
        require(source not in owners or (owners[source]==part=="fit"),
                "Split by source. Use one independent sample per check source.")
        for value in checked(row.get("origins",[])):
            require(value not in origins or origins[value]==part=="fit",
                    "A source family appears across splits or twice in the check split")
            origins[value]=part
        owners[source]=part
        names.add(token)
        value=check_digest(row["input"])
        require(value not in inputs,"Repeated signal input")
        inputs.add(value)
        counts[part]+=1
    require(min(counts.values())>=4,"Provide at least four fit and four check inputs")
    return counts


def _index(cases):
    rows=[]
    for v in cases:
        keys(v,["id","split","input"],["source","families"])
        rows.append(dict(id=v["id"],source=v.get("source",v["id"]),split=v["split"],
                         input=_input_key(v["input"]),origins=sorted(families(v))))
    _events(rows)
    return rows


def _store(root,key,array):
    file=Path(root)/key
    with file.open("xb")as f:
        np.save(f,array,allow_pickle=False)
        sync_file(f)
    return dict(file=key,sha256=hashfile(file))


def _array(root,source):
    keys(source,["file","sha256"])
    path=inside(root,source["file"])
    require(path.suffix==".npy"and hashfile(path)==check_digest(source["sha256"]),"Damaged signal matrix")
    a=numeric(np.load(path,allow_pickle=False),np.float64)
    require(a.ndim==2,"Use two-dimensional response data")
    return a


def _identity(project,revision):
    project.verify_base()
    project.ledger.path(revision)
    return dict(model=project.base_id,revision=revision,weights=project.logical_id(revision))


def capture(project,revision,plan,runner,output,*,scratch=None):
    """Collect chosen layer traces across ordered and reversed batches.

    @input and @output select flattened numerical examples and outputs.
    Named traces must be emitted by the selected runner. All observed values
    are compared with the first pass. No averaging can conceal a drift.
    """
    if isinstance(plan,(Path,str)):plan=load(plan)
    spec=loads(canonical(plan))
    keys(spec,["cases","layers"],["batches","repeats","rtol","atol","context"])
    layers=spec["layers"]
    require(type(layers)is list and layers and all(name_ok(k)for k in layers)
            and len(layers)==len(set(layers)),"Select distinct named layers")
    cases=spec["cases"]
    events=_index(cases)
    widths=spec.get("batches",[1])
    reps=as_int(spec.get("repeats",2),"repeats",2,128)
    require(type(widths)is list and widths and all(as_int(v,"batch",1,len(events)) for v in widths)
            and len(set(widths))==len(widths),"Choose distinct batch sizes")
    rtol,atol=number(spec.get("rtol",1e-5)),number(spec.get("atol",1e-6))
    require(min(rtol,atol)>=0,"Tolerance cannot be negative")
    panel=dict(context=name_ok(spec.get("context","isolated")),cases=cases)
    prior=_identity(project,revision)
    identity=name_ok(runner.identity)
    matrices={}
    drift={layer:0. for layer in layers}
    with checkout(project,revision,scratch=scratch)as path:
        from .runners import bind
        predict=bind(path,runner)
        for w in widths:
            for i in range(reps):
                req=_request(panel,w,i)
                obs=loads(canonical(predict(loads(canonical(req)))))
                items=_rows(panel,identity,w,i,obs,graded=False)
                require(identity==runner.identity,"Runner changed during signal collection")
                for layer in layers:
                    rows=[]
                    for c in cases:
                        result=items[c["id"]]
                        require(result["stop"]=="stop","Incomplete output during signal collection")
                        values={entry["layer"]:entry["values"]for entry in result.get("trace",())}
                        require(not {"@input","@output"}.intersection(values),"Reserved layer name")
                        values["@input"]=c["input"]
                        values["@output"]=loads(result["answer"])
                        require(layer in values,f"Missing trace {layer}. Enable tracing in the runner.")
                        rows.append(numeric(values[layer],np.float64).ravel())
                    matrix=np.stack(rows)
                    base=matrices.setdefault(layer,matrix)
                    require(matrix.shape==base.shape,"Capture width changed")
                    delta=np.abs(matrix-base)
                    require(np.all(delta<=atol+rtol*np.abs(base)) and np.isfinite(delta).all(),
                            f"Unstable signal {layer} in batch {w}, repeat {i+1}")
                    drift[layer]=max(drift[layer],float(delta.max()))
        del predict
    require(prior==_identity(project,revision),"Model identity changed")
    with publish_dir(output)as tmp:
        stored={k:_store(tmp,f"layer-{i:04d}.npy",m) for i,(k,m)in enumerate(matrices.items())}
        index=dict(type="workshop.signals.v1",**prior,plan=digest(spec),runtime=identity,events=events,
                   layers=stored,batches=widths,repeats=reps,rtol=rtol,atol=atol,max_abs=drift)
        index["id"]=digest(index)
        json_new(tmp/"signals.json",index)
    return dict(id=index["id"],rows=_events(events),layers={k:v.shape[1]for k,v in matrices.items()},
                max_abs=drift,passes=len(widths)*reps,output=str(output))


def _read(folder):
    base=Path(folder)
    m=load(inside(base,"signals.json"))
    require(m["type"]=="workshop.signals.v1"and m["id"]==digest({k:v for k,v in m.items()if k!="id"}),
            "Signal identity changed")
    _events(m["events"])
    for name in ("model","weights","plan"):check_digest(m[name])
    return m,{row["id"]:row for row in m["events"]}


def pair(host,donor,plan,output,*,different_inputs=False):
    """Produce a complete wire.json and exclude both recording splits from later testing.

    Use different_inputs=True for alternate representations of the same events.
    Match by source and ID in either case. Donation is from an unedited base.
    """
    if isinstance(plan,(str,Path)):plan=load(plan)
    keys(plan,["sites"],["limits"])
    require(type(plan["sites"])is list and plan["sites"],"Choose sites")
    require(type(different_inputs)is bool,"Specify the modality policy")
    a,x=_read(host)
    b,y=_read(donor)
    require(b["revision"]=="base","Use a recording from an unedited donor, or bake it first")
    require(x.keys()==y.keys(),"Unmatched signal IDs")
    for k in x:
        require((x[k]["split"],x[k]["source"])==(y[k]["split"],y[k]["source"]),
                "Event sources or splits disagree")
        require(different_inputs or x[k]["input"]==y[k]["input"],
                "Matched inputs differ. Explicitly allow paired modalities when appropriate.")
    def provenance(events,part):
        return {token for v in events.values()if v["split"]==part
                     for token in (v["input"],*v.get("origins",()))}
    for part in ("fit","check"):
        opposite="fit" if part=="check"else "check"
        require(not provenance(x,part).intersection(provenance(y,opposite)),"Signal input crosses splits")
        here={v["input"]for v in x.values()if v["split"]==part}
        other={v["input"]for v in y.values()if v["split"]!=part}
        require(not here.intersection(other),"Signal input crosses splits")
    exclude=sorted({token for events in (x,y)for part in ("fit","check")for token in provenance(events,part)})
    refs=dict(host=a["model"],weights=a["weights"],parent=a["revision"],donor=b["model"],
              recordings=[a["id"],b["id"]],different_inputs=different_inputs)
    sites=[]
    with publish_dir(output)as tmp:
        for i,link in enumerate(plan["sites"]):
            keys(link,["host","donor","host_layer","donor_layer"],["name","strength","match","gain","alignment"])
            target={k:v for k,v in link.items()if k not in ("host_layer","donor_layer")}
            for role,root,info in (("host",host,a),("donor",donor,b)):
                layer=link[role+"_layer"]
                require(layer in info["layers"],f"No {role} response named {layer}")
                signals=_array(root,info["layers"][layer])
                pos={row["id"]:j for j,row in enumerate(info["events"])}
                require(len(signals)==len(pos),"Observation count mismatch")
                for split in ("fit","check"):
                    ids=[pos[k]for k in sorted(x) if x[k]["split"]==split]
                    key=f"{split}_{role}"
                    target[key]=_store(tmp,f"site-{i:04d}-{key}.npy",signals[ids])
            sites.append(target)
        recipe=dict(sites=sites,exclude=exclude,signals=refs)
        if "limits"in plan:recipe["limits"]=plan["limits"]
        json_new(tmp/"wire.json",recipe)
    return dict(plan=str(Path(output)/"wire.json"),sites=len(sites),excluded=len(exclude),signals=refs)
