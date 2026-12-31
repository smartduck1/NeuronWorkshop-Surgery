"""Compare repeated trial grades across named timing settings and independent control replays."""
from __future__ import annotations

from workshop_core.common import require,as_int,inside,name_ok,loads,canonical
STEPS=(10,20,50,100,200,500)


def tokens(root):
    """Read one token sequence per line of an exported raw.jsonl file."""
    values=[]
    with inside(root,"raw.jsonl").open("rb")as f:
        for line in f:
            row=loads(line)
            seq=row["ids"]
            require(type(seq)is list and seq and all(type(i)is int and i>=0 for i in seq),
                    "Invalid recorded token IDs")
            values.append(seq)
    require(values,"Empty control recording")
    return values


def compare(result,controls,*,steps=STEPS,reference=50):
    """Use result[profile + 't' + str(ms)] with aligned cases, scores and answers.

    controls maps each profile to the number of exact repeat matches or a
    list of booleans, one per recorded answer. The expected count comes
    from that profile's repeated cases. A missing control cannot pass.
    """
    steps=list(steps)
    require(len(steps)>=2 and len(set(steps))==len(steps)and
        all(as_int(i,"test delay",0)>=0 for i in steps)and reference in steps,"Choose distinct timings and a baseline")
    require(type(controls)is dict and controls,"Provide measured control groups")
    expected={name_ok(k)+"t"+str(ms)for k in controls for ms in steps}
    require(set(result)==expected,"Unmatched timing sweeps")
    profiles={}
    ids=None
    for arm,control in controls.items():
        arms=[result[arm+"t"+str(ms)]for ms in steps]
        base=arms[steps.index(reference)]
        current=[name_ok(x["id"])for x in base["cases"]]
        require(current and len(set(current))==len(current) and (ids is None or current==ids),
                "Expected the same ordered cases in each control")
        ids=current
        require(all([x["id"]for x in a["cases"]]==ids for a in arms),"Unaligned timing experiment")
        items=[]
        count=0
        for i,c in enumerate(base["cases"]):
            obs=[a["cases"][i]for a in arms]
            grades=[v["scores"]for v in obs]
            n=len(grades[0])
            require(n>=2 and all(len(v["scores"])==len(v["answers"])==n and
                canonical(v["expected"])==canonical(c["expected"]) for v in obs),"Incomparable cases or repeat counts")
            require(all(type(x)in (bool,int)and x in (0,1)for row in grades for x in row),"Use binary grades")
            count+=n
            stable=all(min(v)==max(v)for v in grades)
            items.append(dict(id=c["id"],expected=c["expected"],grades=grades,answers=[v["answers"]for v in obs],
                      stable=stable,sensitive=stable and len({v[0]for v in grades})>1))
        if type(control)is list:
            require(len(control)==count and all(type(v)is bool for v in control),"Expected a control flag per observation")
            control=sum(control)
        as_int(control,"control matches",0,count)
        profiles[arm]=dict(items=items,correct=[sum(all(v["scores"])for v in a["cases"])for a in arms],
                      sensitive=[v["id"]for v in items if v["sensitive"]],
                      unstable=[v["id"]for v in items if not v["stable"]],control=control,expected_controls=count)
    return dict(steps=steps,profiles=profiles,control_ok=all(v["control"]==v["expected_controls"]for v in profiles.values()))


__all__=["tokens","compare"]
