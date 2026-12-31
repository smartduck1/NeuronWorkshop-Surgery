"""Register short-answer cases and collect paired trials without exposing answer keys to a runtime.

This historical calibration protocol uses two arms, each run forward, in
reverse, then forward again. Use Project.evaluate for general panels or release.
"""
from __future__ import annotations
from workshop_core.common import canonical,digest,hashfile,require,loads,name_ok,as_int,number
from workshop_core.partition import input_key
from .verdict import grade
ORDER=("0a","3a","3b","0b","0c","3c")


def sha(p):
    return hashfile(p)


def register(rows,families,*,min_groups=8,min_gain=.05,alpha=.05,echoes=0):
    """Freeze cases and a six-pass order. Explicit echo rows never raise the sample size."""
    rows=loads(canonical(rows))
    require(type(families)in(list,tuple)and families and len(set(families))==len(families),
            "Name every unique experiment family")
    require(type(rows)is list and rows and any(c["split"]=="fresh"for c in rows),"Supply fresh cases")
    ids=set()
    prompts=set()
    for c in rows:
        key=name_ok(c["id"])
        name_ok(c["domain"])
        name_ok(c["group"])
        require(c["split"]in ("fresh","anchor")and type(c["prompt"])is str and c["prompt"].strip(),"Bad prompt")
        fp=input_key(c["prompt"])
        require(key not in ids and fp not in prompts,"Repeated input or ID")
        require(grade(c,str(c["expected"]))[0],"Unrepresentable short-answer target")
        prompts.add(fp)
        ids.add(key)
    for i in range(as_int(echoes,"echoes",0,len(rows))):
        source=rows[i]
        key=source["id"]+".echo"
        require(key not in ids,"Echo ID collision")
        rows.append(dict(source,split="echo",copy_of=source["id"],id=key))
    require(0<number(alpha)<1 and 0<=number(min_gain)<=1,"Bad decision settings")
    plan=dict(families=[name_ok(k)for k in families],min_groups=as_int(min_groups,"minimum groups",1),
              min_gain=min_gain,alpha=alpha,block_stable_losses=True,block_anchor_losses=True,run_order=list(ORDER))
    return dict(rows=rows,plan=plan,id=digest([plan,rows]))


def collect(deck,runners):
    """Collect complete short responses. Each family supplies (before,after) callables.

    Each callback gets only the prompt and returns a string, or a pair of
    answer and stop reason. It must create a fresh context for each input.
    """
    plan,rows=deck["plan"],deck["rows"]
    require(digest([plan,rows])==deck["id"] and plan["run_order"]==list(ORDER),"Registered panel changed")
    require(set(runners)==set(plan["families"]),"Supply every registered comparison")
    output={}
    for family in plan["families"]:
        old,new=runners[family]
        passes={}
        for name in ORDER:
            engine=old if name[0]=="0"else new
            values={}
            for c in (rows[::-1]if name.endswith("b")else rows):
                result=engine(c["prompt"])
                text,stop=(result,"stop")if type(result)is str else result
                require(type(text)is str and type(stop)is str,"Expected answer text and stop reason")
                ok,why=grade(c,text,stop)
                values[c["id"]]=dict(answer=text,status=why,ok=int(ok),stop=stop)
            passes[name]=values
        output[family]=passes
    require(digest([plan,rows])==deck["id"],"Registered panel changed during collection")
    return output


__all__=["sha","register","collect"]
