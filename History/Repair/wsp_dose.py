"""Interpolate selected BF16 coda tensors in float64 and round once to nearest even."""
from pathlib import Path
import re,sys
from wsp_verdict import require,read
from wsp_coda import build,sha
from wsp_history import publish
from wsp_splice import qwen

def split(name):
    m=re.fullmatch(r"f([0-9]{2})_(.+)",name)
    if not m:return name,100
    require(0<int(m[1])<100 and m[2] not in ("orig","base","full"),"invalid blend")
    return m[2],int(m[1])

def blend(a,b,d):
    import numpy as np
    require(0<d<100 and len(a)==len(b) and len(a)%2==0,"invalid interpolation")
    def decode(x):
        bits=np.frombuffer(x,dtype="<u2").astype("<u4")<<16
        return bits.view("<f4").astype("float64")
    # Weighted values for adjacent checkpoints can cross zero. Round relative to the BF16 grid.
    x=(decode(a)*(100-d)+decode(b)*d)/100
    _,powers=np.frexp(x)
    scale=np.maximum(powers-8,-133)
    nearest=np.rint(np.ldexp(x,-scale))
    value=np.ldexp(nearest,scale).astype("<f4")
    require(np.isfinite(value).all(),"non-finite")
    raw=value.view("<u4")
    require(not (raw&65535).any(),"BF16 alignment")
    return (raw>>16).astype("<u2").tobytes()

def assemble(c,name):
    spec,d=split(name)
    whole,rec=build(c,spec)
    if d==100:return whole,rec
    result=bytearray(c.b.data)
    for part in rec["changes"]:
        start=c.b.span[part["name"]][0]+part["offset"]
        end=start+part["length"]
        out=blend(result[start:end],whole[start:end],d)
        result[start:end]=out
        part["after"]=sha(out)
    data=bytes(result)
    rec.update(name=name,sha256=sha(data),percent=d)
    return data,rec

def restore(c,record,dest):
    data,rec=assemble(c,record["name"])
    require(rec==record,"blend mismatch")
    publish(dest,data)
    require(sha(dest.read_bytes())==rec["sha256"],"blend write")

def execute(plan):
    from wsp_experiment import args,run
    from wsp_deck import sha as digest,write
    r=Path.cwd()
    c=qwen(r/"pool",r/"models",r/"deck")
    for study in read(plan):
        require(study["family"]=="q" and study["digest"]==digest(r/"suites"/(study["suite"]+".json")),"invalid plan")
        for name in study["profiles"]:
            data,rec=assemble(c,name)
            rp=r/"recipes"/(name+".json")
            if not rp.exists():write(rp,rec)
            require(read(rp)==rec,"recipe mismatch")
            a=args(study["folder"],study["suite"])
            a.loop=r/"variants"/(name+".safetensors")
            if not a.loop.exists():publish(a.loop,data)
            a.loop_digest=rec["sha256"]
            run(a,"q3"+name)
    print("FINISHED",plan)

if __name__=="__main__":execute(Path(sys.argv[1]))
