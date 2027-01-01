"""Collect and verify local checkpoints in one portable snapshot."""

from pathlib import Path as _NPath
import sys as _ns
_home_nw=_NPath(__file__).resolve().parents[3]
_ns.path.insert(0,str(_home_nw/"NeuronWorkshop"))
from workshop_core import advanced as _nw
from workshop_core.terms import require_agreement as _agreement

from pathlib import Path
import hashlib
import os
import json
import shutil
import sys

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()

def freeze(where, source=None, *, loose=False):
    root=Path(source or os.environ.get("WSP_MODEL_DIR") or Path.home()/"NeuronWorkshop"/"models").expanduser().absolute()
    dest=Path(where).absolute()
    from workshop_core.checkpoints import _scan
    from workshop_core.common import inside, publish_dir, require
    require(not dest.resolve().is_relative_to(root.resolve()),"Choose a new snapshot outside the models folder.")
    paths,dirs=_scan(root)
    roles={
        "ocr.onnx":("ocr.onnx","v6.onnx"),
        "lid.onnx":("lid.onnx","lang95.onnx"),
        "voice.onnx":("voice.onnx","vocoder.onnx"),
        "image.safetensors":("image.safetensors","qwen*vae*.safetensors"),
    }
    chosen={}
    for name,patterns in roles.items():
        for pattern in patterns:
            matches=[path for path in paths if Path(path).match(pattern)]
            require(len(matches)<2,"Several candidates for "+name+". Select a narrower source.")
            if matches:
                chosen[matches[0]]=name
                break
    for key in paths:
        parts=Path(key).parts
        for i,item in enumerate(parts[:-1]):
            label=item.casefold()
            group="tts" if label=="tts" or ("supertonic" in label and "tts" in label) else "dory" if "dory" in label else ""
            if group:
                chosen[key]=group+"/"+"/".join(parts[i+1:])
                break
    if not loose:
        from workshop_core.checkpoints import collect
        roles={k:chosen.get(k,"models/"+k)for k in paths}
        return collect(root,dest,roles=roles)
    record={}
    with publish_dir(dest) as tmp:
        for key,(f,size,*_) in paths.items():
            name=chosen.get(key,"models/"+key)
            require(name.casefold() not in record,"Several candidates for "+name)
            dst=inside(tmp,name,file=False)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with f.open("rb") as reader, dst.open("xb") as writer:
                shutil.copyfileobj(reader,writer,1<<20)
            digest=sha(f)
            require(size==dst.stat().st_size and sha(dst)==digest,"Snapshot mismatch for "+key)
            record[name.casefold()]=(name,dict(name=f.name,sha256=digest,bytes=size))
        require(_scan(root)==(paths,dirs),"Models changed during collection.")
        report=dict(record.values())
        (tmp/"sources.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    return report

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("where")
    parser.add_argument("--source",help="Local folder containing models and sidecars")
    parser.add_argument("--loose",action="store_true",help="Write a working directory for legacy experiments")
    args=parser.parse_args()
    from workshop_core.terms import require_agreement
    require_agreement()
    result=freeze(args.where,args.source,loose=args.loose)
    if args.loose:
        print("Verified",len(result),"files")
    else:
        print(json.dumps(result,indent=2))
