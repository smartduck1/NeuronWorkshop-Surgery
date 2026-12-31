"""Measure prompt context and create reversible snapshots of explicitly selected text assets."""
from __future__ import annotations
from pathlib import Path
from workshop_core.common import (digest,inside,is_link,json_new,keys,load,publish_dir,relative,
                                  require,sha,write_new)
from workshop_lab.core.wsp_prompt_tuner import est_tokens,audit_prompt_text

__all__=["est_tokens","audit_prompt_text","snapshot_prompts","rollback_snapshot","run_audit"]


def _selection(folder,filenames):
    root=Path(folder)
    require(root.is_dir() and not is_link(root),"Choose a folder of prompt files")
    names=[relative(p)for p in filenames]
    require(names and len({k.casefold() for k in names})==len(names),"Select distinct prompt files")
    for key in names:
        file=inside(root,key)
        require(file.stat().st_size<=16<<20,"Select a text file under 16 MiB")
        raw=file.read_bytes()
        text=raw.decode("utf-8-sig")
        require("\0"not in text,"Select a UTF-8 text file")
        yield key,raw,text


def snapshot_prompts(folder,filenames,output):
    """Write only the selected files. Preserve byte order marks and line endings."""
    records={}
    with publish_dir(output)as tmp:
        for key,raw,_ in _selection(folder,filenames):
            records[key]=sha(raw)
            p=tmp/"assets"/key
            p.parent.mkdir(exist_ok=True,parents=True)
            write_new(p,raw)
        report=dict(type="workshop.prompt.v1",assets=records,id=digest(records))
        json_new(tmp/"snapshot.json",report)
    return report


def rollback_snapshot(folder,output):
    """Verify the entire manifest and restore into a fresh directory."""
    record=load(inside(folder,"snapshot.json"))
    keys(record,["type","assets","id"])
    require(record["type"]=="workshop.prompt.v1"and type(record["assets"])is dict
            and record["id"]==digest(record["assets"]),"Damaged prompt manifest")
    with publish_dir(output)as tmp:
        for key,raw,_ in _selection(inside(folder,"assets",file=False),list(record["assets"])):
            require(sha(raw)==record["assets"][key],"Snapshot changed")
            p=tmp/key
            p.parent.mkdir(exist_ok=True,parents=True)
            write_new(p,raw)
    return record


def run_audit(folder,filenames,*,encode=None,limit=None,reserve=0):
    """Report token use without including prompt text or changing the source files."""
    return [dict(audit_prompt_text(key,text,encode=encode,limit=limit,reserve=reserve),sha256=sha(raw))
            for key,raw,text in _selection(folder,filenames)]
