"""Lossless checkpoint collections. Tensor contents are never interpreted or rounded."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

from .common import (WorkshopError, as_int, canonical, check_digest, inside, is_link, loads,
                     publish_dir, publish_file, relative, require, sync_file)
from .progress import measure
from workshop_lab.storage import wire

MAGIC = b"NWCP2\r\n\032"
TAIL = struct.Struct(">Q32s")
LIMIT = 64 << 20
BLOCK = wire.BLOCK

def _xor(x,y):
    return (int.from_bytes(x,"little") ^ int.from_bytes(y,"little")).to_bytes(len(x),"little")

def _scan(src):
    require(not is_link(src) and (src.is_file() or src.is_dir()), "Select an unlinked checkpoint file or folder.")
    paths,dirs={},[]
    def visit(p,name):
        relative(name)
        require(not is_link(p),"Linked checkpoint paths are not supported.")
        if p.is_dir():
            dirs.append(name)
            for item in sorted(p.iterdir()):
                visit(item,name+"/"+item.name)
        else:
            require(p.is_file(),"Only regular files can be compressed.")
            st=p.stat()
            paths[name]=(p,st.st_size,st.st_mtime_ns,st.st_ino)
        require(len(paths)+len(dirs)<=100000,"Too many entries. Split this collection.")
    if src.is_file():
        visit(src,src.name)
    else:
        for p in sorted(src.iterdir()):
            visit(p,p.name)
    require(paths,"This collection has no files.")
    return paths,dirs

def _read_index(stream):
    size=stream.seek(0,2)
    require(size>len(MAGIC)+TAIL.size,"Truncated checkpoint archive.")
    stream.seek(0)
    require(stream.read(len(MAGIC))==MAGIC,"Expected a Workshop checkpoint archive.")
    stream.seek(-TAIL.size,2)
    length,expected=TAIL.unpack(stream.read(TAIL.size))
    start=size-TAIL.size-length
    require(start>=len(MAGIC) and 0<length<=LIMIT,"Invalid checkpoint index length.")
    stream.seek(start)
    buf=stream.read(length)
    require(sha256(buf).digest()==expected,"Damaged checkpoint index.")
    obj=loads(buf)
    require(type(obj) is dict and set(obj)=={"files","dirs","blocks"},"Invalid checkpoint index.")
    files,dirs,blocks=obj["files"],obj["dirs"],obj["blocks"]
    require(type(files)is dict and files and type(dirs)is list and type(blocks)is dict
            and len(files)+len(dirs)<=100000,"Bad checkpoint contents.")
    seen=set()
    folders=set(dirs)
    for name in [*dirs,*files]:
        relative(name)
        require(name.casefold() not in seen and ("/"not in name or name.rsplit("/",1)[0]in folders),"Invalid or duplicate path.")
        seen.add(name.casefold())
    end=len(MAGIC)
    for key,record in sorted(blocks.items(),key=lambda r:r[1][0]):
        check_digest(key)
        offset,n,m,base=record
        require(type(offset)is int and offset==end and type(n)is int and 0<n<=BLOCK and
            type(m)is int and wire.HEADER.size<m<=n+wire.HEADER.size,"Invalid block lengths.")
        if base is not None:
            require(base in blocks and blocks[base][0]<offset and blocks[base][3]is None and
                    blocks[base][1]==n,"Invalid delta reference.")
        end+=m
    require(end==start,"Inconsistent checkpoint data length.")
    used=set()
    for name,(n,checksum,refs)in files.items():
        check_digest(checksum)
        require(type(n)is int and n>=0 and type(refs)is list and len(refs)==(n+BLOCK-1)//BLOCK,"Invalid file record.")
        for key in refs:
            require(key in blocks and blocks[key][1]==min(n,BLOCK),"Invalid file block.")
            used.add(key)
            n-=blocks[key][1]
    require(len(used)==len(blocks),"Unused storage blocks.")
    return obj

def _get(stream,record):
    pos,n,m,_=record
    stream.seek(pos)
    encoded=BytesIO(stream.read(m))
    raw=wire.decode(encoded,n)
    require(encoded.tell()==m,"Invalid encoded length.")
    return raw

def _stats(path,obj):
    actual=path.stat().st_size
    raw=sum(r[0]for r in obj["files"].values())
    return dict(files=len(obj["files"]),original=raw,stored=actual,saved=raw-actual,
                reused=raw-sum(r[1]for r in obj["blocks"].values()),
                deltas=sum(r[3]is not None for r in obj["blocks"].values()),verified=True)

def _check(src,out=None,compare=None):
    require(src.is_file()and not is_link(src),"Choose an unlinked archive.")
    with src.open("rb")as f:
        obj=_read_index(f)
        blocks=obj["blocks"]
        total=sum(t[0]for t in obj["files"].values())
        if compare is not None:
            require(set(obj["files"])==set(compare),"Source inventory mismatch.")
        if out:
            require(total<=shutil.disk_usage(out).free,"Not enough space to restore these files.")
            for name in obj["dirs"]:
                inside(out,name,file=False).mkdir(parents=True,exist_ok=True)
        with measure("Restoring checkpoints"if out else "Verifying every block",total)as tick:
            for name,(n,expected,refs)in obj["files"].items():
                dest=inside(out,name,file=False)if out else None
                h=sha256()
                with (dest.open("xb")if out else nullcontext())as w, (compare[name][0].open("rb")if compare is not None else nullcontext())as other:
                    for key in refs:
                        item=blocks[key]
                        raw=_get(f,item)
                        if item[3]is not None:
                            raw=_xor(raw,_get(f,blocks[item[3]]))
                        require(sha256(raw).hexdigest()==key,"Reconstructed block mismatch.")
                        if other:require(other.read(len(raw))==raw,"Original changed during compression.")
                        if w:w.write(raw)
                        h.update(raw)
                        tick(len(raw))
                    if other:require(not other.read(1),"Original grew during compression.")
                    if w:sync_file(w)
                require(h.hexdigest()==expected,"Reconstructed file mismatch.")
                if dest:
                    with dest.open("rb")as test:
                        h=sha256()
                        while b:=test.read(BLOCK):h.update(b)
                    require(h.hexdigest()==expected,"Restored file failed verification.")
    return _stats(src,obj)

def collect(source,output=None,*,roles=None):
    """Take one verified snapshot. Never create an intermediate copy of model weights."""
    from datetime import datetime
    source=Path(source).expanduser().absolute()
    if output is None:
        stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output=source.with_name(source.name[:110]+"-"+stamp+".nwcp")
    output=Path(output).expanduser().absolute()
    if output.suffix.lower()!=".nwcp":
        output=output.with_name(output.name+".nwcp")
    info=pack(source,output,_roles=roles)
    return {**info,"archive":str(output)}

def pack(source,output,*,_roles=None):
    """Build a standalone archive and compare the decoded stream with the originals."""
    src,target=Path(source).absolute(),Path(output).absolute()
    require(not target.exists()and not is_link(target),"Choose a new archive name.")
    require(not target.resolve().is_relative_to(src.resolve()),"Keep the archive outside its source.")
    paths,dirs=_scan(src)
    inventory=paths,dirs
    files,blocks,bases={},{},{}
    total=sum(t[1] for t in paths.values())
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent)as work:
        if _roles is not None:
            # Portable model snapshots retain the collector's canonical role paths.
            require(set(_roles)==set(paths),"Model list changed before collection.")
            record,mapped,parents={}, {}, set()
            for original,(file,size,mtime,ino) in paths.items():
                name=relative(_roles[original])
                require(name.casefold() not in record,"Ambiguous checkpoint role "+name)
                h=sha256()
                with file.open("rb") as reader:
                    while data:=reader.read(BLOCK):h.update(data)
                record[name.casefold()]=(name,dict(name=file.name,sha256=h.hexdigest(),bytes=size))
                mapped[name]=(file,size,mtime,ino)
                parts=name.split("/")
                parents.update("/".join(parts[:k])for k in range(1,len(parts)))
            record=dict(record.values())
            summary=Path(work)/"sources.json"
            summary.write_text(json.dumps(record,indent=2),encoding="utf8")
            st=summary.stat()
            mapped["sources.json"]=(summary,st.st_size,st.st_mtime_ns,st.st_ino)
            total+=st.st_size
            paths,dirs=mapped,sorted(parents)
        temp=Path(work)/"archive"
        with temp.open("x+b")as f, measure("Compressing checkpoints",total)as tick:
            f.write(MAGIC)
            for name,(p,size,_,_)in paths.items():
                refs=[];h=sha256()
                with p.open("rb")as original:
                    while raw:=original.read(BLOCK):
                        key=sha256(raw).hexdigest()
                        if key not in blocks:
                            pos=f.tell()
                            encoded=wire.encode(raw)
                            base=None
                            slot=(len(refs),len(raw))
                            if slot in bases:
                                candidate=bases[slot]
                                previous=_get(f,blocks[candidate])
                                f.seek(pos)
                                # A small sample avoids a second encoding pass on unrelated files.
                                sample=_xor(raw[:8096],previous[:8096])
                                if sample.count(0)>len(sample)//4 or len(raw)<8096:
                                    delta=wire.encode(_xor(raw,previous))
                                    if len(delta)+66<len(encoded):
                                        base,encoded=candidate,delta
                            if base is None:bases[slot]=key
                            f.write(encoded)
                            blocks[key]=[pos,len(raw),len(encoded),base]
                        refs.append(key)
                        h.update(raw)
                        tick(len(raw))
                if _roles is not None and name!="sources.json":
                    require(record[name]["sha256"]==h.hexdigest(),"A model changed during collection.")
                files[name]=[size,h.hexdigest(),refs]
            meta=canonical(dict(files=files,dirs=dirs,blocks=blocks))
            require(len(meta)<=LIMIT,"Split this collection into smaller archives.")
            f.write(meta)
            f.write(TAIL.pack(len(meta),sha256(meta).digest()))
            sync_file(f)
        result=_check(temp,compare=paths)
        require(_scan(src)==inventory,"Source changed during verification.")
        publish_file(temp,target)
    return result

def verify(source):
    return _check(Path(source))

def restore(source,destination):
    with publish_dir(Path(destination).absolute())as folder:
        stats=_check(Path(source),out=folder)
    return stats

def studio(app,d):
    action=d["action"]
    folder=inside(app.root,"Checkpoints",file=False)
    folder.mkdir(exist_ok=True)
    def leaf(name):
        relative(name)
        require("/"not in name and len(name)<=200,"Use a single file or folder name.")
        return name
    if action=="checkpoint_list":
        return dict(inputPath=str(app.inputs),archivePath=str(folder),
            sources=sorted(p.name for p in app.inputs.iterdir()if not is_link(p)and(p.is_dir()or p.is_file())),
            archives=sorted(p.name for p in folder.glob("*.nwcp")if p.is_file()and not is_link(p)))
    if action=="checkpoint_collect":
        from datetime import datetime
        key=leaf(d["source"])
        src=inside(app.inputs,key,file=False)
        arch=d.get("archive") or key[:100]+"-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".nwcp"
        output=inside(folder,leaf(arch),file=False)
        require(output.suffix==".nwcp","Choose an archive ending in .nwcp")
        result=collect(src,output)
        result["archive"]=output.name
        return result
    arch=leaf(d["archive"])
    require(arch.endswith(".nwcp"),"Use a .nwcp archive.")
    path=inside(folder,arch,file=False)
    if action=="checkpoint_pack":
        return pack(inside(app.inputs,leaf(d["source"]),file=False),path)
    if action=="checkpoint_verify":
        return verify(path)
    require(action=="checkpoint_restore","Unknown checkpoint action.")
    return restore(path,inside(app.inputs,leaf(d["destination"]),file=False))

def cli(argv):
    parser=argparse.ArgumentParser(prog="workshop checkpoint",description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    q=modes.add_parser("collect",help="Capture and compress a file or folder in one step")
    q.add_argument("source")
    q.add_argument("destination",nargs="?")
    for verb in ("pack","verify","restore"):
        q=modes.add_parser(verb)
        q.add_argument("source")
        if verb!="verify":q.add_argument("destination")
    opts=vars(parser.parse_args(argv))
    verb=opts.pop("action")
    try:
        result={"collect":collect,"pack":pack,"restore":restore,"verify":verify}[verb](*opts.values())
    except (KeyError,TypeError,IndexError,EOFError,OverflowError,ValueError,OSError,RecursionError,wire.zlib.error) as e:
        raise SystemExit("Checkpoint operation failed. "+str(e))
    print(json.dumps(result,indent=2))

