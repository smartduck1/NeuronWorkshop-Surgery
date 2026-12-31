"""Reversible byte-level deployment to runtimes with no Workshop dependency.

A .nwd file converts one exact byte stream into another, in either direction.
The change list is bounded and sequential. Deployment clients require no
knowledge of tensor names, formats, quantization or model architectures.
Applications should obtain a trusted SHA-256 pin independently of the patch.
A checksum detects a mismatch. It cannot identify a trusted publisher.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import shutil
import struct
import tempfile

from .common import (as_int,check_digest,hashfile,inside,is_link,json_new,keys,load,publish_dir,
                     relative,require,sync_file)

MAGIC=b"NWXFER\x01\x00"
HEADER=struct.Struct(">8sQQ32s32s32sQ")
SPAN=struct.Struct(">QI")
LIMIT=1<<20
MAX=(1<<53)-1
EMPTY=hashlib.sha256(b"").hexdigest()
DEFAULT_TAG="0"*64


def _input(path):
    path=Path(path).absolute()
    require(path.is_file()and not is_link(path),"Select an unlinked regular file")
    as_int(path.stat().st_size,"byte length",0,MAX)
    return path


@contextmanager
def _exclusive(path):
    out=Path(path).absolute()
    require(not out.exists()and not is_link(out),"Use a new output path")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nw-delivery-",dir=out.parent)as work:
        tmp=Path(work)/"output"
        yield tmp
        # Prefer a single no-overwrite commit. For standalone delivery files
        # only, allow an exclusive copy and compare the finished bytes.
        from .common import publish_file
        try:publish_file(tmp,out)
        except FileExistsError as e:raise ValueError("Output already exists")from e
        except OSError:
            with tmp.open("rb")as f:
                target=out.open("xb")
                try:
                    with target as w:
                        shutil.copyfileobj(f,w,LIMIT)
                        sync_file(w)
                    require(hashfile(tmp)==hashfile(out),"Delivery copy mismatch")
                except BaseException:
                    out.unlink(missing_ok=True)
                    raise


def _xor(a,b):
    import numpy as np
    return np.bitwise_xor(np.frombuffer(a,"u1"),np.frombuffer(b,"u1")).tobytes()


def _runs(buf,forced):
    """Include the entire unequal-length tail. Small patches cannot create unlimited padding."""
    import numpy as np
    ids=np.flatnonzero(np.frombuffer(buf[:forced],"u1"))
    if len(ids):
        ends=np.flatnonzero(np.diff(ids)>SPAN.size+1)
        if len(ends)>8192:
            yield int(ids[0]),len(buf)if forced<len(buf)else int(ids[-1]+1)
            return
        start=int(ids[0])
        for stop in ends:
            yield start,int(ids[stop]+1)
            start=int(ids[stop+1])
        end=int(ids[-1])+1
        if forced<len(buf)and forced-end<=SPAN.size:
            yield start,len(buf)
            return
        yield start,end
    if forced<len(buf):yield forced,len(buf)


def build_delta(original,final,output,*,revision=DEFAULT_TAG):
    """Write one reversible file delta. Use seal() to bind the delta to a checked Workshop bake."""
    paths=[_input(p)for p in (original,final)]
    tag=bytes.fromhex(check_digest(revision))
    sizes=[p.stat().st_size for p in paths]
    hashes=[hashlib.sha256(),hashlib.sha256()]
    total=max(sizes)
    count=changed=0
    with _exclusive(output)as tmp:
        with paths[0].open("rb")as a,paths[1].open("rb")as b,tmp.open("xb")as dest:
            dest.write(bytes(HEADER.size))
            for offset in range(0,total,LIMIT):
                n=min(total-offset,LIMIT)
                x,y=a.read(n),b.read(n)
                for h,data,size in zip(hashes,(x,y),sizes):
                    require(len(data)==min(n,max(0,size-offset)),"Input changed during delta creation")
                    h.update(data)
                if x==y:continue
                data=_xor(x.ljust(n,b"\0"),y.ljust(n,b"\0"))
                for start,end in _runs(data,min(len(x),len(y))):
                    dest.write(SPAN.pack(offset+start,end-start))
                    dest.write(data[start:end])
                    count+=1
                    changed+=end-start
            require(not a.read(1)and not b.read(1),"Input length changed during delta creation")
            dest.seek(0)
            dest.write(HEADER.pack(MAGIC,*sizes,hashes[0].digest(),hashes[1].digest(),tag,0))
            sync_file(dest)
        for path,h in zip(paths,hashes):
            require(hashfile(path)==h.hexdigest(),"Input changed during delta creation")
        body_hash=bytes.fromhex(hashfile(tmp))
        with tmp.open("ab")as f:
            f.write(body_hash)
            sync_file(f)
        return dict(before=hashes[0].hexdigest(),after=hashes[1].hexdigest(),
                    original_bytes=sizes[0],final_bytes=sizes[1],revision=revision,
                    spans=count,payload_bytes=changed,bytes=tmp.stat().st_size,sha256=hashfile(tmp))


def _exact(f,n):
    data=f.read(n)
    require(len(data)==n,"Truncated delivery file")
    return data


def _reader(source,delta,reverse,pin,sink,expected=None):
    require(type(reverse)is bool,"Choose forward or reverse")
    src=_input(source)
    patch=_input(delta)
    end=patch.stat().st_size-32
    require(end>=HEADER.size,"Short delivery file")
    with patch.open("rb")as stream,src.open("rb")as base:
        body=hashlib.sha256()
        def take(n):
            data=_exact(stream,n)
            body.update(data)
            return data
        version,first,last,before,after,tag,reserved=HEADER.unpack(take(HEADER.size))
        require(version==MAGIC and reserved==0 and max(first,last)<=MAX,"Unsupported delivery header")
        if reverse:first,last,before,after=last,first,after,before
        require(first==src.stat().st_size,"Wrong starting file size")
        if expected is not None:require(tag.hex()==check_digest(expected),"Wrong delivery branch")
        read_hash=hashlib.sha256()
        write_hash=hashlib.sha256()
        pos=0
        count=0
        def emit(n,mask=None):
            nonlocal pos
            have=min(n,max(first-pos,0))
            keep=min(n,max(last-pos,0))
            data=_exact(base,have)
            read_hash.update(data)
            if mask is not None:data=_xor(data.ljust(n,b"\0"),mask)
            require(len(data)==n and not any(data[keep:]),"Invalid length-changing payload")
            if keep:
                result=data[:keep]
                write_hash.update(result)
                sink(pos,result)
            pos+=n
        while stream.tell()<end:
            require(stream.tell()+SPAN.size<=end,"Incomplete range header")
            offset,n=SPAN.unpack(take(SPAN.size))
            require(0<n<=LIMIT and pos<=offset and offset+n<=max(first,last)
                    and stream.tell()+n<=end,"Invalid or overlapping delta range")
            require(offset<=min(first,last)or offset==pos,"Unspecified length-changing region")
            while pos<offset:emit(min(LIMIT,offset-pos))
            emit(n,take(n))
            count+=1
        require(pos>=max(first,last)or first==last,"Short length-changing payload")
        while pos<first:emit(min(LIMIT,first-pos))
        trailer=_exact(stream,32)
        require(not stream.read(1)and body.digest()==trailer,"Damaged delivery checksum")
        body.update(trailer)
        if pin is not None:require(body.hexdigest()==check_digest(pin),"Unexpected delivery digest")
        require(not base.read(1)and read_hash.digest()==before,"Wrong starting checkpoint")
        require(write_hash.digest()==after,"Wrong reconstructed checkpoint")
        return dict(revision=tag.hex(),reverse=reverse,spans=count,source=before.hex(),
                    result=after.hex(),sha256=body.hexdigest(),bytes=last)


def apply_delta(source,delta,output,*,reverse=False,sha256=None,revision=None):
    """Stream a single pinned transformation to a new file, checking all input and output bytes."""
    with _exclusive(output)as tmp:
        with tmp.open("xb")as dest:
            report=_reader(source,delta,reverse,sha256,lambda pos,data:dest.write(data),revision)
            sync_file(dest)
        require(hashfile(tmp)==report["result"],"Final disk verification failed")
    return report


def preview_delta(source,delta,ranges,*,reverse=False,sha256=None):
    """Verify the whole transformation while retaining only requested byte ranges in memory."""
    specs=[]
    for start,length in ranges:
        as_int(start,"offset")
        as_int(length,"length",1)
        specs.append((start,start+length))
    require(0<len(specs)<=4096 and sum(b-a for a,b in specs)<=64<<20,"Choose up to 64 MiB of ranges")
    buffers=[bytearray()for _ in specs]
    # Sweep sorted intervals, including overlapping or repeated requests.
    upcoming=sorted(range(len(specs)),key=lambda i:specs[i][0],reverse=True)
    active=set()
    def write(pos,data):
        end=pos+len(data)
        while upcoming and specs[upcoming[-1]][0]<end:active.add(upcoming.pop())
        for i in tuple(active):
            a,b=specs[i]
            buffers[i].extend(data[max(0,a-pos):min(len(data),b-pos)])
            if b<=end:active.remove(i)
    info=_reader(source,delta,reverse,sha256,write)
    require(all(len(t)==b-a for t,(a,b)in zip(buffers,specs)),"Range exceeds output")
    return info,[bytes(t)for t in buffers]


def _description(p):
    return dict(size=p.stat().st_size,sha256=hashfile(p))


def _keys(files):
    import unicodedata
    seen=set()
    dirs={}
    for key in sorted(files):
        raw=relative(key).split("/")
        parts=[unicodedata.normalize("NFC",s).casefold()for s in raw]
        name="/".join(parts)
        require(name not in dirs and name not in seen,"File or directory name collision")
        for i in range(1,len(parts)):
            part="/".join(parts[:i])
            real="/".join(raw[:i])
            require(part not in seen and dirs.setdefault(part,real)==real,"Ambiguous folder")
        seen.add(name)


def seal(project,revision,baked,output):
    """Make a transport set from a verified native bake, preserving additions and removals.

    Each changed file has an independent .nwd transformation. Untouched files
    need only their hashes. The index also records the receipt fingerprint.
    """
    from .carry import _check_baked
    project.verify_base()
    receipt,model=_check_baked(project,revision,baked)
    a,b=project.model,model
    dst=Path(output).resolve()
    require(not dst.is_relative_to(project.root)and not dst.is_relative_to(Path(baked).resolve())
            and (a.entry or not dst.is_relative_to(a.root)),"Keep the delivery separate")
    def recheck():
        project.verify_base()
        require(receipt==_check_baked(project,revision,baked)[0],"Changed bake during export")
    return _pack(a,b,receipt,output,recheck=recheck)


def _pack(a,b,receipt,output,*,recheck=None):
    """Seal a pair of independently checked models without publishing the containing bake."""
    revision=receipt["revision"]
    _keys(a.files)
    _keys(b.files)
    with publish_dir(output)as tmp:
        rows=[]
        blank=tmp/".empty"
        blank.touch(exist_ok=False)
        for index,key in enumerate(sorted(a.files.keys()|b.files.keys())):
            left=a.files.get(key)
            right=b.files.get(key)
            info=dict(path=key,before=_description(left)if left else None,after=_description(right)if right else None)
            if info["before"]!=info["after"]:
                name=f"{index:08d}.nwd"
                rec=build_delta(left or blank,right or blank,tmp/name,revision=revision)
                for side,val in (("before",left),("after",right)):
                    require(rec[side]==(info[side]["sha256"]if val else EMPTY),"Model changed while sealing")
                info.update(patch=name,sha256=rec["sha256"],bytes=rec["bytes"])
            rows.append(info)
        blank.unlink()
        if recheck is not None:recheck()
        from .common import digest
        index=dict(type="workshop.delivery.v1",base=receipt["base"],revision=revision,status=receipt["status"],
                   receipt=digest(receipt),source=a.entry,target=b.entry,files=rows)
        json_new(tmp/"delivery.json",index)
        return dict(revision=revision,status=receipt["status"],files=len(rows),
                    changed=sum("patch"in r for r in rows),bytes=sum(r.get("bytes",0)for r in rows),
                    sha256=hashfile(tmp/"delivery.json"))


def _index(folder,sha256):
    path=inside(folder,"delivery.json")
    if sha256 is not None:require(check_digest(sha256)==hashfile(path),"Incorrect delivery index pin")
    index=load(path)
    keys(index,["type","base","revision","status","receipt","source","target","files"])
    if sha256 is not None:require(sha256==hashfile(path),"Changed delivery index")
    for k in ("base","revision","receipt"):check_digest(index[k])
    rows=index["files"]
    require(index["type"]=="workshop.delivery.v1"and index["status"]in ("storage-only","graded")
            and type(rows)is list and rows,"Invalid delivery index")
    seen=set()
    for i,row in enumerate(rows):
        keys(row,["path","before","after"],["patch","sha256","bytes"])
        key=relative(row["path"])
        require(key not in seen and not(row["before"]is row["after"]is None),"Invalid repeated or empty file")
        seen.add(key)
        for side in ("before","after"):
            x=row[side]
            if x is not None:
                keys(x,["size","sha256"])
                as_int(x["size"],"size",0,MAX)
                check_digest(x["sha256"])
        if row["before"]!=row["after"]:
            require(row.get("patch")==f"{i:08d}.nwd","Missing delivery patch")
            check_digest(row["sha256"])
            require(inside(folder,row["patch"]).stat().st_size==as_int(row["bytes"],"patch bytes"),"Wrong patch size")
        else:require(len(row)==3,"Unexpected delivery patch")
    for field,side in (("source","before"),("target","after")):
        names={r["path"]for r in rows if r[side]is not None}
        require(names and (index[field]==""or index[field]in names),"Missing model entry")
        _keys(names)
    return index


def install(source,folder,output,*,sha256,reverse=False):
    """Reconstruct a model into an empty destination using a pinned delivery index.

    Pass a directory for a multi-file source. Only declared files are read,
    and only target files are copied. Output paths remain relative to the new
    destination. No input code or model runtime is loaded.
    """
    require(type(reverse)is bool,"Choose forward or reverse")
    index=_index(folder,check_digest(sha256))
    src=Path(source).absolute()
    require(not is_link(src),"Choose unlinked source")
    entry=index["source"if reverse else"target"]
    before,after=("after","before")if reverse else ("before","after")
    source_count=sum(r[before]is not None for r in index["files"])
    single=src.is_file()
    require((single and source_count==1)or src.is_dir(),"Use the source model folder for multiple files")
    require(not Path(output).resolve().is_relative_to(src.resolve())and
            not Path(output).resolve().is_relative_to(Path(folder).resolve()),"Choose a separate output")
    with publish_dir(output)as tmp,tempfile.TemporaryDirectory(dir=tmp.parent,prefix=".nw-check-")as scratch:
        blank=Path(scratch)/"empty"
        blank.touch()
        for i,row in enumerate(index["files"]):
            key=row["path"]
            path=blank if row[before]is None else src if single else inside(src,key)
            if row[before]is not None:require(_description(path)==row[before],"Starting file mismatch")
            dest=tmp/key if row[after]is not None else Path(scratch)/str(i)
            dest.parent.mkdir(exist_ok=True,parents=True)
            if "patch"in row:
                apply_delta(path,inside(folder,row["patch"]),dest,reverse=reverse,
                            sha256=row["sha256"],revision=index["revision"])
            else:
                with path.open("rb")as a,dest.open("xb")as b:
                    shutil.copyfileobj(a,b,LIMIT)
                    sync_file(b)
            want=row[after]if row[after]is not None else dict(size=0,sha256=EMPTY)
            require(_description(dest)==want,"Wrong reconstructed file")
    return dict(revision=index["revision"],entry=entry,reverse=reverse,
                files=sum(r[after]is not None for r in index["files"]))
