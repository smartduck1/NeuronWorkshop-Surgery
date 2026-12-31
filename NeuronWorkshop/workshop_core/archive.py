"""A reversible, format-agnostic journal for structural edits.

Record the files produced by any training or conversion tool. Chunks with
the same hash are reused, including across renamed files and shard boundaries
where chunk boundaries align. Other chunks are paired, padded, XORed and
compressed. Restore an ancestor using the exported tree and journal alone.
File contents and relative paths are preserved. File modes, symlinks and
empty directories are outside this format. No input code is imported.
"""
from __future__ import annotations
from . import partition

import hashlib
from pathlib import Path
import zlib
import tempfile
import unicodedata

from .common import (require,relative,inside,is_link,as_int,check_digest,keys,
                     digest,sha,load,canonical,json_new,write_new,publish_dir,sync_file,
                     name_ok,hashfile)
from .history import ROOT,_xor

MAX=2<<20
MIN=256<<10
TYPE="workshop.artifacts.v1"
FORMAT="sha256-anchor1"
_SCHEMA=digest({"kind":TYPE,"format":FORMAT})


def _blocks(f):
    """Resynchronize on a short content marker after an insertion or deletion."""
    data=b""
    while True:
        if len(data)<MAX:
            data+=f.read(MAX-len(data))
        if not data:break
        # Bounds also apply to low-entropy or adversarial files.
        pos=data.find(b"\x3c\xbd",MIN-2)
        size=len(data) if pos<0 else pos+2
        yield data[:size]
        data=data[size:]


def _multiset(snapshot):
    """Return hash to deterministic file location, offset and size."""
    locations={}
    keys(snapshot,["entry","files","format"])
    files=snapshot["files"]
    require(snapshot["format"]==FORMAT and type(files)is dict and files,"Invalid archive layout")
    require(snapshot["entry"]=="" or
            (snapshot["entry"] in files and len(files)==1 and "/" not in snapshot["entry"]),
            "Invalid entry point")
    used=set()
    dirs={}
    for name in sorted(files):
        relative(name)
        path=unicodedata.normalize("NFC",name).casefold()
        parts=path.split("/")
        require(path not in used and path not in dirs,"Duplicate or case-folded file name")
        for j in range(1,len(parts)):
            prefix="/".join(parts[:j])
            orig="/".join(name.split("/")[:j])
            require(prefix not in used and dirs.setdefault(prefix,orig)==orig,"Ambiguous directory")
        used.add(path)
        row=files[name]
        keys(row,["size","sha","chunks"])
        as_int(row["size"])
        check_digest(row["sha"])
        require(type(row["chunks"])is list,"Invalid chunk list")
        pos=0
        for item in row["chunks"]:
            require(type(item)is list and len(item)==2,"Invalid chunk")
            k,n=item
            as_int(n,"chunk length",1,MAX)
            prior=locations.setdefault(check_digest(k),(name,pos,n))
            require(n==prior[2],"One chunk has contradictory lengths")
            pos+=n
        require(pos==row["size"],"Declared file size differs from chunk list")
    return locations


def _files(base):
    require(not is_link(base)and(base.is_file()or base.is_dir()),"Choose a model file or a directory")
    if base.is_file():
        return base.parent,base.name,{relative(base.name):base}
    files={}
    def walk(folder):
        for path in sorted(folder.iterdir()):
            require(not is_link(path),"Linked model files are not supported")
            k=relative(path.relative_to(base).as_posix())
            if path.is_dir():
                walk(path)
            else:
                require(path.is_file(),"Non-file content in model")
                files[k]=path
    walk(base)
    return base,"",files


class Artifact:
    def __init__(self,path):
        path=Path(path).absolute()
        require(not is_link(path),"Refusing linked source")
        self.path=path.resolve(strict=True)
        self.root,self.entry,self.files=_files(self.path)

    def schema(self):return _SCHEMA

    def snapshot(self):
        folder,entry,files=_files(self.path)
        out=dict(format=FORMAT,entry=entry,files={})
        for name,p in sorted(files.items()):
            h=hashlib.sha256()
            size=0
            chunks=[]
            with inside(folder,name).open("rb")as f:
                for b in _blocks(f):
                    h.update(b)
                    size+=len(b)
                    chunks.append([sha(b),len(b)])
            out["files"][name]=dict(size=size,sha=h.hexdigest(),chunks=chunks)
        _multiset(out)
        return out


def _pairs(left,right):
    """Prefer chunks at the same coordinate, then similarly sized replacements."""
    removed=left.keys()-right.keys()
    added=right.keys()-left.keys()
    index={right[k][:2]:k for k in added}
    matches=[]
    for a in sorted(removed):
        b=index.get(left[a][:2])
        if b is not None:
            matches.append((a,b))
    for a,b in matches:
        removed.remove(a)
        added.remove(b)
        yield a,b
    from itertools import zip_longest
    yield from zip_longest(sorted(removed,key=lambda k:(left[k][2],k)),
                           sorted(added,key=lambda k:(right[k][2],k)))


def _plain(source,row,k):
    if k is None:return b""
    path,offset,length=row
    with inside(source.root,path).open("rb")as f:
        f.seek(offset)
        data=f.read(length)
    require(len(data)==length and sha(data)==k,"Source changed while reading an archive chunk")
    return data


def _decode(path,n,expected):
    require(path.stat().st_size<=MAX+65536,"Oversized archive payload")
    raw=path.read_bytes()
    require(sha(raw)==expected,"Damaged archive payload")
    decoder=zlib.decompressobj()
    buf=decoder.decompress(raw,n+1)
    require(len(buf)==n and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
            "Invalid delta stream")
    return buf


class _Resolver:
    """Use only the recipes of the requested lineage, with bounded memory per chunk."""
    def __init__(self,archive,source,snapshot,chain,reverse=False):
        self.archive=archive
        self.source=source
        self.steps={}
        locations=_multiset(snapshot)
        states={key:(location,None)for key,location in locations.items()}
        for rev,record in reversed(chain) if reverse else chain:
            lhs,rhs=("right","left")if reverse else("left","right")
            # Copy the old references before adding any new objects.
            prior=dict(states)
            for item in record["changes"]:
                k,new=item[lhs],item[rhs]
                if k is not None:states.pop(k)
                if new is None:continue
                old=prior[k] if k else (None,None)
                tag=(rev,new)
                self.steps[tag]=(item,old,k,new,rhs)
                states[new]=(None,tag)
        self.states=states

    def read(self,key):
        if key is None:return b""
        stack=[]
        loc,tag=self.states[key]
        target=key
        while tag is not None:
            item,(loc,tag),a,b,rhs=self.steps[tag]
            stack.append((item,a,b,rhs))
            target=a
        value=_plain(self.source,loc,target)
        for item,a,b,rhs in reversed(stack):
            n=max(item["left_size"],item["right_size"])
            data=_decode(self.archive.payload(item["blob"]),n,item["blob"])
            full=_xor(value.ljust(n,b"\x00"),data)
            length=item[rhs+"_size"]
            value=full[:length]
            require(not any(full[length:])and sha(value)==b,"Incorrect archive endpoint")
        return value

    def restore(self,snap,dest):
        require(self.states.keys()==_multiset(snap).keys(),"Reconstruction layout mismatch")
        dest=Path(dest)
        dest.mkdir(parents=True,exist_ok=False)
        for name,row in sorted(snap["files"].items()):
            path=inside(dest,name,file=False)
            path.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256()
            with path.open("xb")as f:
                for key,n in row["chunks"]:
                    data=self.read(key)
                    require(len(data)==n,"Invalid archive chunk size")
                    h.update(data)
                    f.write(data)
                sync_file(f)
            require(h.hexdigest()==row["sha"],"Incorrect reconstructed file")
        fresh=Artifact(dest/snap["entry"] if snap["entry"]else dest)
        require(fresh.snapshot()==snap,"Rebuilt artifact differs from manifest")
        return fresh


class ArchiveLog:
    def __init__(self,folder):
        root=Path(folder).absolute()
        require(root.is_dir() and not is_link(root),"Invalid archive journal")
        self.root=root.resolve()
        init=load(inside(self.root,"archive.json"),limit=512<<20)
        keys(init,["type","base","id"])
        self.initial=init["base"]
        self.base_id=digest(self.initial)
        require(init["type"]==TYPE and self.base_id==init["id"],"Archive base digest mismatch")
        _multiset(self.initial)

    def payload(self,key,*,new=False):
        return inside(self.root,"blobs/"+check_digest(key),file=not new)

    def path(self,revision):
        seen=set()
        chain=[]
        while revision!=ROOT:
            check_digest(revision)
            require(revision not in seen,"Cycle in archive journal")
            seen.add(revision)
            rec=load(inside(self.root,"revisions/"+revision+"/record.json"),limit=512<<20)
            keys(rec,["type","base","parent","label","after","changes"],["exclude","validation"])
            partition.verify(rec)
            require(rec["type"]==TYPE and rec["base"]==self.base_id and
                    digest(rec)==revision,"Damaged structural revision")
            name_ok(rec["label"])
            chain.append((revision,rec))
            revision=rec["parent"]
        chain.reverse()
        prev=self.initial
        for _,rec in chain:
            nxt=rec["after"]
            old,new=_multiset(prev),_multiset(nxt)
            require(nxt!=prev and isinstance(rec["changes"],list),"No structural change")
            pairs=list(_pairs(old,new))
            require(len(pairs)==len(rec["changes"]),"Unpaired archive deltas")
            for (a,b),item in zip(pairs,rec["changes"]):
                keys(item,["left","right","left_size","right_size","blob"])
                check_digest(item["blob"])
                require(a==item["left"] and b==item["right"] and
                    as_int(item["left_size"])==(old[a][2]if a else 0) and
                    as_int(item["right_size"])==(new[b][2]if b else 0),"Invalid archive delta manifest")
            prev=nxt
        return chain

    def snapshot(self,revision):
        steps=self.path(revision)
        return steps[-1][1]["after"] if steps else self.initial

    def list(self,*,deep=False):
        out=[]
        for d in sorted(inside(self.root,"revisions",file=False).iterdir()):
            if d.name.startswith("."):continue
            chain=self.path(d.name)
            rec=chain[-1][1]
            if deep:
                for e in rec["changes"]:
                    _decode(self.payload(e["blob"]),max(e["left_size"],e["right_size"]),e["blob"])
            out.append(dict(revision=d.name,parent=rec["parent"],label=rec["label"],
                chunks=len(rec["changes"]),depth=len(chain),**partition.counts(chain)))
        return out


def _outside(source,dest):
    path=Path(dest).resolve()
    require(not source.path.is_relative_to(path)and not path.is_relative_to(source.path),
            "Keep models, journal and output in separate locations")


class ArchiveProject:
    """Store changes from any runtime that writes normal files, including graphs and vocabularies."""
    trusted=False
    def __init__(self,base,folder,*,create=True):
        self.model=Artifact(base)
        _outside(self.model,folder)
        self.root=Path(folder).absolute()
        snapshot=self.model.snapshot()
        if not self.root.exists():
            require(create,"No archive here")
            with publish_dir(self.root)as d:
                (d/"revisions").mkdir()
                (d/"blobs").mkdir()
                write_new(d/"archive.json",canonical(dict(type=TYPE,base=snapshot,id=digest(snapshot))))
        self.ledger=ArchiveLog(self.root)
        self.root=self.ledger.root
        self.base_id=self.ledger.base_id
        require(self.ledger.initial==snapshot,"Source differs from archive base")

    def verify_base(self):
        require(self.model.snapshot()==self.ledger.initial,"Original artifact changed")

    def logical_id(self,revision):
        return digest(self.ledger.snapshot(revision))

    def _reader(self,revision):
        return _Resolver(self.ledger,self.model,self.ledger.initial,self.ledger.path(revision))

    def _blob(self,data):
        key=sha(data)
        dest=self.ledger.payload(key,new=True)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".blob-")as staging:
                tmp=Path(staging)/"content"
                write_new(tmp,data)
                try:
                    from .common import publish_file
                    publish_file(tmp, dest)
                except FileExistsError:pass
        require(hashfile(self.ledger.payload(key))==key,"Damaged or conflicting stored chunk")
        return key

    def stage(self,candidate,*,parent=ROOT,label="structural edit",exclude=None,validation=None):
        """Record files created by a trusted external editor. The source is never modified."""
        name_ok(label)
        self.verify_base()
        artifact=Artifact(candidate)
        _outside(artifact,self.root)
        prev=self.ledger.snapshot(parent)
        after=artifact.snapshot()
        require(prev!=after,"No structural change")
        left,right=_multiset(prev),_multiset(after)
        history=self._reader(parent)
        changes=[]
        for a,b in _pairs(left,right):
            old=history.read(a)
            new=_plain(artifact,right.get(b),b)
            n=max(len(old),len(new))
            delta=zlib.compress(_xor(old.ljust(n,b"\x00"),new.ljust(n,b"\x00")),level=3)
            changes.append(dict(left=a,right=b,left_size=len(old),right_size=len(new),blob=self._blob(delta)))
        self.verify_base()
        require(artifact.snapshot()==after,"Candidate changed during capture")
        record=dict(type=TYPE,base=self.base_id,parent=parent,label=label,after=after,changes=changes)
        partition.bind(record,exclude,validation)
        rev=digest(record)
        dest=inside(self.root,"revisions/"+rev,file=False)
        if dest.exists():
            self.ledger.path(rev)
        else:
            with publish_dir(dest)as tmp:
                write_new(tmp/"record.json",canonical(record))
        return rev

    def compare(self,earlier,later):
        a,b=[self.ledger.snapshot(k)["files"] for k in (earlier,later)]
        return dict(before=earlier,after=later,added=sorted(b.keys()-a.keys()),
                    removed=sorted(a.keys()-b.keys()),modified=sorted(k for k in a.keys()&b.keys()if a[k]!=b[k]))

    def verify(self,revision):
        self.verify_base()
        chain=self.ledger.path(revision)
        for rev,record in chain:
            for item in record["changes"]:
                key=item["blob"]
                _decode(self.ledger.payload(key),max(item["left_size"],item["right_size"]),key)
        snap=self.ledger.snapshot(revision)
        reader=self._reader(revision)
        for row in snap["files"].values():
            h=hashlib.sha256()
            for k,_ in row["chunks"]:h.update(reader.read(k))
            require(h.hexdigest()==row["sha"],"Incorrect archive reconstruction")
        return dict(base=self.base_id,revision=revision,model_id=digest(snap),files=len(snap["files"]))

    def _materialize(self,revision,directory):
        return self._reader(revision).restore(self.ledger.snapshot(revision),directory)

    def _check_materialized(self,fresh,snapshot):
        require(fresh.snapshot()==snapshot and (not fresh.entry or len(list(fresh.root.iterdir()))==1),
                "Runtime modified checkpoint data")

    def bake(self,revision,output,*,weights_only=False,evidence=None,replay=None,recovery=False):
        """Write ordinary files without runtime patches. Recheck graph behavior with a trusted runner."""
        require(type(recovery)is bool,"Choose whether to include private recovery data")
        require(revision!=ROOT and type(weights_only)is bool and weights_only==(evidence is None),
            "Supply a revision and passing evidence or explicitly choose an ungraded export")
        _outside(self.model,output)
        require(not Path(output).resolve().is_relative_to(self.root),"Choose a destination outside history")
        lineage=[rev for rev,_ in self.ledger.path(revision)]
        logical=self.logical_id(revision)
        verified=None
        if evidence is not None:
            from .evaluation import verify_evidence
            verified=verify_evidence(evidence,self.base_id,revision)
            partition.guard(self.ledger,revision,verified["panel"])
            require(verified["lineage"]==[ROOT,*lineage]and verified["tensor_id"]==logical and
                    verified["schema"]==_SCHEMA,"Archive does not match evidence")
        self.verify(revision)
        with publish_dir(output) as tmp:
            result=self._materialize(revision,tmp/"model")
            if replay is not None:
                expected=result.snapshot()
                require(replay(result.path)is True,"Export failed replay")
                self._check_materialized(result,expected)
            snapshot=result.snapshot()
            require(digest(snapshot)==logical,"Runtime modified model files")
            self.verify_base()
            record=dict(type=TYPE,base=self.base_id,revision=revision,lineage=lineage,
                entry=result.entry,snapshot=snapshot,model_id=logical,
                status="storage-only"if weights_only else"graded",runtime_replay=replay is not None,
                evidence=digest(verified)if verified is not None else None)
            from .consensus import attach
            attach(record,replay)
            write_new(tmp/"receipt.json",canonical(record))
            if recovery:
                from .rescue import _attach
                _attach(self,result,tmp,record)
        return record


def verify_archive(folder):
    data=load(inside(folder,"receipt.json"),limit=512<<20)
    keys(data,["type","base","revision","lineage","entry","snapshot","model_id","status","runtime_replay","evidence"],["tests"])
    from .consensus import validate_receipt
    validate_receipt(data)
    require(data["type"]==TYPE and data["entry"]==data["snapshot"]["entry"]and
            digest(data["snapshot"])==data["model_id"],"Invalid archive receipt")
    _multiset(data["snapshot"])
    check_digest(data["base"])
    check_digest(data["revision"])
    require(isinstance(data["lineage"],list)and data["lineage"] and data["lineage"][-1]==data["revision"]
            and all(check_digest(k)for k in data["lineage"]) and len(set(data["lineage"]))==len(data["lineage"]),
            "Invalid archive ancestry")
    require(data["status"]in ("storage-only","graded")and type(data["runtime_replay"])is bool and
            (data["evidence"]is None if data["status"]=="storage-only" else check_digest(data["evidence"])),
            "Invalid archive grading metadata")
    root=inside(folder,"model",file=False)
    path=inside(root,data["entry"])if data["entry"]else root
    fresh=Artifact(path)
    require(fresh.snapshot()==data["snapshot"],"Modified artifact")
    if data["entry"]:require(len(list(root.iterdir()))==1,"Unrecorded files in export")
    return data,fresh


def undo_archive(folder,history,output,*,to=ROOT):
    """Restore any ancestor to a fresh folder without the original source files."""
    archive=ArchiveLog(history)
    receipt,fresh=verify_archive(folder)
    _outside(fresh,output)
    require(not Path(output).resolve().is_relative_to(archive.root),"Keep output outside the archive")
    chain=archive.path(receipt["revision"])
    lineage=[k for k,_ in chain]
    require(archive.base_id==receipt["base"]and lineage==receipt["lineage"] and
            archive.snapshot(receipt["revision"])==receipt["snapshot"],"Export and archive disagree")
    require(to in [ROOT,*lineage],"Choose an ancestor of this export")
    reverse=chain[([ROOT,*lineage]).index(to):]
    reader=_Resolver(archive,fresh,receipt["snapshot"],reverse,reverse=True)
    snap=archive.snapshot(to)
    with publish_dir(output)as tmp:
        target=reader.restore(snap,tmp/"model")
        result=dict(type=TYPE,restored=to,entry=target.entry,model_id=digest(snap))
        json_new(tmp/"restored.json",result)
    return result
