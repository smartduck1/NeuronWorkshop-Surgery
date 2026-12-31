"""Append-only weight revisions with lossless reversible storage and deferred baking.

A revision stores compressed XOR streams over the stored bytes, including BF16
rounding and quantized block headers. One operation in either direction restores
the intended bytes. Every stream is bound to both endpoints and its parent.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import zlib
import numpy as np

from .common import (as_int, check_digest, digest, hashfile, inside, is_link, json_new,
                     keys, load, name_ok, publish_dir, require, sha, sync_file)
from .formats import open_model
from . import streaming, partition
from .edits import Inputs, edits_by_tensor, edit_tensor

BLOCK=1<<20
ROOT="base"


def _xor(a,b):
    return np.bitwise_xor(np.frombuffer(a,"u1"),np.frombuffer(b,"u1")).tobytes()


def _store(path,old,new):
    require(len(old)==len(new),"Physical tensor size changed")
    compressor=zlib.compressobj(level=6)
    with path.open("xb")as f:
        for i in range(0,len(old),BLOCK):
            f.write(compressor.compress(_xor(old[i:i+BLOCK],new[i:i+BLOCK])))
        f.write(compressor.flush())
        sync_file(f)
    return dict(xor=hashfile(path),bytes=len(old),before=sha(old),after=sha(new))


def _distinct(model,output):
    dest=Path(output).resolve()
    if not model.entry:
        require(not dest.is_relative_to(model.path),"Output belongs outside the source model")
    require(not any(f==dest or f.is_relative_to(dest) for f in model.files.values()),
            "Output must be distinct from the original files")


class _Overlay(Mapping):
    """Resolve one tensor at a time. Revisions cannot supply executable callbacks."""
    def __init__(self,ledger,model,steps,reverse=False):
        self.ledger,self.model,self.reverse=ledger,model,reverse
        self.by_name={}
        for rev,record in (reversed(steps) if reverse else steps):
            for i,row in enumerate(record["changes"]):
                name=row["name"]
                slot=model.slot(name)
                require(slot.size==row["bytes"],"Incompatible tensor layout")
                self.by_name.setdefault(name,[]).append((rev,i,row))
    def __len__(self):
        return len(self.by_name)
    def __iter__(self):
        return iter(self.by_name)
    def __contains__(self,key):
        return key in self.by_name
    def blocks(self,key):
        return streaming.chunks(self,key)
    def __getitem__(self,key):
        if key not in self.by_name:
            raise KeyError(key)
        return b"".join(self.blocks(key))
    def resolve(self,key):
        return self[key] if key in self else self.model.raw(key)


class Ledger:
    def __init__(self,folder):
        self.root=Path(folder).absolute()
        require(self.root.is_dir() and not is_link(self.root),"Invalid history directory")
        self.root=self.root.resolve()
        data=load(inside(self.root,"history.json"))
        keys(data,["type","snapshot","id"])
        require(data["type"]=="workshop.history.v1" and digest(data["snapshot"])==data["id"],
                "Corrupt base identity")
        self.initial=data["snapshot"]
        self.base_id=data["id"]

    def payload(self,rev,i):
        return inside(self.root,f"revisions/{check_digest(rev)}/{as_int(i)}.xor")

    def read(self,rev):
        check_digest(rev)
        record=load(inside(self.root,f"revisions/{rev}/record.json"))
        require(digest(record)==rev,"Revision manifest digest mismatch")
        keys(record,["type","parent","base","label","changes","limits"],["exclude","validation"])
        partition.verify(record)
        require(record["type"]=="workshop.revision.v1" and record["base"]==self.base_id,
                "Revision belongs to another checkpoint")
        if record["parent"]!=ROOT:
            check_digest(record["parent"])
        name_ok(record["label"])
        changes=record["changes"]
        require(isinstance(changes,list) and changes,"Missing changes")
        names=set()
        for row in changes:
            keys(row,["name","ops","metrics","bytes","before","after","xor"])
            name=name_ok(row["name"])
            require(name not in names,"Duplicate revision tensor")
            names.add(name)
            as_int(row["bytes"],"tensor length",1)
            for k in ("before","after","xor"):
                check_digest(row[k])
            require(row["before"]!=row["after"],"Empty revision")
        return record

    def path(self,revision):
        seen=set()
        chain=[]
        require(isinstance(revision,str),"Pass the revision ID string")
        while revision!=ROOT:
            require(revision not in seen,"Cycle in history")
            seen.add(revision)
            item=self.read(revision)
            chain.append((revision,item))
            revision=item["parent"]
        return list(reversed(chain))

    def list(self,*,deep=False):
        folder=inside(self.root,"revisions",file=False)
        require(folder.is_dir(),"Missing revisions folder")
        rows=[]
        for f in sorted(folder.iterdir()):
            if f.name.startswith("."):
                continue
            data=self.read(f.name)
            chain=self.path(f.name)
            if deep:
                for i,row in enumerate(data["changes"]):
                    require(hashfile(self.payload(f.name,i))==row["xor"],"Revision checksum mismatch")
            rows.append(dict(id=f.name,parent=data["parent"],label=data["label"],
                             depth=len(chain),tensors=len(data["changes"]),**partition.counts(chain),
                             changed=sum(r["metrics"]["changed"] for r in data["changes"])))
        return sorted(rows,key=lambda x:(x["depth"],x["label"],x["id"]))


class Project:
    """Bind a checkpoint to a reusable history folder. No model object is modified."""

    def __init__(self,base,folder,*,trusted=False,create=True):
        self.model=open_model(base,trusted=trusted)
        self.trusted=trusted
        path=Path(folder).absolute()
        _distinct(self.model,path)
        from .resident import _stamp
        self.source_stamp=_stamp(self.model)
        snapshot=self.model.snapshot()
        require(self.source_stamp==_stamp(self.model),"Model changed during opening")
        if create and not path.exists():
            with publish_dir(path) as tmp:
                (tmp/"revisions").mkdir()
                json_new(tmp/"history.json",dict(type="workshop.history.v1",snapshot=snapshot,id=digest(snapshot)))
        self.ledger=Ledger(path)
        self.root=self.ledger.root
        self.base_id=self.ledger.base_id
        require(snapshot==self.ledger.initial,"Base checkpoint, layout or sidecars do not match history")

    def verify_base(self):
        current=open_model(self.model.path,trusted=self.trusted)
        require(current.snapshot()==self.ledger.initial,"The base model changed during this session")

    def overlay(self,revision):
        return _Overlay(self.ledger,self.model,self.ledger.path(revision))

    def read(self,name,revision=ROOT):
        slot=self.model.slot(name)
        return slot.decode(self.overlay(revision).resolve(name)).copy()

    def window(self,name,index=0,count=32,*,revision=ROOT,against=ROOT,**options):
        """Preview selected coefficients and compare them to a different branch."""
        from .window import sample
        return sample(self,name,index,count,revision=revision,against=against,**options)

    def stage(self,recipe,*,parent=ROOT,source_dir=None,validate=None):
        """Accept an in-memory recipe or a JSON path. Return an immutable revision ID."""
        if isinstance(recipe,(str,Path)):
            file=Path(recipe).resolve(strict=True)
            recipe=load(file)
            if source_dir is None:
                source_dir=file.parent
        return self.stage_many([recipe],parent=parent,source_dir=source_dir,validate=validate)[0]

    def stage_many(self,recipes,*,parent=ROOT,source_dir=None,validate=None):
        """Prepare independent siblings with shared decoding. Return revision IDs in input order.

        Supply a nonempty list of recipe objects or a JSON file containing the
        list. All file references share one source directory. Numerical guards
        and validation callbacks must pass before any new revision is published.
        Each published revision is atomic. An interrupted commit may leave an
        initial set of complete siblings. Re-running identical input is safe.
        """
        from collections import defaultdict
        import tempfile
        from .edits import verify_binding

        if isinstance(recipes,(str,Path)):
            file=Path(recipes).resolve(strict=True)
            recipes=load(file)
            if source_dir is None:source_dir=file.parent
        require(type(recipes)in (list,tuple)and recipes,"Supply a list of independent recipes")
        prior=self.overlay(parent)
        inputs=Inputs(source_dir if source_dir is not None else Path.cwd(),trusted=self.trusted)
        folder=inside(self.root,"revisions",file=False)
        with tempfile.TemporaryDirectory(prefix=".staging-",dir=folder) as d:
            records=[]
            tasks=defaultdict(list)
            for index,recipe in enumerate(recipes):
                groups=edits_by_tensor(recipe)
                verify_binding(self,parent,recipe)
                scratch=Path(d)/str(index)
                scratch.mkdir()
                changes=[]
                record=dict(type="workshop.revision.v1",base=self.base_id,parent=parent,
                            label=recipe.get("label","experiment"),changes=changes,limits=recipe.get("limits",{}))
                partition.bind(record,recipe.get("exclude"),recipe.get("validation"))
                records.append((record,scratch))
                for i,(name,ops)in enumerate(sorted(groups.items())):
                    self.model.slot(name)
                    change=dict(name=name,ops=[dict(op=o["op"],label=o.get("label",""))for o in ops])
                    changes.append(change)
                    tasks[name].append((change,(scratch/f"{i}.xor",ops,inputs,record["limits"])))
            for name,entries in tasks.items():
                slot=self.model.slot(name)
                streamed=[]
                old=None
                for change,job in entries:
                    path,ops,_,limits=job
                    if streaming.can_stream(slot,ops):
                        streamed.append((change,job))
                        continue
                    if old is None:old=prior.resolve(name)
                    new,metrics=edit_tensor(slot,old,ops,inputs,limits)
                    change.update(metrics=metrics,**_store(path,old,new))
                    del new
                del old
                for start in range(0,len(streamed),64):
                    batch=streamed[start:start+64]
                    results=streaming.stage_many(prior,slot,[job for _,job in batch])
                    for (change,_),(stored,metrics)in zip(batch,results,strict=True):
                        change.update(metrics=metrics,**stored)
            inputs.verify()
            self.verify_base()
            if validate is not None:
                from .pending import approve
                for record,scratch in records:
                    approve(self,parent,record,scratch,validate)
                inputs.verify()
            # Validate all siblings and existing destinations before publishing the first.
            ids=[]
            for record,scratch in records:
                rev=digest(record)
                if (folder/rev).exists():
                    self.ledger.read(rev)
                    for i,x in enumerate(record["changes"]):
                        require(hashfile(self.ledger.payload(rev,i))==x["xor"],"Damaged existing revision")
                ids.append(rev)
            for rev,(record,scratch)in zip(ids,records,strict=True):
                self._commit(folder,rev,record,scratch)
        return ids

    def _commit(self,folder,rev,record,scratch):
        dest=folder/rev
        if dest.exists():
            self.ledger.read(rev)
            for i,x in enumerate(record["changes"]):
                require(hashfile(self.ledger.payload(rev,i))==x["xor"],"Damaged existing revision")
            return
        with publish_dir(dest)as stage:
            for i,x in enumerate(record["changes"]):
                file=stage/f"{i}.xor"
                (scratch/file.name).rename(file)
                require(hashfile(file)==x["xor"],"Error saving revision")
            json_new(stage/"record.json",record)

    def verify(self,revision):
        self.verify_base()
        overlay=self.overlay(revision)
        return dict(base=self.base_id,revision=revision,
                    tensors={name:streaming.checksum(overlay,name) for name in overlay})

    def compare(self,earlier,later):
        l,r=self.overlay(earlier),self.overlay(later)
        rows=[]
        for name in sorted(l.keys()|r.keys()):
            result=streaming.difference(l,r,name)
            if result is not None:
                rows.append(result)
        return dict(before=earlier,after=later,tensors=rows)

    def _materialize(self,revision,directory):
        overlay=self.overlay(revision)
        directory=Path(directory)
        directory.mkdir(parents=True,exist_ok=False)
        self.model.write(directory,overlay)
        fresh=open_model(directory/self.model.entry,trusted=self.trusted)
        self.model.verify_copy(fresh,overlay)
        return fresh

    def _check_materialized(self,fresh,snapshot):
        current=open_model(fresh.path,trusted=self.trusted)
        require(current.snapshot()==snapshot,"Runtime modified checkpoint data")
        _check_files(current)

    def bake(self,revision,output,*,weights_only=False,evidence=None,replay=None,recovery=False):
        """Finalize one branch into real model storage. No adapter, loader or edit log is needed to run it.

        The caller explicitly chooses ungraded export or supplies a matching passed evaluation.
        A replay callback may additionally check the fully re-opened model before publication.
        """
        require(type(recovery)is bool,"Choose whether to include private recovery data")
        require(revision!=ROOT,"Select a revision to bake")
        require(type(weights_only)is bool and weights_only==(evidence is None),
                "Supply passing evidence or explicitly request a weights-only export")
        _distinct(self.model,output)
        require(not Path(output).resolve().is_relative_to(self.root),
                "Keep baked models separate from history")
        self.verify_base()
        verified=None
        if evidence is not None:
            from .evaluation import verify_evidence
            verified=verify_evidence(evidence,self.base_id,revision)
            partition.guard(self.ledger,revision,verified["panel"])
            require(verified["lineage"]==[ROOT]+[k for k,_ in self.ledger.path(revision)],
                    "Evaluation does not include every ancestor")
        with publish_dir(output) as tmp:
            fresh=self._materialize(revision,tmp/"model")
            baked=fresh.snapshot()
            if verified is not None:
                require(verified["schema"]==fresh.schema(),"Evaluation used another model layout")
                require(verified["tensor_id"]==self.logical_id(revision),
                        "Evaluation used different weight storage")
            if replay is not None:
                require(replay(fresh.path) is True,"Baked runtime check did not pass")
                self._check_materialized(fresh,baked)
            _check_files(fresh)
            self.verify_base()
            receipt=dict(type="workshop.bake.v1",base=self.base_id,revision=revision,
                         lineage=[k for k,_ in self.ledger.path(revision)],
                         entry=fresh.entry,snapshot=baked,model_id=digest(baked),
                         status="storage-only" if weights_only else "graded",runtime_replay=replay is not None,
                         evidence=digest(verified) if verified is not None else None)
            from .consensus import attach
            attach(receipt,replay)
            json_new(tmp/"receipt.json",receipt)
            if recovery:
                from .rescue import _attach
                _attach(self,fresh,tmp,receipt)
        return receipt

    def logical_id(self,revision):
        edits=self.overlay(revision)
        return digest(dict(base=self.base_id,updates={k:streaming.checksum(edits,k)for k in edits}))


def _check_files(model):
    found=set()
    for p in model.root.rglob("*"):
        require(not is_link(p) and (p.is_file()or p.is_dir()),"Unexpected output path")
        if p.is_file():
            found.add(p.relative_to(model.root).as_posix())
    require(found==set(model.files),"Unrecorded files in the exported model")


def verify_bake(folder,*,trusted=False):
    path=Path(folder)
    data=load(inside(path,"receipt.json"))
    keys(data,["type","base","revision","lineage","entry","snapshot","model_id","status",
               "runtime_replay","evidence"],["tests"])
    from .consensus import validate_receipt
    validate_receipt(data)
    check_digest(data["base"])
    check_digest(data["revision"])
    chain=data["lineage"]
    require(isinstance(chain,list) and chain and all(check_digest(k) for k in chain)
            and len(set(chain))==len(chain) and chain[-1]==data["revision"],"Invalid bake ancestry")
    require(data["status"]in ("storage-only","graded") and type(data["runtime_replay"])is bool and
            (data["evidence"]is None if data["status"]=="storage-only" else check_digest(data["evidence"])),
            "Invalid grading metadata")
    require(data["type"]=="workshop.bake.v1" and data["model_id"]==digest(data["snapshot"]),
            "Damaged bake receipt")
    root=inside(path,"model",file=False)
    entry=inside(root,data["entry"]) if data["entry"] else root
    model=open_model(entry,trusted=trusted)
    _check_files(model)
    require(model.entry==data["entry"] and model.snapshot()==data["snapshot"],"The exported checkpoint changed")
    return data,model


def undo(folder,history,output,*,trusted=False,to=ROOT):
    """Restore the stored tensor bytes of any ancestor, without the original model."""
    receipt,baked=verify_bake(folder,trusted=trusted)
    ledger=Ledger(history)
    require(ledger.base_id==receipt["base"],"Unrelated history")
    path=ledger.path(receipt["revision"])
    require(receipt["lineage"]==[k for k,_ in path],"History does not match bake")
    _distinct(baked,output)
    require(not Path(output).resolve().is_relative_to(ledger.root),"Keep output outside the history")
    lineage=[ROOT,*receipt["lineage"]]
    require(to in lineage,"Choose an ancestor of this export")
    offset=lineage.index(to)
    edits=_Overlay(ledger,baked,path[offset:],reverse=True)
    with publish_dir(output) as tmp:
        dest=tmp/"model"
        dest.mkdir()
        baked.write(dest,edits)
        restored=open_model(dest/baked.entry,trusted=trusted)
        baked.verify_copy(restored,edits)
        snap=restored.snapshot()
        exact=snap==ledger.initial if to==ROOT else None
        if to==ROOT:
            require(exact or not restored.direct,"Stored bytes did not recover the original file")
        else:
            # Every earlier edit must accept these bytes as its right endpoint.
            check=_Overlay(ledger,restored,path[:offset],reverse=True)
            for name in check:
                streaming.checksum(check,name)
        require(snap["schema"]==ledger.initial["schema"],"Restored layout drift")
        report=dict(type="workshop.undo.v1",entry=restored.entry,from_revision=receipt["revision"],
                    base=receipt["base"],restored=to,exact_files=exact,restored_tensors=sorted(edits),
                    snapshot=snap)
        json_new(tmp/"receipt.json",report)
    return report
