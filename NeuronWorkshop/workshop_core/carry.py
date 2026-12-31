"""Move one selected experiment with its weights and history to a clean machine.

A deferred transfer includes the original model. A finished transfer includes
the usable bake, plus the data needed to recover the exact original even if
a container writer changes unrelated byte ordering. Siblings, run outputs,
training files and question banks are omitted. A model folder itself may
contain private or licensed material. These hashes detect changes, not origin.
"""
from __future__ import annotations

import shutil
from pathlib import Path
import tempfile

from .archive import ArchiveLog,ArchiveProject,undo_archive,verify_archive
from .branch import export_branch
from .common import (check_digest,digest,hashfile,inside,is_link,json_new,keys,load,publish_dir,
                     relative,require,sync_file)
from .history import Ledger,Project,undo,verify_bake


def _copy(a,b):
    b.parent.mkdir(exist_ok=True,parents=True)
    require(not is_link(a) and a.is_file(),"Unexpected file in transfer")
    with a.open("rb")as src,b.open("xb")as dest:
        shutil.copyfileobj(src,dest,length=1<<20)
        sync_file(dest)


def _list(folder):
    root=Path(folder)
    require(root.is_dir() and not is_link(root),"Choose an unlinked transfer directory")
    results={}
    names=set()
    def visit(where):
        for path in where.iterdir():
            key=relative(path.relative_to(root).as_posix())
            require(not is_link(path) and key.casefold()not in names,"Linked or ambiguous file in transfer")
            names.add(key.casefold())
            if path.is_dir():visit(path)
            elif key!="transfer.json":
                require(path.is_file(),"Unexpected transfer entry")
                results[key]=dict(size=path.stat().st_size,sha256=hashfile(path))
    visit(root)
    return results


def _entry(root,entry):
    return inside(root,entry)if entry else root


def _copy_model(model,root):
    root.mkdir()
    for key,file in sorted(model.files.items()):
        _copy(file,root/relative(key))


def _open(directory,structural,entry,trusted):
    p=_entry(inside(directory,"model",file=False),entry)
    folder=inside(directory,"history",file=False)
    if structural:return ArchiveProject(p,folder,create=False)
    return Project(p,folder,create=False,trusted=trusted)


def _verify_baked(directory,structural,trusted):
    return verify_archive(directory)if structural else verify_bake(directory,trusted=trusted)


def _check_baked(project,revision,folder):
    structural=isinstance(project,ArchiveProject)
    receipt,m=_verify_baked(folder,structural,project.trusted)
    path=project.ledger.path(revision)
    require(receipt["base"]==project.base_id and receipt["revision"]==revision and
            receipt["lineage"]==[k for k,_ in path],"Baked model and selected branch differ")
    if structural:
        require(project.ledger.snapshot(revision)==m.snapshot(),"Different structural model")
    else:
        project.model.verify_copy(m,project.overlay(revision))
    return receipt,m


def _meta(root,rec):
    fields=dict(**rec,contents=_list(root))
    record=dict(**fields,id=digest(fields))
    json_new(root/"transfer.json",record)
    return record


def check(folder,*,trusted=False):
    """Verify file inventory, model and selected history without changing the transfer."""
    root=Path(folder)
    require(not is_link(root),"Linked transfer folder")
    data=load(inside(root,"transfer.json"),limit=512<<20)
    keys(data,["type","structural","mode","entry","base","revision","repair","contents","id"])
    require(data["type"]=="workshop.transfer.v1" and data["mode"]in ("deferred","finished")
            and type(data["structural"])is bool and data["id"]==digest({k:v for k,v in data.items()if k!="id"}),
            "Invalid transfer manifest")
    require(data["contents"]==_list(root),"Transfer payload is incomplete or changed")
    structural=data["structural"]
    base,rev=map(check_digest,(data["base"],data["revision"]))
    history=inside(root,"history",file=False)
    ledger=ArchiveLog(history) if structural else Ledger(history)
    line=[k for k,_ in ledger.path(rev)]
    require(ledger.base_id==base and line and len(ledger.list(deep=True))==len(line),
            "Transfer contains unrelated state")
    if data["mode"]=="deferred":
        require(data["repair"]is None,"Unexpected recovery store")
        project=_open(root,structural,data["entry"],trusted)
        project.verify(rev)
    else:
        receipt,m=_verify_baked(inside(root,"delivery",file=False),structural,trusted)
        require(receipt["base"]==base and receipt["revision"]==rev and receipt["lineage"]==line,
                "Baked model belongs to a different branch")
        if structural:
            require(receipt["snapshot"]==ledger.snapshot(rev),"Mismatched archive artifact")
        else:
            require(data["entry"]==m.entry,"Mismatched file layout")
        if data["repair"]is not None:
            require(not structural,"Unexpected second recovery store")
            extra=ArchiveProject(root/"delivery"/"model",inside(root,"recovery",file=False),create=False)
            extra.verify(check_digest(data["repair"]))
    return data


def carry(project,revision,output,*,baked=None,scratch=None):
    """Package a transferable branch. Optionally retain a completed bake as the only full model."""
    require(isinstance(project,(Project,ArchiveProject)),"Supply a model project")
    structural=isinstance(project,ArchiveProject)
    dest=Path(output).resolve()
    require(not dest.is_relative_to(project.root)and not dest.is_relative_to(project.model.path)
            and (baked is None or not dest.is_relative_to(Path(baked).resolve())),
            "Choose a transfer folder outside the inputs")
    project.verify(revision)
    project.verify_base()
    rec=dict(type="workshop.transfer.v1",structural=structural,base=project.base_id,
             revision=revision,entry=project.model.entry,mode="finished"if baked is not None else "deferred",
             repair=None)
    with publish_dir(output)as tmp:
        exported=export_branch(project.ledger,revision,tmp/"history")
        if baked is None:
            _copy_model(project.model,tmp/"model")
        else:
            receipt,model=_check_baked(project,revision,baked)
            folder=tmp/"delivery"
            folder.mkdir()
            _copy_model(model,folder/"model")
            json_new(folder/"receipt.json",receipt)
            if not structural and not project.model.direct:
                # NPZ, HDF5, protobuf and PyTorch writers may reserialize metadata
                # differently on another machine. Capture exact original bytes.
                with tempfile.TemporaryDirectory(dir=scratch,prefix="workshop-exact-")as d:
                    before=Path(d)/"original"
                    _copy_model(project.model,before)
                    extra=ArchiveProject(folder/"model",tmp/"recovery")
                    rec["repair"]=extra.stage(before,label="Exact source recovery")
                    extra.verify(rec["repair"])
            _check_baked(project,revision,folder)
        manifest=_meta(tmp,rec)
        check(tmp,trusted=project.trusted)
        project.verify_base()
    return dict(**exported,mode=rec["mode"],id=manifest["id"],output=str(output),
                transfer_bytes=sum(v["size"]for v in manifest["contents"].values()),
                exact_recovery=rec["repair"]is not None)


def resume(folder,output,*,trusted=False,scratch=None):
    """Create an editable copy with the exact original base and the selected history."""
    if not isinstance(trusted,bool):raise ValueError("trusted must be boolean")
    root=Path(folder)
    require(not Path(output).resolve().is_relative_to(root.resolve()),"Resume into a fresh separate directory")
    data=check(root,trusted=trusted)
    rev=data["revision"]
    shape=data["structural"]
    with publish_dir(output)as tmp:
        export_branch(root/"history",rev,tmp/"history")
        if data["mode"]=="deferred":
            _copy_model(_open(root,shape,data["entry"],trusted).model,tmp/"model")
        elif data["repair"]is not None:
            extra=ArchiveProject(root/"delivery"/"model",root/"recovery",create=False)
            extra._materialize(data["repair"],tmp/"model")
        else:
            with tempfile.TemporaryDirectory(dir=scratch,prefix="workshop-resume-")as d:
                recovered=Path(d)/"original"
                if shape:undo_archive(root/"delivery",tmp/"history",recovered)
                else:undo(root/"delivery",tmp/"history",recovered,trusted=trusted)
                from .archive import Artifact
                _copy_model(Artifact(recovered/"model"),tmp/"model")
        project=_open(tmp,shape,data["entry"],trusted)
        require(project.base_id==data["base"],"Could not restore the exact base")
        project.verify(rev)
        if data["mode"]=="finished":_check_baked(project,rev,root/"delivery")
        require(_list(root)==data["contents"],"Transfer changed before recovery completed")
        json_new(tmp/"origin.json",dict(transfer=data["id"],base=data["base"],revision=rev))
    return dict(base=data["base"],revision=rev,kind="structural"if shape else"tensor",
                model=str(Path(output)/"model"/data["entry"]),history=str(Path(output)/"history"))
