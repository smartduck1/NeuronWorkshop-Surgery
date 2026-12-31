"""Make a minimal copy of a deferred edit history without copying sibling experiments."""
from pathlib import Path
import shutil

from .archive import ArchiveLog
from .history import Ledger
from .common import hashfile,inside,publish_dir,require,sync_file


def export_branch(history,revision,output):
    """Copy and validate one branch. The receiver supplies a byte-matching base.

    The history includes tensor or file names, edit labels and reversible
    deltas. It may reconstruct changed model data. Share it only with a
    recipient allowed to receive that data.
    """
    if not isinstance(history,(Ledger,ArchiveLog)):
        history=ArchiveLog(history) if (Path(history)/"archive.json").is_file()else Ledger(history)
    require(not Path(output).resolve().is_relative_to(history.root),"Choose a new folder outside the history")
    structural=isinstance(history,ArchiveLog)
    paths={"archive.json"if structural else "history.json"}
    steps=history.path(revision)
    require(steps,"Select a branch with at least one change")
    for ident,record in steps:
        paths.add(f"revisions/{ident}/record.json")
        for i,row in enumerate(record["changes"]):
            paths.add("blobs/"+row["blob"]if structural else f"revisions/{ident}/{i}.xor")
    total=0
    with publish_dir(output)as tmp:
        if structural:
            (tmp/"blobs").mkdir()
        for name in sorted(paths):
            item=inside(history.root,name)
            out=tmp/name
            out.parent.mkdir(parents=True,exist_ok=True)
            with item.open("rb")as src,out.open("xb")as dst:
                shutil.copyfileobj(src,dst,length=1<<20)
                sync_file(dst)
            require(hashfile(out)==hashfile(item),"Transfer verification failed")
            total+=out.stat().st_size
        check=type(history)(tmp)
        require(check.base_id==history.base_id and check.path(revision)==steps,"Branch identity changed")
        require(len(check.list(deep=True))==len(steps),"Unexpected sibling data")
    return dict(base=history.base_id,revision=revision,ancestors=len(steps)-1,bytes=total,
                files=len(paths),kind="structural" if structural else "tensor")
