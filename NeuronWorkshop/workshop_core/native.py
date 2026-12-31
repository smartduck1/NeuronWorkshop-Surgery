"""Take an arbitrary native model through the tensor tools and back into its own format.

A trusted Codec provides read(path) and write(path, tree). Both callbacks receive
temporary model copies. The writer is responsible for retaining the native model
structure and updating its checksums. Every exported numerical leaf is read back
and compared byte for byte. A separate structural history makes native rollback
possible without a decoder, the original base or the framework that wrote it.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import tempfile

from .archive import ArchiveProject,Artifact
from .common import (check_digest,digest,inside,is_link,json_new,keys,load,name_ok,
                     publish_dir,require)
from .history import Project
from .resident import checkout
from .tree import _get,_type,load_tree,save_tree


@dataclass(frozen=True)
class Codec:
    """Trusted Python functions are passed by the caller. Model files cannot declare them."""
    name:str
    read:Callable
    write:Callable
    restore:Callable|None=None

    def __post_init__(self):
        name_ok(self.name,"codec name")
        require(callable(self.read) and callable(self.write) and
                (self.restore is None or callable(self.restore)),"Invalid codec")


def _match(project,revision,tree):
    """Validate all mapped leaves, including a writer's supposedly untouched arrays."""
    view=project.overlay(revision)
    for key,leaf in _type(tree,project.model).items():
        actual=_get(leaf)[0].tobytes(order="C")
        require(actual==view.resolve(key),f"Codec changed or ignored tensor {key}")


def _read(codec,artifact):
    before=artifact.snapshot()
    tree=codec.read(artifact.path)
    require(artifact.snapshot()==before,"Native reader altered its input")
    return tree


class NativeFlow:
    """Two linked histories. Use tensors for edits and native for evaluation or delivery.

    Call link(tensor_revision) to rebuild the full path to a native revision.
    Native writers run once per new node. Reopened links are read back and
    re-verified. Native outputs and receipts are ordinary ArchiveProject data.
    """
    def __init__(self,source,folder,codec,*,create=True,scratch=None):
        require(isinstance(codec,Codec),"Pass a trusted Codec explicitly")
        self.codec=codec
        self.scratch=scratch
        self.root=Path(folder).absolute()
        require(not is_link(self.root),"Use an unlinked project folder")
        src=Path(source).absolute()
        require(not is_link(src),"Use an unlinked native source")
        source_path=src.resolve(strict=True)
        destination=self.root.resolve()
        require(not destination.is_relative_to(source_path)and
                not source_path.is_relative_to(destination),"Keep the native input separate from the workspace")
        if create and not self.root.exists():
            with publish_dir(self.root)as temp:
                native=ArchiveProject(src,temp/"native")
                with checkout(native,scratch=scratch)as copy:
                    tree=_read(codec,Artifact(copy))
                    weights=save_tree(tree,temp/"arrays")
                    tensors=Project(weights,temp/"history")
                    _match(tensors,"base",tree)
                    del tree
                (temp/"links").mkdir()
                record=dict(type="workshop.native.v1",codec=codec.name,
                            tensors=tensors.base_id,native=native.base_id)
                json_new(temp/"native-flow.json",dict(**record,id=digest(record)))
        self.root=self.root.resolve(strict=True)
        cfg=load(inside(self.root,"native-flow.json"))
        keys(cfg,["type","codec","tensors","native","id"])
        require(cfg["type"]=="workshop.native.v1"and cfg["codec"]==codec.name and
                digest({k:v for k,v in cfg.items()if k!="id"})==cfg["id"],"Native flow or codec mismatch")
        self.id=cfg["id"]
        self.links=inside(self.root,"links",file=False)
        self.tensors=Project(inside(self.root,"arrays/state.safetensors"),
                             inside(self.root,"history",file=False),create=False)
        self.native=ArchiveProject(src,inside(self.root,"native",file=False),create=False)
        require(self.tensors.base_id==cfg["tensors"]and self.native.base_id==cfg["native"],
                "Wrong native checkpoint or numerical mirror")
        with checkout(self.native,scratch=scratch)as copy:
            tree=_read(codec,Artifact(copy))
            _match(self.tensors,"base",tree)
            del tree

    def _one(self,revision,parent,label):
        directory=inside(self.links,check_digest(revision),file=False)
        codec=self.codec
        def record(ref):
            fields=dict(flow=self.id,tensor=revision,native=ref,parent=parent,
                        tensor_id=self.tensors.logical_id(revision),
                        native_id=self.native.logical_id(ref))
            return dict(**fields,id=digest(fields))
        if directory.exists():
            saved=load(inside(directory,"link.json"))
            ref=check_digest(saved["native"])
            chain=self.native.ledger.path(ref)
            require(chain and chain[-1][1]["parent"]==parent and saved==record(ref),
                    "Stored native link changed")
            with checkout(self.native,ref,scratch=self.scratch)as path:
                tree=_read(codec,Artifact(path))
                _match(self.tensors,revision,tree)
                del tree
            return ref
        with publish_dir(directory)as tmp,tempfile.TemporaryDirectory(
                prefix="workshop-native-",dir=self.scratch)as work:
            path=Path(work)/"writing"
            artifact=self.native._materialize(parent,path)
            initial=artifact.snapshot()
            template=_read(codec,artifact)
            previous=self.tensors.ledger.read(revision)["parent"]
            _match(self.tensors,previous,template)
            desired=load_tree(template,self.tensors,revision=revision,restore=codec.restore)
            del template
            codec.write(artifact.path,desired)
            del desired
            changed=Artifact(artifact.path)
            after=changed.snapshot()
            require(initial["entry"]==after["entry"]and initial!=after,
                    "Native writer produced no new version or changed entry layout")
            require(not artifact.entry or len(list(path.iterdir()))==1,
                    "A single-file codec wrote sidecars. Choose a dedicated model directory.")
            tree=_read(codec,changed)
            _match(self.tensors,revision,tree)
            del tree
            require(changed.snapshot()==after,"Native candidate changed during readback")
            ref=self.native.stage(artifact.path,parent=parent,label=label)
            require(self.native.ledger.snapshot(ref)==after,"Native recording drift")
            self.native.verify(ref)
            self.tensors.verify(revision)
            json_new(tmp/"link.json",record(ref))
        return ref

    def link(self,revision):
        """Transcode each ancestor in order and return the final native checkpoint ID."""
        self.tensors.verify(revision)
        self.native.verify_base()
        current="base"
        for rev,info in self.tensors.ledger.path(revision):
            current=self._one(rev,current,info["label"])
        self.tensors.verify_base()
        self.native.verify_base()
        return current

    def evaluate(self,revision,panel,runner,**options):
        """Run native inference on every converted ancestor."""
        from .evaluation import evaluate
        return evaluate(self.native,self.link(revision),panel,runner,**options)

    def bake(self,revision,output,**options):
        """Write the native artifact, using evidence collected on that native branch."""
        return self.native.bake(self.link(revision),output,**options)
