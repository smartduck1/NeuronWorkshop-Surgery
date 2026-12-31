"""Lazy, branch-aware weight views for callers who supply their own forward function.

Use Resident(project).run(forward, *args) with a function taking (weights, *args).
Only tensors accessed by the function are decoded. A view shares unchanged immutable
arrays through an LRU with a configurable byte budget. The budget covers retained
arrays, not temporary decode buffers, output activations or caller-owned references.
The saved project and its verified bake remain the source of truth.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from threading import RLock

import numpy as np

from .common import WorkshopError,as_int,require,sha
from .history import Project
from .model import KINDS


def _stamp(model):
    """Invalidate a preview on ordinary file changes. Full SHA checks run at open, stage and bake."""
    result=[]
    for path in model.files.values():
        s=path.stat()
        result.append((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns))
    return tuple(result)


def _immutable(slot,raw):
    if slot.editable:
        a=slot.decode(raw)
    else:
        require(slot.kind in KINDS and slot.kind not in ("BF16","F8_E4M3","F8_E5M2","F8_E8M0"),
                f"Cannot expose locked encoding {slot.kind} for {slot.name}")
        a=np.frombuffer(raw,KINDS[slot.kind]).reshape(slot.shape)
    # setflags(write=True) cannot restore write access to a bytes-backed array.
    base=a
    while isinstance(base,np.ndarray)and base.base is not None:base=base.base
    if isinstance(base,bytes) and a.flags.c_contiguous:return a
    return np.frombuffer(a.tobytes(),a.dtype).reshape(a.shape)


class WeightView(Mapping):
    """Read a fixed revision by tensor name. Arrays cannot mutate the source or shared cache."""
    def __init__(self,session,revision):
        self._session=session
        self._overlay=session.project.overlay(revision)
        self.revision=revision

    def __iter__(self):return iter(self._session.project.model.slots)
    def __len__(self):return len(self._session.project.model.slots)
    def __contains__(self,key):return key in self._session.project.model.slots

    def __getitem__(self,name):
        if name not in self:raise KeyError(name)
        return self._session._read(self._overlay,name)

    @property
    def touched(self):
        """Names on the branch, including later reversals."""
        return tuple(self._overlay)

    def read(self,name):
        return self[name]

    def window(self,name,index=0,count=32,**settings):
        """Decode a bounded span on this revision without caching the whole tensor."""
        from .window import read
        self._session._check()
        return read(self._session.project,name,index,count,revision=self.revision,**settings)


class Resident:
    """In-memory runtime for any trusted callable, independent of a model family.

    Pass a regular tensor Project. Select a checkpoint, switch temporarily in a
    with block, or use run(..., revision=...). Native state is never assigned.
    Use score() to rerun all ancestors from disk with the regular evidence gate.
    """
    def __init__(self,project,*,revision="base",cache_bytes=256<<20):
        require(isinstance(project,Project),"A tensor project is required for live views")
        self.project=project
        self.budget=as_int(cache_bytes,"cache bytes",0)
        self._lock=RLock()
        self._cache=OrderedDict()
        self._used=self._hits=self._misses=self._decoded=0
        self._stamp=_stamp(project.model)
        project.verify_base()
        self._check()
        self._current=WeightView(self,revision)

    @classmethod
    def open(cls,model,history,*,trusted=False,**options):
        return cls(Project(model,history,trusted=trusted),**options)

    def _check(self):
        require(_stamp(self.project.model)==self._stamp,
                "The source changed. Reopen the project before running another preview.")

    def _read(self,overlay,name):
        with self._lock:
            self._check()
            slot=self.project.model.slot(name,edit=False)
            endpoint=overlay.by_name[name][-1][2]["after"]if name in overlay else "base"
            key=(name,endpoint)
            if key in self._cache:
                self._hits+=1
                self._cache.move_to_end(key)
                return self._cache[key]
            self._misses+=1
            raw=overlay.resolve(name)
            if endpoint!="base":
                require(sha(raw)==endpoint,"Unexpected stored weight")
            array=_immutable(slot,raw)
            self._decoded+=array.nbytes
            self._check()
            if array.nbytes<=self.budget:
                while self._used+array.nbytes>self.budget:
                    _,item=self._cache.popitem(last=False)
                    self._used-=item.nbytes
                self._cache[key]=array
                self._used+=array.nbytes
            return array

    @property
    def revision(self):
        with self._lock:return self._current.revision

    def view(self,revision=None):
        with self._lock:
            self._check()
            if revision is None or revision==self._current.revision:return self._current
            return WeightView(self,revision)

    def select(self,revision):
        """Move only this runtime's selection. Existing views keep their revision."""
        with self._lock:
            self._current=self.view(revision)
            return self._current

    @contextmanager
    def using(self,revision):
        """Select under a lock and restore the previous selection even on a failed run."""
        with self._lock:
            previous=self._current
            try:yield self.select(revision)
            finally:self._current=previous

    def run(self,forward,*args,revision=None,**kwargs):
        """Invoke forward(view, *args, **kwargs). The view is pinned during the call."""
        view=self.view(revision)
        result=forward(view,*args,**kwargs)
        self._check()
        return result

    def stage(self,recipe,*,source_dir=None,select=True):
        """Persist a child of the current revision and optionally select it."""
        with self._lock:
            self._check()
            revision=self.project.stage(recipe,parent=self.revision,source_dir=source_dir)
            if select:self.select(revision)
            return revision

    def score(self,panel,runner,**settings):
        """Collect independent on-disk observations, bypassing the resident cache."""
        from .evaluation import evaluate
        return evaluate(self.project,self.revision,panel,runner,**settings)

    def bake(self,output,**settings):
        return self.project.bake(self.revision,output,**settings)

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._used=0

    def stats(self):
        with self._lock:
            return dict(revision=self.revision,entries=len(self._cache),bytes=self._used,
                        limit=self.budget,hits=self._hits,misses=self._misses,decoded_bytes=self._decoded)


class TorchProgram:
    """Run an arbitrary PyTorch architecture from a WeightView, with no live parameter writes.

    An independent copy holds the architecture by default. A caller can supply an
    exclusive model with copy_model=False. Pass names={native: portable} for
    mapped weights. All persistent parameters and buffers must be accounted for.
    Tied parameters may share one file tensor. Divergent tied values are refused.
    """
    def __init__(self,model,*,names=None,copy_model=True,device=None):
        import copy
        import torch
        require(isinstance(model,torch.nn.Module),"Pass a torch.nn.Module")
        require(copy_model or not any(m.training for m in model.modules()),
                "Set an exclusively provided program to eval mode")
        self.model=copy.deepcopy(model).eval()if copy_model else model
        self.names=dict(names or {})
        self.device=device
        self._lock=RLock()
        refs=self.model.state_dict(keep_vars=True)
        require(refs and self.names.keys()<=refs.keys(),"Unknown mapping or empty state")
        require(all(isinstance(t,torch.Tensor)and t.layout==torch.strided for t in refs.values()),
                "Use dense PyTorch parameters and buffers")
        buffers={k for k,_ in self.model.named_buffers(remove_duplicate=False)}
        require(buffers<=refs.keys(),"Handle non-persistent buffers with a custom forward callback")
        self._refs=refs
        self._groups={}
        for name,t in refs.items():
            self._groups.setdefault(id(t),[]).append(name)

    def __call__(self,weights,*args,**kwargs):
        import torch
        from torch.func import functional_call
        with self._lock,torch.inference_mode():
            require(not any(m.training for m in self.model.modules()),"Use evaluation mode")
            state={}
            consumed=set()
            for group in self._groups.values():
                ref=self._refs[group[0]]
                require(all(self.names[k]in weights for k in group if k in self.names),"Missing mapped tensor")
                keys=[self.names.get(k,k)for k in group if self.names.get(k,k)in weights]
                require(keys,f"No stored parameter for {group[0]}")
                consumed.update(keys)
                data=weights[keys[0]]
                for other in keys[1:]:
                    x=weights[other]
                    require(data.shape==x.shape and data.dtype==x.dtype and data.tobytes()==x.tobytes(),
                            f"Two values for one tied parameter {group}")
                require(tuple(data.shape)==tuple(ref.shape),"Incompatible dimensions for "+group[0])
                native=torch.from_numpy(data.copy())
                device=ref.device if self.device is None else torch.device(self.device)
                require(device.type!="meta","Select a real target device")
                value=native.to(dtype=ref.dtype,device=device)
                require(native.dtype==ref.dtype or torch.equal(value.cpu().to(native.dtype),native),
                        f"Lossy dtype conversion for {group[0]}")
                for name in group:state[name]=value
            require(set(weights.touched)<=consumed,"An edited tensor is not connected to this architecture")
            return functional_call(self.model,state,args,kwargs,strict=True,tie_weights=True)


@contextmanager
def checkout(project,revision="base",*,scratch=None):
    """Yield a temporary native file or folder, check for unexpected writes and clean it up."""
    from pathlib import Path
    import tempfile
    project.verify_base()
    with tempfile.TemporaryDirectory(prefix="workshop-preview-",dir=scratch)as t:
        model=project._materialize(revision,Path(t)/"model")
        snap=model.snapshot()
        try:
            yield model.path
        except BaseException as problem:
            try:
                project._check_materialized(model,snap)
                project.verify_base()
            except Exception as changed:
                raise WorkshopError(f"{problem}. Additional verification failed. {changed}")from problem
            raise
        else:
            project._check_materialized(model,snap)
            project.verify_base()
