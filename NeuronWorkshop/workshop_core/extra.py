"""Optional adapters for explicitly trusted PyTorch state dictionaries and Keras/HDF5."""
from __future__ import annotations
import contextlib
import math
import re
import shutil
import tempfile
import zipfile
from collections import defaultdict
import numpy as np

from .common import (digest, optional, relative, require, sha, shape_ok, sync_file)
from .model import Model, Slot, numpy_kind


class Torch(Model):
    format = "torch-state"
    direct = False

    def __init__(self,path):
        super().__init__(path)
        self.torch = torch = optional("torch","torch")
        version = re.match(r"(\d+)\.(\d+)",torch.__version__)
        require(version and tuple(map(int,version.groups())) >= (2,6), "Use a current PyTorch release (>= 2.6)")
        self.state = torch.load(self.path,weights_only=True,map_location="cpu",
                                mmap=zipfile.is_zipfile(self.path))
        require(isinstance(self.state,dict) and self.state, "Expected a plain tensor state dictionary")
        owners=defaultdict(list)
        for key,value in self.state.items():
            require(isinstance(value,torch.Tensor) and not value.is_quantized and
                    value.layout==torch.strided and not value.is_meta and not value.is_conj()
                    and not value.is_neg(), "Use only plain, dense state_dict tensors")
            if value.numel():
                owners[value.untyped_storage().data_ptr()].append(key)
        self.aliases = sorted(sorted(names) for names in owners.values() if len(names)>1)
        for key,value in self.state.items():
            dtype="BF16" if value.dtype==torch.bfloat16 else numpy_kind(value.detach().numpy().dtype)
            tied=value.numel() and len(owners[value.untyped_storage().data_ptr()])>1
            self.add(Slot(key,tuple(value.shape),dtype,self.entry,None,value.numel()*value.element_size(),
                   "Aliased storage" if tied else ("Non-contiguous storage" if not value.is_contiguous() else "")))
        self.info["aliases"]=self.aliases

    def raw(self,name):
        value=self.state[name].detach().contiguous().reshape(-1)
        return value.view(self.torch.uint8).numpy().tobytes()

    def write(self,folder,edits):
        new=self.state.copy()
        if hasattr(self.state,"_metadata"):
            new._metadata=self.state._metadata
        for k in edits:
            slot=self.slot(k)
            new[k]=self.torch.frombuffer(bytearray(edits[k]),dtype=self.state[k].dtype).reshape(slot.shape)
        with (folder/self.entry).open("xb") as f:
            self.torch.save(new,f)
            sync_file(f)

    def verify_container(self,other,edits):
        require(self.aliases==other.aliases,"Changed storage aliases")
        require(getattr(self.state,"_metadata",None)==getattr(other.state,"_metadata",None),
                "Changed PyTorch module metadata")


def _numpy_meta(value):
    data=np.asarray(value)
    if data.dtype.kind in "OUS":
        return (list(data.shape),str(data.dtype),[repr(v) for v in data.flat])
    return (list(data.shape),str(data.dtype),sha(data.tobytes()))


class Hdf(Model):
    format="hdf5"
    direct=False
    weight_file="model.weights.h5"

    def __init__(self,path):
        super().__init__(path)
        self.h5py=optional("h5py","keras")
        if self.path.suffix.lower()==".keras":
            self.format="keras"
            with zipfile.ZipFile(self.path) as arc:
                require(len(arc.namelist())==len(set(arc.namelist())) and self.weight_file in arc.namelist(),
                        "Expected an unambiguous Keras v3 zip with model.weights.h5")
                for info in arc.infolist():
                    relative(info.filename.rstrip("/"))
                    require(not info.flag_bits & 1, "Encrypted Keras entry")
        with self.open_h5() as h:
            self.meta=self._scan(h)

    @contextlib.contextmanager
    def open_h5(self):
        if self.format=="keras":
            with zipfile.ZipFile(self.path) as z, z.open(self.weight_file) as f:
                # Spool to disk so h5py can seek without re-inflating the ZIP on every read.
                with tempfile.TemporaryFile() as tmp:
                    shutil.copyfileobj(f,tmp,4<<20)
                    tmp.seek(0)
                    with self.h5py.File(tmp,"r") as h:
                        yield h
        else:
            with self.h5py.File(self.path,"r") as h:
                yield h

    def _scan(self,h):
        seen=set()
        meta={}
        def visit(item,depth):
            require(depth<64 and item.id not in seen, "Aliased or excessively deep HDF5 tree")
            seen.add(item.id)
            path=item.name
            meta[path]={k:_numpy_meta(v)for k,v in item.attrs.items()}
            if isinstance(item,self.h5py.Group):
                for key in item.keys():
                    require(isinstance(item.get(key,getlink=True),self.h5py.HardLink),
                            "Soft and external HDF5 links are unsupported")
                    visit(item[key],depth+1)
            else:
                require(isinstance(item,self.h5py.Dataset) and not item.is_virtual
                        and not item.external and not item._filters.keys()-{"gzip","lzf","shuffle","fletcher32"},
                        "Expected a regular, self-contained HDF5 dataset")
                name=path.lstrip("/")
                kind=numpy_kind(item.dtype)
                dims=shape_ok(item.shape)
                self.add(Slot(name,dims,kind,self.entry,None,math.prod(dims)*item.dtype.itemsize,
                              "Optimizer state" if name.split("/")[0] in ("optimizer","optimizer_weights") else ""))
        visit(h,0)
        return digest(meta)

    def raw(self,name):
        self.slot(name,edit=False)
        with self.open_h5() as h:
            return np.asarray(h[name][()]).tobytes(order="C")

    def _edit(self,file,edits):
        with self.h5py.File(file,"r+") as h:
            for key in edits:
                self.slot(key)
                h[key][...]=np.frombuffer(edits[key],dtype=h[key].dtype).reshape(h[key].shape)

    def write(self,folder,edits):
        dest=folder/self.entry
        if self.format=="keras":
            with zipfile.ZipFile(self.path) as src,zipfile.ZipFile(dest,"x",allowZip64=True) as out:
                for info in src.infolist():
                    with src.open(info) as f,out.open(info.filename,"w",force_zip64=True) as g:
                        if info.filename==self.weight_file:
                            with tempfile.TemporaryFile() as tmp:
                                shutil.copyfileobj(f,tmp,4<<20)
                                tmp.seek(0)
                                self._edit(tmp,edits)
                                tmp.seek(0)
                                shutil.copyfileobj(tmp,g,4<<20)
                        else:
                            shutil.copyfileobj(f,g,4<<20)
        else:
            self._copy(folder)
            self._edit(dest,edits)
        with dest.open("r+b") as f:
            sync_file(f)

    def verify_container(self,other,edits):
        require(other.meta==self.meta, "HDF5 metadata changed")
        if self.format=="keras":
            with zipfile.ZipFile(self.path) as a,zipfile.ZipFile(other.path)as b:
                require(a.namelist()==b.namelist() and all(
                    sha(a.read(k))==sha(b.read(k)) for k in a.namelist() if k!=self.weight_file),
                    "Unexpected change to the Keras architecture or assets")
