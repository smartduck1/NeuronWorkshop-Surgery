"""Portable checkpoint discovery. The default readers need only NumPy."""
from __future__ import annotations

import math
from pathlib import Path
import struct
import zipfile

import numpy as np

from .common import (WorkshopError, as_int, is_link, keys, load, loads, name_ok,
                     relative, require, shape_ok, sync_file)
from .model import KINDS, Model, Slot, numpy_kind


def open_model(path, *, trusted=False):
    """Open a checkpoint without loading its architecture or importing its Python code."""
    path = Path(path)
    require(type(trusted) is bool, "trusted must be a boolean")
    ext = path.suffix.lower()
    if path.is_dir():
        from .components import Pipeline,TorchDirectory,torch_directory
        require(not is_link(path),"Choose a real model directory")
        if (path/"model_index.json").is_file() and not any(path.glob("*.safetensors")):
            model=Pipeline(path,trusted=trusted)
        elif torch_directory(path):
            require(trusted,"Use trusted=True or --trusted for PyTorch model directories")
            model=TorchDirectory(path)
        else:model=Safe(path)
    elif ext == ".safetensors":
        model = Safe(path)
    elif path.name.lower().endswith(".wspack.json"):
        from .components import Pack
        model=Pack(path,trusted=trusted)
    elif ext in (".msgpack",".flax"):
        from .flax_io import Flax
        model=Flax(path)
    elif ext==".tflite":
        from .lite import Lite
        model=Lite(path)
    elif ext==".npy":
        model=Npy(path)
    elif ext == ".npz":
        model = Npz(path)
    elif path.name.lower().endswith(".wsp.json"):
        model = Raw(path)
    elif ext == ".json" and not path.name.lower().endswith(".strata.json"):
        from .tfjs import TensorFlowJS
        model=TensorFlowJS(path)
    elif ext == ".gguf":
        model = Gguf(path)
    elif ext==".strata" or path.name.lower().endswith(".strata.json"):
        from .strata import Strata
        model=Strata(path)
    elif ext == ".xml":
        from .openvino_io import OpenVINO
        model = OpenVINO(path)
    elif ext == ".onnx":
        from .onnx_io import Onnx
        model = Onnx(path)
    elif ext in {".pt", ".pth", ".bin"}:
        require(ext != ".bin" or not path.with_suffix(".xml").exists(), "Open the .xml file for an OpenVINO pair")
        require(trusted, "Only open a trusted, plain PyTorch state dict with --trusted or trusted=True")
        from .torch_zip import open_torch
        model = open_torch(path)
    elif ext in {".h5", ".hdf5", ".keras"}:
        require(trusted, "Only open trusted HDF5 or Keras data with --trusted or trusted=True")
        from .extra import Hdf
        model = Hdf(path)
    else:
        raise WorkshopError("Unknown model format. Supply a supported checkpoint or a .wsp.json map.")
    return model.validate()


class Raw(Model):
    """A trivial interchange for a custom native runtime that knows its tensor layout."""
    format = "binary-map"

    def __init__(self, path):
        super().__init__(path)
        body = keys(load(self.path), ["format", "tensors"], ["sidecars", "description"])
        require(body["format"] in ("workshop.binary.v1","workshop.binary.v2"), "Wrong binary map version")
        require(isinstance(body["tensors"], dict), "Expected a tensor map")
        for name, obj in body["tensors"].items():
            split=body["format"]=="workshop.binary.v2" and type(obj)is dict and "parts" in obj
            fields=["parts"] if split else ["file","offset"]
            keys(obj, ["dtype","shape",*fields], ["locked"])
            kind = obj["dtype"]
            require(kind in KINDS,"Unknown type")
            shape = shape_ok(obj["shape"])
            size = math.prod(shape) * np.dtype(KINDS[kind]).itemsize
            require(type(obj.get("locked", False)) is bool, "Bad lock setting")
            if split:
                require(type(obj["parts"])is list and obj["parts"],"List each physical range")
                chunks=[]
                for part in obj["parts"]:
                    keys(part,["file","offset","size"])
                    chunks.append((relative(part["file"]),part["offset"],part["size"]))
            else:
                chunks=[(relative(obj["file"]),obj["offset"],size)]
            require(all(key!=self.entry for key,_,_ in chunks),"Binary map cannot name itself")
            self.add_parts(Slot(name,shape,kind,chunks[0][0],chunks[0][1],size,
                          "Locked in binary map" if obj.get("locked") else ""),chunks)
        require(isinstance(body.get("sidecars", []), list), "Expected a sidecar list")
        for filename in body.get("sidecars", []):
            self.add_file(relative(filename))


class Safe(Model):
    """SafeTensors with metadata-preserving edits and indexed HF directories."""
    format = "safetensors"

    def __init__(self, path):
        super().__init__(path)
        if self.entry:
            self._file(self.entry)
            from .packed import lock_auxiliaries
            lock_auxiliaries(self)
            self.info["unit"] = "weight file only"
            return
        self.format = "safetensors-directory"
        require(not ((self.root/"receipt.json").is_file() and (self.root/"model").is_dir()),
                "Open the model subfolder inside the Workshop export. Keep receipt.json beside it.")
        index_files = []
        shards = []
        # A directory is a deliberately selected model, never a working directory.
        # Preserve model data assets, and reject code and ambiguous mixed checkpoints.
        from .components import directory,sidecar,lock_embeddings
        for name,p in directory(self.root):
            if name.endswith(".safetensors.index.json"):
                index_files.append(name)
            elif name.endswith(".safetensors"):
                shards.append(name)
            else:
                require(sidecar(p), f"Unexpected model sidecar {name}. Use a clean data folder.")
            self.add_file(name)
        require(shards, "No SafeTensors weights found in directory")
        require(len(index_files) <= 1, "Pick one indexed model directory at a time")
        expected = None
        if index_files:
            idx = index_files[0]
            data = load(self.files[idx])
            require(type(data) is dict and type(data.get("weight_map")) is dict, "Bad shard index")
            prefix = idx.rpartition("/")[0]
            expected = {k: (prefix+"/" if prefix else "")+relative(v) for k,v in data["weight_map"].items()}
            require(set(shards) == set(expected.values()), "Shard list disagrees with index")
        for file in shards:
            self._file(file)
        if expected is not None:
            require(expected == {k:s.file for k,s in self.slots.items()}, "Tensor-to-shard mapping mismatch")
        self.info.update(shards=len(shards), indexed=bool(index_files),
                         sidecars=len(self.files)-len(shards))
        from .packed import configure
        config=load(self.files["config.json"]) if "config.json" in self.files else {}
        configure(self,config if type(config)is dict else {})
        if "config.json" in self.files:lock_embeddings(self,config)

    def _file(self, key):
        file = self.files[key]
        with file.open("rb") as f:
            b = f.read(8)
            require(len(b) == 8, "Truncated SafeTensors header")
            size = struct.unpack("<Q", b)[0]
            require(2 <= size <= 100_000_000, "Invalid SafeTensors header length")
            header = f.read(size)
            require(header.startswith(b"{") and len(header)==size, "Bad SafeTensors header")
            body = loads(header.decode("utf-8"))
        require(type(body) is dict, "Expected a SafeTensors object")
        meta = body.pop("__metadata__", {})
        # MLX writes JSON null for the absent optional metadata map.
        require(meta is None or type(meta) is dict and all(type(v) is str for v in meta.values()), "Bad SafeTensors metadata")
        cursor = 0
        spans = []
        for name, entry in body.items():
            keys(entry, ["dtype", "shape", "data_offsets"])
            pair = entry["data_offsets"]
            require(isinstance(pair,list) and len(pair)==2, "Bad data offsets")
            beg, end = (as_int(v, "tensor offset") for v in pair)
            kind = entry["dtype"]
            require(kind in KINDS, f"Unsupported SafeTensors dtype {kind}")
            self.add(Slot(name, shape_ok(entry["shape"]), kind, key, size+8+beg, end-beg))
            spans.append((beg,end))
        for beg,end in sorted(spans):
            require(beg == cursor, "Overlapping tensors or a gap in SafeTensors storage")
            cursor = end
        require(file.stat().st_size == cursor + 8 + size, "Truncated or extended SafeTensors payload")


class Npy(Model):
    """One directly editable C-order NumPy array. The parameter name is 'array'."""
    format="npy"
    def __init__(self,path):
        super().__init__(path)
        with self.path.open("rb")as f:
            version=np.lib.format.read_magic(f)
            require(version in ((1,0),(2,0)),"Use NPY v1 or v2 numeric arrays")
            parse=np.lib.format.read_array_header_1_0 if version==(1,0)else np.lib.format.read_array_header_2_0
            dims,fortran,dtype=parse(f)
            require(not fortran,"Save a C-contiguous array first")
            kind=numpy_kind(dtype)
            shape=shape_ok(list(dims))
            size=math.prod(shape)*dtype.itemsize
            require(f.tell()+size==self.path.stat().st_size,"Invalid NPY array extent")
            self.add(Slot("array",shape,kind,self.entry,f.tell(),size))


class Npz(Model):
    """Patch ordinary uncompressed archives directly. Keep compression on rewritten members."""

    format = "npz"
    direct = False

    def __init__(self, path):
        super().__init__(path)
        self.specs = {}
        headers = {}
        with zipfile.ZipFile(self.path) as z:
            for item in z.infolist():
                fn = item.filename
                require(fn.endswith(".npy") and item.orig_filename==fn and not item.flag_bits & 1,
                        "NPZ must contain only unencrypted numerical NPY files")
                name = name_ok(fn[:-4])
                require(name not in self.specs, "Repeated NPZ name")
                with z.open(item) as stream:
                    version = np.lib.format.read_magic(stream)
                    require(version in ((1,0), (2,0)), "Unsupported NPY version")
                    read = np.lib.format.read_array_header_1_0 if version == (1,0) else np.lib.format.read_array_header_2_0
                    shape, order, dtype = read(stream)
                    size = math.prod(shape_ok(shape)) * dtype.itemsize
                    require(size + stream.tell() == item.file_size, f"Bad NPY extent for {name}")
                    headers[name]=stream.tell()
                self.specs[name] = (dtype,order)
                self.add(Slot(name,shape,numpy_kind(dtype),self.entry,None,size))
            self.headers=headers
            if self.specs and all(
                x.compress_type==zipfile.ZIP_STORED and not x.flag_bits & ~0x808
                and not self.specs[x.filename[:-4]][1] for x in z.infolist()
            ):
                from dataclasses import replace
                from .torch_zip import _directory
                with self.path.open("rb") as f:
                    self.records={k[:-4]:r for k,r in _directory(f,z,arrays=True).items()}
                for name,row in self.records.items():
                    t=self.slots[name]
                    self.slots[name]=replace(t,offset=row.start+headers[name])
                self.direct=True

    def file_hash(self,key):
        if not self.direct or key!=self.entry:
            return super().file_hash(key)
        from .progress import fingerprint
        return fingerprint(self.path,sections=[
            (r.start,r.size,r.crc.to_bytes(4,"little"),"NumPy array")
            for r in self.records.values()
        ],section_hash="crc32",phase="Checking NumPy archive and arrays")

    def raw(self, name):
        if self.direct:return super().raw(name)
        self.slot(name, edit=False)
        with zipfile.ZipFile(self.path) as z, z.open(name+".npy") as f:
            return np.lib.format.read_array(f,allow_pickle=False).tobytes(order="C")

    def write(self, folder, edits):
        if self.direct:
            from .torch_zip import _crc,_field
            super().write(folder,edits)
            with self.path.open("rb") as original,(folder/self.entry).open("r+b") as f:
                for key in edits:
                    r=self.records[key]
                    require(_crc(original,r)==r.crc,"Damaged NumPy array")
                    checksum=_crc(f,r).to_bytes(4,"little")
                    for position in r.fields:
                        _field(f,position,checksum)
                sync_file(f)
            return
        import copy
        import shutil
        with zipfile.ZipFile(self.path) as src,zipfile.ZipFile(folder/self.entry,"x",allowZip64=True) as out:
            out.comment=src.comment
            for item in src.infolist():
                name = item.filename[:-4]
                # Preserve compression, timestamps, member order, comments and array headers.
                # ZipFile mutates ZipInfo during a write, so always pass a distinct copy.
                dest=copy.copy(item)
                with src.open(item) as r,out.open(dest,"w",force_zip64=True) as f:
                    if name in edits:
                        header=r.read(self.headers[name])
                        require(len(header)==self.headers[name],"Short NumPy header")
                        f.write(header)
                        dtype, order = self.specs[name]
                        value = np.frombuffer(edits[name],dtype=dtype).reshape(self.slots[name].shape)
                        f.write(value.tobytes(order="F" if order else "C"))
                    else:
                        shutil.copyfileobj(r,f)
        with (folder/self.entry).open("r+b") as f:
            sync_file(f)

    def _verify_bytes(self,other,edits,skip=(),extra=()):
        from .torch_zip import _crc
        require(not skip and not extra and other.direct,"NumPy archive storage changed")
        allowed=[]
        with other.path.open("rb")as f:
            for key in edits:
                r=self.records[key]
                now=other.records[key]
                require((r.start,r.size,r.fields)==(now.start,now.size,now.fields)
                        and _crc(f,now)==now.crc,"Bad checksum after NumPy edit")
                allowed.extend((self.entry,i,4)for i in r.fields)
        super()._verify_bytes(other,edits,extra=allowed)


class Gguf(Model):
    """Single or split GGUF checkpoint. Open the first shard of a split."""
    format = "gguf"

    def __init__(self, path):
        from .gguf_io import populate
        super().__init__(path)
        populate(self)
