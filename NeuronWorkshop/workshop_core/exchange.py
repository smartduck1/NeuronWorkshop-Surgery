"""Edit with a trusted program in another language using the binary tensor map.

The external program is always supplied explicitly by the operator. No command
is read from a manifest, model or stored history. The program may do anything
the operator can do. Run only your own or trusted code.
"""
from __future__ import annotations
from pathlib import Path
import secrets
import tempfile

import numpy as np
from .common import inside,json_new,keys,name_ok,optional,require,sync_file
from .formats import open_model
from .model import KINDS
from .native import Codec,NativeFlow
from .runners import Process
from .tree import _get

PROTOCOL="workshop.codec.v1"


def read_map(folder):
    """Read an exchange folder supplied by the codec as a flat numerical parameter tree."""
    p=inside(folder,"arrays.wsp.json")
    m=open_model(p)
    leaves={}
    for key,item in m.slots.items():
        require(not item.locked,"Do not expose locked storage to the external tensor bridge")
        require(item.kind in {"F16","F32","F64","I64","I32","I16","I8","U64","U32","U16","U8","BOOL","BF16"},
                "Export a supported numeric type or retain this tensor internally")
        dtype=optional("ml_dtypes","arrays").bfloat16 if item.kind=="BF16" else KINDS[item.kind]
        leaves[key]=np.frombuffer(m.raw(key),dtype).reshape(item.shape).copy()
    return leaves


def write_map(folder,tree):
    """Emit one portable raw array file and a layout document. Uses original codec key names."""
    path=Path(folder)
    manifest={}
    with (path/"arrays.bin").open("xb")as f:
        for key,leaf in tree.items():
            a,kind=_get(leaf)
            manifest[name_ok(key)]=dict(file="arrays.bin",offset=f.tell(),dtype=kind,shape=list(a.shape))
            data=np.ascontiguousarray(a).tobytes()
            require(f.write(data)==len(data),"Short codec export")
        sync_file(f)
    json_new(path/"arrays.wsp.json",dict(format="workshop.binary.v1",tensors=manifest))


def executable_codec(name,argv,*,timeout=300,scratch=None):
    """Create a NativeFlow codec. Use a new name when the external file contract changes.

    Read sends a fresh empty directory. Write sends a binary map containing every
    target tensor. Only write may change the private copy of the native file.
    Each response must echo the fresh request ID and attest completion.
    """
    program=Process(argv,timeout=timeout)
    tag=name_ok(name)
    def send(op,path,folder):
        request=dict(protocol=PROTOCOL,operation=op,codec=tag,model=str(path.resolve(strict=True)),
                     directory=str(folder.resolve(strict=True)),request_id=secrets.token_hex(24))
        reply=program.exchange(request)
        keys(reply,["protocol","request_id","ok"])
        require(reply["ok"]is True and reply["protocol"]==PROTOCOL and reply["request_id"]==request["request_id"],
                "The codec did not acknowledge this exchange")
    def read(path):
        with tempfile.TemporaryDirectory(prefix="workshop-in-",dir=scratch)as d:
            folder=Path(d)
            send("read",path,folder)
            return read_map(folder)
    def write(path,tree):
        with tempfile.TemporaryDirectory(prefix="workshop-out-",dir=scratch)as d:
            folder=Path(d)
            write_map(folder,tree)
            m=open_model(folder/"arrays.wsp.json")
            before=m.snapshot()
            send("write",path,folder)
            require(m.snapshot()==before,"Codec modified exchange buffers")
    return Codec(tag,read,write)


def mirror(model,folder,name,argv,*,timeout=300,scratch=None,create=True):
    """Open or create a native project with a trusted external reader and writer."""
    adapter=executable_codec(name,argv,timeout=timeout,scratch=scratch)
    return NativeFlow(model,folder,adapter,scratch=scratch,create=create)
