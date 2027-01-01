"""Shared, CPU-only local experiment dependencies. No implicit downloads or live writes."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json


def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(path):
    with open(path, 'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def write(p, obj):
    with Path(p).open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')

def check(thing, what):
    if not thing:
        raise ValueError(what)

def session(path, threads=2, level=None,providers=None):
    import onnxruntime as ort
    if providers is None:providers=['CPUExecutionProvider']
    check(type(threads)is int and threads>=1 and type(providers)in(list,tuple)and providers
          and set(providers)<=set(ort.get_available_providers()),"Choose installed ONNX providers")
    if level is None:level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    opts.graph_optimization_level = level
    return ort.InferenceSession(path if isinstance(path, bytes) else str(path), opts, providers=list(providers))

__all__ = ['sha','digest','read','write','check','session']

def vocab(name, folder=None):
    """Read a local OCR vocabulary and retain both sentinel tokens."""
    import os
    if not isinstance(name,str) or not name or any(c in name for c in "/\\:") or name in (".",".."):
        raise ValueError("Use a vocabulary name without a path")
    location=Path(folder or os.environ.get("WSP_VOCAB_DIR") or Path(__file__).parent/"vocab").resolve(strict=True)
    path=location/(name+".txt")
    if path.resolve().parent!=location or path.is_symlink():
        raise ValueError("Vocabularies must stay in the selected directory")
    return [""]+path.read_text(encoding="utf8").splitlines()+[" "]

def norm(s,code):
    s=" ".join(s.split())
    return s.replace(" ","") if code in ("zh","ja") else s
