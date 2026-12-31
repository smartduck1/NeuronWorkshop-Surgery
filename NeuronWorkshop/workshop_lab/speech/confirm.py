"""Replay every checkpoint with the CPU ONNX runtime on paired locked test recordings."""
from __future__ import annotations
import json
import numpy as np
import onnxruntime as ort
from workshop_lab.speech.difficulty import CROPS
from workshop_lab.speech.cases import digest
from workshop_lab.speech.cases import read
from workshop_lab.speech.history import canonical
from workshop_lab.speech.history import sha

def session(raw):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(raw, options, providers=['CPUExecutionProvider'])

def require(name, condition):
    if not condition:
        raise ValueError(name)

def io_spec(net):
    return {k: [(v.name, v.type, v.shape) for v in seq] for k, seq in [('inputs', net.get_inputs()), ('outputs', net.get_outputs())]}

def frameset(cache, split, hard, base_sha, langs):
    spec = []
    matrix = []
    ref = []
    if split == 'stress':
        meta = json.loads((hard / 'index.json').read_text())
        require('Mismatch in release head', meta['head'] == base_sha)
        allowed = set(read(cache, 'audit')['ids'])
        opened = {}
        for code, lang, source, view in meta['rows']:
            require('Leakage from screening or excluded row ' + code, code in allowed)
            if code not in opened:
                with np.load(hard / (code + '.npz'), allow_pickle=False) as file:
                    opened[code] = {k: file[k] for k in file.files}
            shard = opened[code]
            i = ['short', 'phone8', 'echo', 'clean8'].index(view)
            spec.append(dict(id=code + '-' + view, group=code, source=source, view=view, accept=[lang], exact=True, stimulus=sha(shard[view].tobytes())))
            matrix.append(shard[view][None])
            ref.append(shard['reference'][i])
    else:
        data = read(cache, split)
        for k, idx, src, x, fp in zip(data['ids'], data['y'], data['src'], data['x'], data['fp'], strict=True):
            for j, c in enumerate(CROPS):
                view = 'c' + str(c)
                spec.append(dict(id=k + '-' + view, group=str(k), source=str(src), view=view, accept=[langs[idx]], exact=True, stimulus=str(fp)))
                a, b = np.split(x[j].astype('f'), 2)
                matrix.append(np.stack([a + b, a - b], 1)[None])
    return (spec, matrix, ref)

def predict(net,frames,*,signal=None,length=None,output=None,valid=None,feeds=None):
    """Run a caller's [batch,features,time] encoder with an optional length vector."""
    frames=np.asarray(frames)
    require("Expected finite [1,features,time] frames", frames.ndim==3 and frames.shape[0]==1 and frames.size and np.isfinite(frames).all())
    inputs={q.name:q for q in net.get_inputs()}
    def unique(inputs,n):
        if len(inputs)==1:return inputs[0]
        raise ValueError(f"Name the {n} input explicitly")
    if signal is None:signal=unique([k for k,v in inputs.items() if len(v.shape)==3],"frame")
    if length is None:
        names=[k for k,v in inputs.items() if v.type in ('tensor(int32)','tensor(int64)') and len(v.shape)==1]
        if names:length=unique(names,"length")
    dtype={"tensor(float)":np.float32,"tensor(double)":np.float64,"tensor(float16)":np.float16}
    f=dict(feeds or {})
    f[signal]=frames.astype(dtype[inputs[signal].type],copy=False)
    if length is not None:f[length]=np.array([frames.shape[-1] if valid is None else valid],
                     np.int32 if inputs[length].type=='tensor(int32)' else np.int64)
    require("Supply all input bindings",set(f)==set(inputs))
    require("Choose a classifier output",output is not None or len(net.get_outputs())==1)
    return net.run(None if output is None else [output],f)[0][0]

def binding(h, split, name, path):
    return dict(model=sha(canonical(h.node(name))), suite=sha(canonical(h._read('suites', split))), runtime=ort.__version__, scores=digest(path))

def checked_scores(h, split, name, path):
    recorded = json.loads(path.with_suffix('.lock.json').read_bytes())
    require('Unbound or modified probability cache. Use an empty scores folder.', recorded == binding(h, split, name, path))
    return np.load(path, allow_pickle=False)

__all__ = ['session','io_spec', 'frameset', 'predict', 'binding', 'checked_scores']
