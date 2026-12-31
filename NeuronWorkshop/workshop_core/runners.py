"""Runtime adapters. Each invocation receives just inputs and identities, never the answer key."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import shutil
import tempfile

import numpy as np

from .common import (as_int, canonical, digest, hashfile, keys, loads, name_ok,
                     number, optional, require, WorkshopError)
from .formats import open_model
from .edits import numeric


def batches(request):
    rows=request["items"]
    width=as_int(request["batch_size"],"batch size",1)
    for start in range(0,len(rows),width):
        yield rows[start:start+width]


class _Prepared(dict):
    """Internal numeric batch with a hash of its original, pinned media inputs."""
    def __init__(self,request,items):
        super().__init__(request,items=items)
        self.token=digest(request)


def response(request,rows):
    token=request.token if type(request)is _Prepared else digest(request)
    return dict(protocol="workshop.responses.v1",request=token,rows=rows)


def classify(items,logits,*,task="class",trace=None):
    values=numeric(logits)
    require(values.ndim>0 and len(values)==len(items), "Model must return one result per input")
    result=[]
    if task=="class":
        require(values.ndim==2 and values.shape[1]>=2,"Expected batch by class logits")
    for i,item in enumerate(items):
        pred=dict(id=item["id"],stop="stop")
        if task=="class":
            top=np.argsort(-values[i].astype(np.float64),kind="stable")[:2]
            winner,runner=map(int,top)
            pred.update(answer=winner,tokens=[winner],
                        scores=[dict(k=0,preferred=winner,second=runner,emitted=winner,
                                     logits=[float(v) for v in values[i,top]])])
        else:
            require(task=="values","Unknown output policy")
            pred.update(answer=values[i].tolist())
        if trace is not None:
            pred["trace"]=[dict(layer=name,values=np.asarray(x[i]).ravel().tolist()) for name,x in trace]
        result.append(pred)
    return result


class Sequential:
    """Portable numerical runner for named dense layers in any open_model format."""
    def __init__(self,layers,*,task="class",trusted=False,trace=False):
        require(isinstance(layers,list) and layers, "Provide the ordered list of dense layers")
        self.layers=loads(canonical(layers))
        for layer in self.layers:
            keys(layer,["weight"],["bias","activation","transpose"])
            name_ok(layer["weight"])
            if "bias"in layer:
                name_ok(layer["bias"])
            require(type(layer.get("transpose",False))is bool and
                    layer.get("activation","linear") in ("linear","relu","silu","tanh","gelu"),
                    "Unknown activation or orientation")
        require(task in ("class","values"),"Choose class or values for the output policy")
        self.task=task
        self.trusted=trusted
        self.trace=trace
        self.identity=digest(["dense.v1",layers,task,trace])

    def __call__(self,path,request):
        return self.from_weights(open_model(path,trusted=self.trusted),request)

    def from_weights(self,model,request):
        """Use read-only resident weights for an ungraded preview."""
        rows=[]
        weights=self._weights(model)
        for items in batches(request):
            x=numeric([v["input"]for v in items],np.float64)
            require(x.ndim==2,"Provide a vector per case")
            x,trace=self._steps(weights,x,trace=self.trace)
            rows+=classify(items,x,task=self.task,trace=trace if self.trace else None)
        return response(request,rows)

    def _weights(self,model):
        weights=[]
        for spec in self.layers:
            w=model.read(spec["weight"]).astype(np.float64)
            require(w.ndim==2, "Expected 2-D dense weights")
            if not spec.get("transpose"):
                w=w.T
            b=model.read(spec["bias"]).astype(np.float64)if "bias"in spec else np.zeros(w.shape[1])
            require(b.shape==(w.shape[1],),"Bias shape mismatch")
            weights.append((w,b))
        return weights

    def _steps(self,weights,x,*,trace=False,patches=None):
        observations=[]
        for i,(spec,(w,b)) in enumerate(zip(self.layers,weights)):
            x=x@w+b
            act=spec.get("activation","linear")
            if act=="relu":
                x=np.maximum(x,0)
            elif act=="silu":
                x=x/(1+np.exp(np.clip(-x,-700,700)))
            elif act=="tanh":
                x=np.tanh(x)
            elif act=="gelu":
                x=x*0.5*(1+np.vectorize(math.erf)(x/np.sqrt(2)))
            require(np.isfinite(x).all(), "Nonfinite intermediate states")
            tag=f"{i}.{spec['weight']}"
            if patches and tag in patches:
                replacement=numeric(patches[tag],np.float64)
                require(replacement.shape==x.shape,"Different activation shapes for "+tag)
                x=replacement
            if trace:
                observations.append((tag,x))
        return x,observations


class OnnxRuntime:
    """Run a local graph on CPU. Multiple inputs are dictionaries keyed by ONNX input name."""
    def __init__(self,*,output=None,task="class",layers=(),provider="CPUExecutionProvider"):
        self.output=output
        require(task in ("class","values"),"Choose class or values for the output policy")
        self.task=task
        self.provider=name_ok(provider)
        require(type(layers)in (list,tuple)and all(name_ok(k)for k in layers)
                and len(layers)==len(set(layers)),"Choose distinct ONNX activation names")
        self.layers=tuple(layers)
        self.identity=digest(["onnxruntime.v2",output,task,self.layers,provider])

    def _observed(self,path):
        """Expose selected values on an in-memory graph. Never save the modified graph."""
        from .onnx_proto import observable
        model=open_model(path)
        require(model.format=="onnx","Supply an ONNX model")
        if set(self.layers)<={info.name for info in model.graph.graph.output}:return str(path)
        return observable(model,self.layers)

    def __call__(self,path,request):
        return self._predict(self._session(path),request)

    def _session(self,path):
        ort=optional("onnxruntime","onnx")
        options=ort.SessionOptions()
        options.intra_op_num_threads=1
        options.inter_op_num_threads=1
        require(self.provider in ort.get_available_providers(),"The requested ONNX provider is unavailable")
        source=self._observed(path)
        session=ort.InferenceSession(source,options,providers=[self.provider])
        require(session.get_providers()[0]==self.provider,"ONNX runtime did not enable the selected provider")
        return session

    @staticmethod
    def _feed(specs,items):
        dtype={"tensor(float)":np.float32,"tensor(double)":np.float64,
               "tensor(float16)":np.float16,"tensor(int64)":np.int64,
               "tensor(int32)":np.int32,"tensor(bool)":np.bool_,
               "tensor(int8)":np.int8,"tensor(uint8)":np.uint8,
               "tensor(int16)":np.int16,"tensor(uint16)":np.uint16,
               "tensor(uint32)":np.uint32,"tensor(uint64)":np.uint64}
        feed={}
        for s in specs:
            require(s.type in dtype,"Unsupported input type "+s.type)
            values=[]
            for item in items:
                payload=item["input"]
                if isinstance(payload,dict):
                    require(set(payload)=={spec.name for spec in specs},"ONNX input names differ")
                    payload=payload[s.name]
                else:
                    require(len(specs)==1,"Supply a named input map")
                values.append(payload)
            raw=np.asarray(values)
            data=raw.astype(dtype[s.type])
            require(raw.dtype.kind in "biuf" and np.isfinite(data).all() and
                    (data.dtype.kind=="f" or np.array_equal(raw,data)),"Invalid ONNX inputs")
            feed[s.name]=data
        return feed

    def _predict(self,session,request):
        specs=session.get_inputs()
        outputs=[s.name for s in session.get_outputs()]
        target=self.output if self.output is not None else outputs[0]
        require(target in outputs and specs,"Missing ONNX input or output")
        rows=[]
        for items in batches(request):
            feed=self._feed(specs,items)
            names=list(dict.fromkeys([target,*self.layers]))
            result=dict(zip(names,session.run(names,feed),strict=True))
            trace=None
            if self.layers:
                trace=[]
                for tag in self.layers:
                    data=numeric(result[tag],np.float64)
                    require(data.ndim and len(data)==len(items),"Expected one observation per example")
                    trace.append((tag,data))
            rows+=classify(items,result[target],task=self.task,trace=trace)
        return response(request,rows)


class Transformer:
    """Local causal or encoder-decoder inference. Greedy tokens and optional first-step hidden states."""
    def __init__(self,*,max_tokens=64,device="cpu",layers=()):
        self.max_tokens=as_int(max_tokens,"generation budget",1,4096)
        self.device=name_ok(device)
        require(type(layers)in (list,tuple)and all(type(x)is str for x in layers),"Provide a layer list")
        self.layers=tuple(layers)
        self.identity=digest(["hf.greedy.v2",self.max_tokens,self.device,self.layers])

    def __call__(self,path,request):
        from .text_model import checkpoint,greedy
        model,tok=checkpoint(path,self.device)
        return greedy(model,tok,request,max_tokens=self.max_tokens,layers=self.layers)


def bind(path,runner):
    """Bind one verified temporary checkpoint during a bounded run.

    Keep this callable in a local scope and discard it before the file moves.
    Each request builds a fresh input batch and token history. Custom runners
    retain their normal separate-call behavior. No global model cache is used.
    """
    from .media import MediaRunner
    from .openvino_io import OpenVINORuntime
    if type(runner)in (MediaRunner,OpenVINORuntime):return runner.bind(path)
    if type(runner)is Transformer:
        from .text_model import checkpoint,greedy
        model,tokenizer=checkpoint(path,runner.device)
        return lambda request:greedy(model,tokenizer,request,max_tokens=runner.max_tokens,layers=runner.layers)
    if type(runner)is OnnxRuntime:
        model=runner._session(path)
        return lambda request:runner._predict(model,request)
    if type(runner)is Sequential:
        model=open_model(path,trusted=runner.trusted)
        return lambda request:runner.from_weights(model,request)
    return lambda request:runner(path,request)


class Process:
    """A trusted executable in any language, using one JSON request/response over standard I/O.

    Never read a command from a case panel, model, revision or evidence file.
    The caller selects the local executable explicitly. This is not a sandbox.
    """
    def __init__(self,argv,*,timeout=300,identity=None):
        require(isinstance(argv,(tuple,list)) and argv and
                all(type(v)is str and v and "\0" not in v for v in argv),"Provide a nonempty argv list")
        self.argv=list(argv)
        self.timeout=number(timeout)
        require(self.timeout>0,"Invalid timeout")
        executable=shutil.which(argv[0])
        require(executable,"External program not found")
        self.argv[0]=str(Path(executable).absolute())
        self._tag=identity
        self.identity=self._fingerprint()

    def _fingerprint(self):
        files=[]
        for value in self.argv:
            try:
                file=Path(value)
                if file.is_file():
                    files.append(hashfile(file))
            except (OSError, ValueError):
                # e.g. an invalid path component inside an inline argument.
                continue
        return digest(["process.v2",self._tag,self.argv,files])

    def __call__(self,path,request):
        # Local program receives only inputs. Its own environment is the caller's responsibility.
        envelope=dict(request=request,model=str(Path(path).resolve()),request_id=digest(request))
        return self.exchange(envelope)

    def verify(self):
        """Check the executable, arguments and explicit script files against their initial identity."""
        require(self.identity==self._fingerprint(),"External runtime changed. Start a new evaluation.")
        return self.identity

    def exchange(self,envelope):
        """One explicit JSON request. Refuse a changed executable or script before and after the call."""
        self.verify()
        try:
            with tempfile.TemporaryFile() as output:
                result=subprocess.run(self.argv,input=canonical(envelope)+b"\n",stdout=output,
                                      stderr=subprocess.DEVNULL,shell=False,timeout=self.timeout)
                require(result.returncode==0,f"Runtime returned {result.returncode}. Test its command directly.")
                output.seek(0)
                data=output.read((128<<20)+1)
        except subprocess.TimeoutExpired as exc:
            raise WorkshopError("External runtime timed out. No evidence was accepted.") from exc
        except OSError as exc:
            raise WorkshopError("Cannot run this external runtime") from exc
        require(0<len(data)<=128<<20,"Invalid external result size")
        require(self.identity==self._fingerprint(),"External runtime changed during evaluation")
        return loads(data)


def runner_from_config(config,*,trusted=False,assets=None):
    """Built-ins only. External executable paths are always a separate explicit choice."""
    require(type(config)is dict,"Expected runner settings")
    name=config.get("type")
    if name=="media":
        from .media import MediaRunner
        keys(config,["type","kind","settings","runtime"],["decode","max_bytes"])
        require(assets is not None,"Supply the local media root at runtime")
        return MediaRunner(assets,config["kind"],config["settings"],config["runtime"],
                  decode=config.get("decode"),max_bytes=config.get("max_bytes",64<<20),trusted=trusted)
    if name=="dense":
        keys(config,["type","layers"],["task","trace"])
        return Sequential(config["layers"],trusted=trusted,task=config.get("task","class"),trace=config.get("trace",False))
    if name=="tflite":
        from .lite import LiteRuntime
        keys(config,["type"],["task","output"])
        return LiteRuntime(output=config.get("output"),task=config.get("task","class"))
    if name=="openvino":
        from .openvino_io import OpenVINORuntime
        keys(config,["type"],["task","output","layers"])
        return OpenVINORuntime(output=config.get("output"),task=config.get("task","class"),layers=config.get("layers",()))
    if name=="onnx-web":
        from .wasm_onnx import WebOnnx
        keys(config,["type"],["task","output","layers"])
        return WebOnnx(output=config.get("output"),task=config.get("task","class"),layers=config.get("layers",()))
    if name=="onnx":
        keys(config,["type"],["task","output","layers","provider"])
        return OnnxRuntime(output=config.get("output"),task=config.get("task","class"),
                           layers=config.get("layers",()),provider=config.get("provider","CPUExecutionProvider"))
    if name=="transformers":
        keys(config,["type"],["max_tokens","device","layers"])
        return Transformer(max_tokens=config.get("max_tokens",64),device=config.get("device","cpu"),
                           layers=config.get("layers",()))
    raise WorkshopError("Unknown built-in runtime")
