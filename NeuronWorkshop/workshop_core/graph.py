"""Compose self-contained ONNX classifiers and preserve unrelated outputs.

Operates on serialized bytes. A shared node must have identical operator,
domain, attributes, mapped inputs and output names. No custom operators,
external data, control-flow subgraphs or implicit class permutations.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .common import require


def _onnx():
    import onnx
    return onnx


def _load(raw):
    onnx=_onnx()
    m=onnx.load_model_from_string(bytes(raw))
    g=m.graph
    require(len(g.output)>0 and not m.functions and not m.training_info and
            not g.sparse_initializer and not g.quantization_annotation,"Unsupported graph features")
    require(all(o.domain=="" for o in m.opset_import) and len(m.opset_import)==1 and
            m.opset_import[0].version>=13,"Expected a standard ONNX graph, opset 13 or newer")
    require(all(x.data_location!=onnx.TensorProto.EXTERNAL and not x.external_data for x in g.initializer),
            "Inline external tensors before composing")
    require(not {x.name for x in g.input}&{x.name for x in g.initializer},
            "Overridable initializers require an explicit binding")
    for n in g.node:
        require(n.domain=="" and not any(a.HasField("g") or a.graphs or
                any(y.external_data for y in [a.t,*a.tensors]) for a in n.attribute),
                "Unsupported domain, subgraph or external attribute")
    onnx.checker.check_model(m,full_check=True)
    return m


def _classifier(m,name=None):
    candidates=[v for v in m.graph.output if name is None or name==v.name]
    require(len(candidates)==1,"Name exactly one classifier output")
    v=candidates[0]
    dims=v.type.tensor_type.shape.dim
    require(v.type.tensor_type.elem_type==1 and len(dims)==2 and dims[1].dim_value>1,
            "Provide float32 [batch,classes] output with known class count")
    require(not any(v.name in node.input for node in m.graph.node),
            "Choose a terminal classifier output")
    return v.name,int(dims[1].dim_value)


@dataclass
class Composer:
    model:object

    def __post_init__(self):
        self.g=g=self.model.graph
        self.onnx=_onnx()
        self.version=self.model.opset_import[0].version
        self.used={a.name for a in [*g.input,*g.output,*g.initializer,*g.value_info]}
        self.used.update(x for n in g.node for x in n.output)
        self.n=0
        self.shared=0
        self.prefix=list(g.node)
        self.initial={a.name:a.SerializeToString() for a in g.initializer}
        self.shared_sources={x.name for x in g.input}
        self.shared_nodes={tuple(n.output):n.SerializeToString()for n in g.node if n.output}

    def fresh(self):
        while True:
            self.n+=1
            key=f"wsp.v{self.n}"
            if key not in self.used:
                self.used.add(key)
                return key

    def const(self,x):
        k=self.fresh()
        self.g.initializer.append(self.onnx.numpy_helper.from_array(np.asarray(x),k))
        return k

    def op(self,op,*inputs,outputs=None,**attrs):
        outputs=[self.fresh()] if outputs is None else outputs
        self.g.node.append(self.onnx.helper.make_node(op,list(inputs),outputs,**attrs))
        return outputs[0]

    def maximum(self,x):
        if self.version>=18:
            return self.op("ReduceMax",x,self.const(np.array([1],np.int64)),keepdims=1)
        return self.op("ReduceMax",x,axes=[1],keepdims=1)

    def lift(self,output):
        producer=[n for n in self.g.node if output in n.output]
        require(len(producer)==1 and len(producer[0].output)==1,"Choose one terminal node")
        alias=self.fresh()
        producer[0].output[0]=alias
        self.shared_nodes.pop((output,),None)
        return alias

    def graft(self,other,output):
        h=other.graph
        user={x.name:x.type.SerializeToString() for x in h.input}
        prior={x.name:x.type.SerializeToString() for x in self.g.input}
        require(user==prior and other.opset_import[0].version==self.version and
                other.ir_version==self.model.ir_version,"Incompatible model inputs, IR or opset")
        mapping={k:k for k in user}
        mapping[""]=""
        for v in h.initializer:
            key=v.name
            if self.initial.get(key)==v.SerializeToString():
                mapping[key]=key
            else:
                new=self.fresh()
                fresh=self.g.initializer.add()
                fresh.CopyFrom(v)
                fresh.name=new
                mapping[key]=new
        for node in h.node:
            if (node.output and self.shared_nodes.get(tuple(node.output))==node.SerializeToString() and
                    all(mapping.get(i)==i for i in node.input) and
                    node.op_type not in {"Dropout","Multinomial","RandomNormal","RandomNormalLike",
                                         "RandomUniform","RandomUniformLike","Bernoulli"}):
                mapping.update({v:v for v in node.output})
                self.shared+=1
                continue
            fresh=self.g.node.add()
            fresh.CopyFrom(node)
            fresh.name=""
            for i,name in enumerate(node.input):fresh.input[i]=mapping[name]
            for j,name in enumerate(node.output):
                if name:
                    mapping[name]=self.fresh()
                    fresh.output[j]=mapping[name]
        return mapping[output]

    def finish(self):
        self.onnx.checker.check_model(self.model,full_check=True)
        return self.model.SerializeToString()


def _indices(values,count):
    a=list(values)
    require(len(set(a))==len(a)>0 and all(type(i)is int and 0<=i<count for i in a),
            "Provide unique valid class indices")
    return a


def _same(a,b,output):
    name,width=_classifier(a,output)
    require(_classifier(b,name)==(name,width),"Different class counts")
    for prop in ("langs","classes","labels","class_labels"):
        def meta(m):
            return [p.value for p in m.metadata_props if p.key==prop]
        require(meta(a)==meta(b),f"Mismatched class order metadata {prop}")
    return name,width


def guard_classes(original,candidate,allowed,*,output=None,margin=1e-4):
    """Preserve original winner outside a group. Within it substitute only group ranks.

    Intended for softmax classifiers, where ranking and calibration are evaluated
    separately. Other outputs are taken from the original model. Caller must
    establish matching label order when neither graph records it.
    """
    a,b=_load(original),_load(candidate)
    name,n=_same(a,b,output)
    ix=_indices(allowed,n)
    require(math.isfinite(margin) and margin>=0,"Invalid protected margin")
    require(1<len(ix)<n,"Select at least two, and fewer than all, classes")
    comp=Composer(a)
    prior=comp.lift(name)
    proposal=comp.graft(b,name)
    k=comp.const(np.isin(np.arange(n),ix)[None,:])
    p=comp.op
    eligible=p("Gather",prior,comp.const(np.array(ix,np.int64)),axis=1)
    other=p("Gather",prior,comp.const(np.array(sorted(set(range(n))-set(ix)),np.int64)),axis=1)
    active=p("Greater",comp.maximum(eligible),
             p("Add",comp.maximum(other),comp.const(np.float32(margin))))
    # Permute the original probabilities. This preserves their total and the
    # outside-class scores exactly, including the original group maximum.
    ix_name=comp.const(np.arange(n,dtype=np.int64)[None,:])
    old=p("ArgMax",prior,axis=1,keepdims=1)
    negative=comp.const(np.float32(-np.inf))
    new=p("ArgMax",p("Where",k,proposal,negative),axis=1,keepdims=1)
    _swap(comp,active,prior,old,new,ix_name,name)
    return comp.finish()


def _swap(c,active,prior,old,new,index,name):
    p=c.op
    moved=p("Where",p("Equal",index,old),p("GatherElements",prior,new,axis=1),prior)
    swapped=p("Where",p("Equal",index,new),p("GatherElements",prior,old,axis=1),moved)
    p("Where",active,swapped,prior,outputs=[name])


def ensemble(original,advisors,config,*,output=None):
    """Compile a validated confidence rule into a single standard ONNX graph."""
    m=_load(original)
    name,n=_classifier(m,output)
    leader,peers=config["leader"],config.get("peers",[])
    require(leader not in peers and len(set(peers))==len(peers),"Duplicate expert")
    ix=_indices(config.get("allowed",list(range(n))),n)
    cap,floor=float(config["cap"]),float(config["floor"])
    require(0<cap<=1 and 0<=floor<=1,"Invalid decision thresholds")
    graphs={}
    for k in [leader,*peers]:
        other=_load(advisors[k])
        _same(m,other,name)
        graphs[k]=other
    c=Composer(m)
    prior=c.lift(name)
    expert={k:c.graft(aux,name) for k,aux in graphs.items()}
    p=c.op
    def arg(x):return p("ArgMax",x,axis=1,keepdims=1)
    old,new=arg(prior),arg(expert[leader])
    membership=c.const(np.isin(np.arange(n),ix))
    best=p("TopK",prior,c.const(np.array([2],dtype=np.int64)),axis=1,outputs=[c.fresh(),c.fresh()])
    second=p("Gather",best,c.const(np.array([1],np.int64)),axis=1)
    peak=c.maximum(prior)
    tests=[p("Greater",peak,second),
           p("Gather",membership,old,axis=0),p("Gather",membership,new,axis=0),
           p("Less",peak,c.const(np.float32(cap))),
           p("GreaterOrEqual",c.maximum(expert[leader]),c.const(np.float32(floor)))]
    tests += [p("Equal",new,arg(expert[k]))for k in peers]
    active=tests[0]
    for t in tests[1:]:active=p("And",active,t)
    _swap(c,active,prior,old,new,c.const(np.arange(n,dtype=np.int64)[None,:]),name)
    return c.finish()


def temperature_graph(raw,temp,*,output=None,frames=None,lengths=None,time_axis=2):
    """Calibrate terminal softmax. Optionally emit uniform probabilities for out-of-range lengths."""
    require(math.isfinite(temp) and temp>0,"Expected positive temperature")
    m=_load(raw)
    name,n=_classifier(m,output)
    tails=[x for x in m.graph.node if name in x.output]
    require(len(tails)==1 and tails[0].op_type=="Softmax","Expected terminal softmax")
    require(all(a.name!="axis" or a.i in (1,-1) for a in tails[0].attribute),"Expected class softmax")
    z=tails[0].input[0]
    m.graph.node.remove(tails[0])
    c=Composer(m)
    p=c.op
    scaled=p("Div",z,c.const(np.float32(temp)))
    if frames is None and lengths is None:
        p("Softmax",scaled,axis=1,outputs=[name])
    else:
        types={v.name:v.type.tensor_type for v in m.graph.input}
        require(frames in types and lengths in types and types[lengths].elem_type in (6,7) and
                len(types[lengths].shape.dim)==1 and 0<=time_axis<len(types[frames].shape.dim),
                "Select frame input and one integer length per sample")
        limit=p("Gather",p("Shape",frames),c.const(np.int64(time_axis)),axis=0)
        sizes=p("Cast",lengths,to=7)
        good=p("And",p("Greater",sizes,c.const(np.int64(0))),p("LessOrEqual",sizes,limit))
        mask=p("Unsqueeze",good,c.const(np.array([1],np.int64)))
        p("Where",mask,p("Softmax",scaled,axis=1),c.const(np.full((1,n),1/n,np.float32)),outputs=[name])
    return c.finish()
