"""Protect known output states while repairing a named linear head.

This replaces the fixed phone, tokenizer, punctuation IDs and encoder width.
Record the actual input to the last linear operation with the signals command.
For a transducer include true stops, valid mid-sentence cuts and correct word
continuations among the protected observations. Supply labels from training
data, not generated guesses. The check split never enters the solve.
"""
from __future__ import annotations

import numpy as np
from workshop_core.common import as_int,require,number,keys,load,name_ok
from workshop_core.teacher import head_correction,_accuracy
from workshop_core.signals import capture,_read,_array,_identity
from workshop_core.partition import reserved


def capture_fit_joiner_states_with_valid_cuts(project,revision,plan,runner,output,**settings):
    """Collect repeated fit and check events, with explicit source and event IDs."""
    return capture(project,revision,plan,runner,output,**settings)


def patch_joiner_onnx_weight(project,recording,labels,target,layer,*,parent="base",bias=None,
            transpose=False,protect=(),max_drift=1.e-5,limits=None,min_check=1,**fit):
    """Fit a projection in any writable format and check rounded decisions before staging.

    labels maps each event ID to a correct class ID. Protect names event IDs
    where *every* score must be retained. Only protected training events enter
    the projection solve. Held checks and training inputs stay reserved.
    This checks a linear head, not the rest of the recognition pipeline.
    """
    require(type(transpose)is bool and number(max_drift)>=0,"Check orientation and drift allowance")
    as_int(min_check,"minimum check gains",1)
    info,events=_read(recording)
    require(all(info[k]==v for k,v in _identity(project,parent).items()),"Signals came from different weights")
    require(layer in info["layers"],"Select an observed feature immediately before the head")
    x=_array(recording,info["layers"][layer])
    names=list(events)
    require(len(x)==len(names) and type(labels)is dict and set(names)==set(labels),"Provide a label for every recorded event")
    require(type(protect)in (list,tuple,set)and len(set(protect))==len(protect)and set(protect)<=set(names),
            "Unknown or repeated protected event")
    weights=project.read(name_ok(target),parent).astype(np.float64)
    w=weights.T if transpose else weights
    require(w.ndim==2 and w.shape[1]==x.shape[1]and len(w)>1,"Check target, input width and orientation")
    b=np.zeros(len(w)) if bias is None else project.read(bias,parent).astype(np.float64)
    require(b.shape==(len(w),),"Linear bias width mismatch")
    y=np.array([as_int(labels[k],"class",0,len(w)-1)for k in names])
    train=np.array([row["split"]=="fit" for row in events.values()])
    locked=np.array([k in protect for k in names])
    require(np.any(train&locked),"Protect at least one training observation")
    before,_=_accuracy(x,w,y,b)
    require(before[locked].all(),"Protected events must already have the intended answer")
    def hashes(split):
        return sorted({v for row in events.values()if row["split"]==split for v in (row["input"],*row.get("origins",()))})
    training,validation=hashes("fit"),hashes("check")
    earlier=reserved(project.ledger,parent)
    require(not set(validation)&set(earlier["exclude"]),"Held observations were used in earlier training")
    require(not set(training)&set(earlier["validation"]),"Training would reuse a prior check observation")
    updated,details=head_correction(w,x[train],y[train],bias=b,anchors=x[train&locked],**fit)
    require(np.any(updated!=w),"No feasible correction in unprotected directions")
    report={}
    def validate(pending):
        stored=pending.read(target).astype(np.float64)
        actual=stored.T if transpose else stored
        after,margin=_accuracy(x,actual,y,b)
        drift=float(np.max(np.abs(x[locked]@(actual-w).T)))
        require(drift<=max_drift,"Stored projection moved protected scores")
        require(not np.any(before&~after),"A stored head prediction regressed")
        def gained(where):
            return [names[i]for i in np.flatnonzero(where&after&~before)]
        a,c=gained(train),gained(~train)
        require(a and len(c)>=min_check,"No retained gain on both training and separate check events")
        report.update(fit_gains=a,check_gains=c,protected_scores=len(protect),max_drift=drift,
                      worst_gap=min(margin),checked=int((~train).sum()))
        return True
    recipe=dict(label="protected output projection "+info["id"][:12],limits=limits or {"collateral":0},
                edits=[dict(target=target,op="set",value=updated.T if transpose else updated)],
                exclude=training,validation=validation)
    rev=project.stage(recipe,parent=parent,validate=validate)
    return dict(revision=rev,training=details,recording=info["id"],**report)
