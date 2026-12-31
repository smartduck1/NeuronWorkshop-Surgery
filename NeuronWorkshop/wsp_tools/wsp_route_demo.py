"""Fit, preview and journal named class-row changes with no prescribed model or label IDs."""
from __future__ import annotations

import numpy as np
from workshop_core.common import require
from workshop_core.edits import numeric
from workshop_core.text_model import read_head
from workshop_core.teacher import head_correction
from workshop_lab.frontier.route_demo import change_rows,classify,groups

__all__=["read_head","change_rows","classify","groups","head_correction","stage_rows"]


def stage_rows(project,target,rows,A,B,*,scale=1.,parent="base",label="Class route",limits=None):
    """Apply B @ A to explicit output rows. Unselected vocabulary rows remain fixed."""
    from workshop_core.common import number
    slot=project.model.slot(target)
    a,b=numeric(A,np.float64),numeric(B,np.float64)
    ids=list(rows)
    require(len(slot.shape)==2 and ids and all(type(i)is int and 0<=i<slot.shape[0]for i in ids)
            and len(set(ids))==len(ids),"Choose distinct existing class rows")
    require(a.ndim==b.ndim==2 and b.shape==(len(ids),a.shape[0])
            and a.shape[1]==slot.shape[1],"Incompatible row factors")
    d=(number(scale)*b)@a
    require(np.isfinite(d).all(),"Invalid class update")
    edits=[dict(target=target,op="add",slice=[i,None],value=v)for i,v in zip(ids,d) if np.any(v)]
    return project.stage(dict(label=label,edits=edits,limits=limits or {}),parent=parent)
