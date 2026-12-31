"""Export live patches and version trees to a persistent project without moving HEAD.

Only the recorded, verified parameters are staged. Save a complete base in the
same dtype before surgery. A map uses live module paths as keys and portable
tensor names as values. A lossy format conversion needs its own evaluation.
"""
from __future__ import annotations

from .common import require
from .adapters import from_state


def _targets(project,parent,snapshots,tensor_map):
    import torch

    names={} if tensor_map is None else dict(tensor_map)
    require(not names.keys()-snapshots.keys(),"Unknown mapping name")
    result={name:names.get(name,name+".weight") for name in snapshots}
    require(len(set(result.values()))==len(result),"Two modules map to a single tensor")
    view=project.overlay(parent)
    for name,target in result.items():
        slot=project.model.slot(target)
        current=slot.decode(view.resolve(target))
        expected=snapshots[name].detach().cpu()
        require(slot.editable and current.shape==tuple(expected.shape),
                f"Invalid project target {target}")
        found=torch.from_numpy(current.copy())
        require(torch.equal(found.double(),expected.double()) and
                torch.equal(found.signbit(),expected.signbit()),
                f"Project parent differs from pristine live weight {name}")
    return result


def stage_transaction(transaction,project,*,parent="base",tensor_map=None,
                      label="Live Surgery",limits=None):
    """Stage an applied, unchanged transaction. Leave it live for optional rollback."""
    import torch
    from wsp_tools.wsp_surgery import exclusive_weight

    t=transaction
    require(t._applied and len(t._before)==len(t._patches)>0,"Apply the transaction first")
    pristine={}
    current={}
    with torch.no_grad():
        for (name,mod,b,a),(p,before) in zip(t._patches,t._before,strict=True):
            require(mod.weight is p and t._bindings[name] is p and p.dtype==before.dtype,
                    f"Binding or dtype changed for {name}")
            exclusive_weight(t.model,p)
            with torch.autocast(device_type=p.device.type,enabled=False):
                written=before.to(p.device,copy=True)
                written.add_((b.to(p.device)@a.to(p.device)).to(p.dtype))
            require(torch.equal(written.view(torch.uint8),p.detach().contiguous().view(torch.uint8)),
                    f"Unrecorded live change in {name}")
            pristine[name]=before
            current[name]=written.detach().cpu()
    targets=_targets(project,parent,pristine,tensor_map)
    return from_state(project,{targets[k]:v for k,v in current.items()},
          parent=parent,targets=list(targets.values()),label=label,limits=limits)


def stage_tree(tree,project,*,commit=None,parent="base",tensor_map=None,limits=None,all_branches=False):
    """Replay an entire branch, or all branches, without checking them out.

    The map returned contains live commit IDs and their portable revision IDs.
    A conflicting parent fails before the first write. Repeating this call
    reuses identical content-addressed revisions. A no-op commit points to
    its parent and has no separate stored edit.
    """
    tree.verify_current()
    require(commit is None or not all_branches,"Choose a branch or the full tree")
    cids=list(tree.commits) if all_branches else [tree.head_id if commit is None else commit]
    chain={}
    for cid in cids:
        for node in tree._lineage(cid):
            chain[node.commit_id]=node
    modules={d.module_name for node in chain.values() for d in node.deltas}
    snapshots={k:tree._pristine_weights[k] for k in sorted(modules)}
    mapping=_targets(project,parent,snapshots,tensor_map)
    ids={"c0_base":parent}
    for cid,node in chain.items():
        if cid=="c0_base":
            continue
        rev=ids[node.parent_id]
        changed=tree._outputs[cid]
        prev=tree._expected(node.parent_id)
        selected={k for k in changed if changed[k]!=prev[k]}
        if not selected:
            ids[cid]=rev
            continue
        values=tree._rebuild(cid,only=selected)
        state={mapping[name]:v for name,v in values.items()}
        ids[cid]=from_state(project,state,parent=rev,targets=list(state),label=node.label,limits=limits)
    tree.verify_current()
    return ids
