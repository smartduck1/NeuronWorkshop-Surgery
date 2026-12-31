"""Name arbitrary groups of edits and materialize a proposed switch vector for a project."""
from .search import coordinates,normalize


def parts(spec,groups):
    flags=coordinates(spec)
    if len(flags)!=len(groups):raise ValueError("Need a bit for each group")
    return [k for flag,k in zip(flags,groups)if flag]


def build(spec,groups,*,label=None,limits=None):
    """Order matters when two switches target one tensor."""
    chosen=parts(spec,groups)
    edits=[op for k in chosen for op in groups[k]]
    if not edits:raise ValueError("Use the parent for the all-off case")
    return dict(label=label or "switch "+spec[:40],edits=edits,limits=limits or {})


def mask(selected,groups):
    if not set(selected)<=set(groups):raise ValueError("Unknown group")
    return normalize(k in selected for k in groups)

__all__=["parts","build","mask"]
