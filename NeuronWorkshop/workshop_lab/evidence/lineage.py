"""Link measured binary configurations to their one-switch predecessors."""
from __future__ import annotations
from workshop_core.common import as_int,require


def parents(tag,*,width=3):
    """Use decimal mask names or the special joint and baseline control aliases."""
    n=as_int(width,"width",1,4096)
    if tag=="full":return [str((1<<n)-1)]
    if tag=="null":return ["0"]
    require(type(tag)in (int,str)and str(tag).isascii()and str(tag).isdigit(),"Bad mask")
    mask=as_int(int(tag),"mask",0,(1<<n)-1)
    return [str(mask^1<<i)for i in range(n)if mask&1<<i]


def active_edges(width=3,*,present=None):
    """Enumerate only edges whose two endpoints were tested when present is given."""
    n=as_int(width,"width",1,4096)
    require(present is not None or n<=16,"Pass the tested masks for a large experiment")
    ids=set(range(1<<n))if present is None else {as_int(k,"mask",0,(1<<n)-1)for k in present}
    require(len(ids)*n<=8_000_000,"Select a smaller block")
    return [(str(k^1<<i),str(k))for k in sorted(ids)for i in range(n)if k&1<<i and k^1<<i in ids]


__all__=["parents","active_edges"]
