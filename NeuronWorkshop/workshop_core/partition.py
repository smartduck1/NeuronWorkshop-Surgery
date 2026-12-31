"""Keep known fitting and search inputs out of final tests across saved branches.

Fingerprints detect duplicate normalized inputs. They cannot recognize all
paraphrases, transformations of the same scene, hidden pretraining examples
or external training that was never declared. Keep distinct source groups
from the start. A digest of predictable inputs can disclose membership.
"""
from __future__ import annotations

import unicodedata
from .common import check_digest,digest,require,name_ok


def input_key(value):
    """Normalize whitespace, Unicode and integer-valued numbers before hashing."""
    def normalize(x):
        if type(x)is str:
            return " ".join(unicodedata.normalize("NFC",x).split())
        if type(x)is float and x.is_integer():
            return int(x)
        if type(x)in(list,tuple):
            return [normalize(q)for q in x]
        if type(x)is dict:
            if {"asset","sha256"}<=set(x)and set(x)<={"asset","sha256","view"}:
                # A renamed recording or photograph is still the same input.
                return ["pinned asset",check_digest(x["sha256"]),normalize(x.get("view",{}))]
            return {k:normalize(v)for k,v in x.items()}
        return x
    return digest(normalize(value))


def training_keys(inputs):
    """Create sorted, distinct input fingerprints for recipe.exclude or plan.exclude."""
    require(not isinstance(inputs,(str,bytes,dict)),"Pass a sequence of separate observations")
    return sorted({input_key(v)for v in inputs})


def families(row):
    """Group related variants, clips, speakers or scenes by explicit IDs and pinned source bytes."""
    labels=row.get("families",[])
    require(type(labels)is list and len(labels)<=256,"Supply a short list of source family IDs")
    group=set()
    for label in labels:
        normalized=" ".join(unicodedata.normalize("NFC",name_ok(label)).casefold().split())
        require(normalized,"Empty source family")
        group.add(digest(["workshop.family.v1",normalized]))
    require(len(group)==len(labels),"Duplicate source family")
    data=row["input"]
    if type(data)is dict and {"asset","sha256"}<=set(data)and set(data)<={"asset","sha256","view"}:
        group.add(digest(["workshop.asset.v1",check_digest(data["sha256"])]))
    return group


def panel_keys(panel):
    """Reserve both raw inputs and declared source families, including media variants."""
    found=set()
    for row in panel["cases"]:
        found.add(input_key(row["input"]))
        found.update(families(row))
    return sorted(found)


def clusters(panel):
    """Return connected components sharing any known source family."""
    parent={}
    entries={}
    def find(x):
        while x!=parent[x]:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for row in panel["cases"]:
        k=row["id"]
        parent[k]=k
        for key in sorted(families(row)):
            if key in entries:
                parent[find(k)]=find(entries[key])
            else:entries[key]=k
    sets={}
    for key in parent:sets.setdefault(find(key),[]).append(key)
    return sorted(sorted(group)for group in sets.values())


def checked(values):
    require(type(values)is list and len(values)<=500000 and
            all(check_digest(h)for h in values)and len(set(values))==len(values),
            "Expected distinct input digests. Use training_keys(inputs).")
    return sorted(values)


def bind(record,exclude=None,validation=None):
    """Attach only fingerprints, never source examples or answers."""
    train=checked([]if exclude is None else exclude)
    used=checked([]if validation is None else validation)
    require(not set(train).intersection(used),"Validation overlaps known training inputs")
    if train:record["exclude"]=train
    if used:record["validation"]=used
    return record


def verify(record):
    for role in ("exclude","validation"):
        values=record.get(role,[])
        require(checked(values)==values,"Unordered sample provenance")
    require(not set(record.get("exclude",())).intersection(record.get("validation",())),
            "Validation overlaps known training inputs")


def reserved(ledger,revision):
    """Return prior training and search input hashes on the chosen lineage."""
    out={"exclude":set(),"validation":set()}
    for _,record in ledger.path(revision):
        for name,values in out.items():values.update(record.get(name,()))
    return {k:sorted(v)for k,v in out.items()}


def guard(ledger,revision,panel):
    """Fail before any final inference if declared fitting or search inputs are present."""
    split=panel.get("split","test")
    if split=="train":return
    used=reserved(ledger,revision)
    exclude=set(used["exclude"])
    if split=="test":exclude.update(used["validation"])
    if not exclude:return
    leaks=[c["id"]for c in panel["cases"]if input_key(c["input"])in exclude or families(c)&exclude]
    require(not leaks,f"{split} panel overlaps {len(leaks)} known fitting or selection inputs. Use independent examples.")


def fitting_keys(features,anchors=None,source_inputs=None):
    """Reserve feature rows, protected examples and, when available, their native inputs."""
    values=features.tolist()
    n=len(values)
    if anchors is not None:values.extend(anchors.tolist())
    if source_inputs is not None:
        if hasattr(source_inputs,"tolist"):source_inputs=source_inputs.tolist()
        require(type(source_inputs)in(list,tuple)and len(source_inputs)in(n,len(values)),
                "Supply one source input per feature row, optionally followed by protected inputs")
        values.extend(source_inputs)
    return training_keys(values)


def counts(chain):
    """Count distinct recorded inputs without exposing their hashes in the UI."""
    train=set()
    validation=set()
    for _,record in chain:
        train.update(record.get("exclude",()))
        validation.update(record.get("validation",()))
    return dict(fitting=len(train),selection=len(validation),reserved=len(train|validation))


def from_panel(panel):
    """Turn a train or validation panel into fields for stage or capture."""
    from .evaluation import panel_spec
    spec=panel_spec(panel)
    split=spec.get("split")
    require(split in ("train","validation"),"Select only a training or validation panel")
    hashes=panel_keys(spec)
    return {"exclude"if split=="train"else "validation":hashes}
