"""Bind all known test panels to the actual stored candidate across aliases.

Use fingerprint(ledger, revision) to find equal final weights, even through a
different edit order or a detour that later restored a tensor. Use ReplaySuite
as the replay callback for Project.bake or ArchiveProject.bake. A receipt lists
the checked reports by digest. This verifies local consistency, not authorship.
"""
from __future__ import annotations
from pathlib import Path
from . import partition
from .common import check_digest,digest,keys,load,name_ok,require
from .evaluation import check_evidence,replay_check


def identities(ledger,revision):
    """Return (report tensor ID, net stored-weight ID) from immutable manifests."""
    from .archive import ArchiveLog
    if isinstance(ledger,ArchiveLog):
        key=digest(ledger.snapshot(revision))
        return key,key
    initial={}
    state={}
    for _,step in ledger.path(revision):
        for edit in step["changes"]:
            key=edit["name"]
            initial.setdefault(key,edit["before"])
            require(state.get(key,initial[key])==edit["before"],"Inconsistent tensor history")
            state[key]=edit["after"]
    logical=digest(dict(base=ledger.base_id,updates=state))
    net={k:v for k,v in state.items() if v!=initial[k]}
    return logical,digest(dict(base=ledger.base_id,updates=net))


def fingerprint(ledger,revision):
    """A lineage-independent hash within one project, based on stored bytes."""
    return identities(ledger,revision)[1]


def index_reports(ledger,reports):
    """Decorate display summaries with other test results for the same weights.

    Index values are for discovery. ReplaySuite separately validates full
    observations from disk when a graded bake is requested.
    """
    groups={}
    for row in reports:
        key=fingerprint(ledger,row["revision"])
        row["weights"]=key
        groups.setdefault(key,[]).append(row)
    for group in groups.values():
        for row in group:
            others=[r for r in group if r is not row and r.get("split","test")=="test"]
            row["related"]=[r["name"]for r in others]
            row["conflicts"]=[r["name"]for r in others if not r["summary"]["eligible"]]
    return reports


def validate_receipt(receipt):
    """Validate the optional list of replayed test IDs in an exported receipt."""
    if "tests"not in receipt:return
    suite=receipt["tests"]
    keys(suite,["type","weights","reports","id"])
    check_digest(suite["weights"])
    require(suite["type"]=="workshop.test-set.v1" and
            digest({k:v for k,v in suite.items()if k!="id"})==suite["id"],
            "Damaged test-set record")
    reports=suite["reports"]
    require(receipt["status"]=="graded" and receipt["runtime_replay"] is True and
            type(reports)is list and reports,"Missing graded replay")
    ids=set()
    for row in reports:
        keys(row,["id","revision","runtime","panel"])
        for k in ("id","revision","panel"):check_digest(row[k])
        name_ok(row["runtime"])
        require(row["id"]not in ids,"Duplicate report")
        ids.add(row["id"])
    require(reports[0]["id"]==receipt["evidence"]and
            reports[0]["revision"]==receipt["revision"],"Wrong primary test")


def attach(receipt,replay):
    """Attach a suite only after a successful replay of that candidate."""
    if isinstance(replay,ReplaySuite):
        require(replay.approved and replay.revision==receipt["revision"] and
                replay.base==receipt["base"],"Test evidence refers to another candidate")
        receipt["tests"]=replay.record()
        validate_receipt(receipt)


class ReplaySuite:
    """Regrade and replay primary and additional (report, runner) pairs.

    Each additional final test must belong to equivalent storage on this base.
    Passing a validation result in place of a final test is refused. Aliases
    can veto approval but cannot stand in for the selected revision's own test.
    """

    def __init__(self,project,revision,primary,runner,*,additional=()):
        self.revision=revision
        self.base=project.base_id
        self.key=fingerprint(project.ledger,revision)
        self.approved=False
        self._checks=[]
        self._rows=[]
        self._ids=set()
        self._add(project,primary,runner,True)
        for report,engine in additional:
            self._add(project,report,engine,False)

    def _add(self,project,report,runner,primary):
        if isinstance(report,(str,Path)):report=load(report,limit=512<<20)
        payload,grade=check_evidence(report)
        rev=payload["revision"]
        require(not primary or rev==self.revision,"Primary report must match the selected checkpoint")
        require(payload["base"]==self.base and payload["schema"]==project.model.schema(),
                "Report belongs to a different base or schema")
        partition.guard(project.ledger,self.revision,payload["panel"])
        partition.guard(project.ledger,rev,payload["panel"])
        current,key=identities(project.ledger,rev)
        require(payload["tensor_id"]==current and self.key==key,
                "Additional report belongs to different weights")
        require(payload["lineage"]==["base"]+[k for k,_ in project.ledger.path(rev)],
                "Evaluation omits a parent or uses another branch")
        require(grade["eligible"],"A recorded test of the same weights did not pass. "
                "Inspect losses, unstable answers and required gains before grading this export.")
        require(runner.identity==payload["runtime"],"Use each test's original runtime")
        if report["id"] in self._ids:return
        self._ids.add(report["id"])
        self._checks.append(replay_check(report,runner))
        self._rows.append(dict(id=report["id"],revision=rev,
            runtime=payload["runtime"],panel=digest(payload["panel"])))

    def __call__(self,path):
        self.approved=False
        for check in self._checks:
            if check(path)is not True:return False
        self.approved=True
        return True

    def record(self):
        require(self.approved,"Tests have not passed on the exported model")
        fields=dict(type="workshop.test-set.v1",weights=self.key,reports=list(self._rows))
        return dict(**fields,id=digest(fields))
