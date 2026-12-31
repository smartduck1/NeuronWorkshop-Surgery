"""Read verified Workshop evidence through the earlier multi-parent history interfaces.

The model and edit journal stay in place. The table retains a representative
answer per condition only after verifying all repeats give the same grade.
Use the full Workshop report for individual checks, continuous errors and releases.
"""
from __future__ import annotations
from pathlib import Path
from workshop_core.common import canonical,digest,loads,require,name_ok,inside,load
from workshop_core.evaluation import check_evidence,_rows
from .history import token


def _copy(value):return loads(canonical(value))


class EvidenceTable:
    """Interpret saved branch reports as verified, binary task outcomes across revisions."""
    def __init__(self,project,reports,*,suite="study"):
        self.project=project
        self.suite=token(suite)
        self._nodes={}
        self._results={}
        self._answers={}
        self._spec=None
        self._campaign=None
        self._responses={}
        if type(reports)not in (tuple,list):reports=[reports]
        require(reports,"Choose one or more evaluation reports")
        for report in reports:self._add(report)

    def _add(self,report):
        project=self.project
        payload,summary=check_evidence(report)
        revision=payload["revision"]
        project.verify(revision)
        line=["base"]+[rev for rev,_ in project.ledger.path(revision)]
        require(payload["lineage"]==line and payload["base"]==project.base_id and
                project.logical_id(revision)==payload["tensor_id"]and project.model.schema()==payload["schema"],
                "Evidence and local checkpoint lineage differ")
        panel=payload["panel"]
        spec=dict(panel=panel,engine=payload["runtime"])
        if self._spec is None:self._spec=_copy(spec)
        require(self._spec==spec,"Different evaluation panels or runtimes")
        for i,rev in enumerate(line):
            rows=payload["runs"][rev]
            passes=[(w,r)for w in panel["batches"]for r in range(panel["repeats"])]
            grades=[_rows(panel,payload["runtime"],w,r,row)for (w,r),row in zip(passes,rows,strict=True)]
            outcomes={}
            values={}
            variants={}
            for c in panel["cases"]:
                k=c["id"]
                observations=[p[k]for p in grades]
                bits={z["ok"]for z in observations}
                require(len(bits)==1 and None not in bits,"Unstable or incomplete repeated grade for "+k)
                require(len({tuple(z.get("checks",()))for z in observations})==1,
                        "Unstable per-item checks for "+k)
                outcomes[k]=observations[0]["ok"]
                values[k]=observations[0]["answer"]
                variants[k]=sorted(set(z["answer"] for z in observations))
            if rev in self._nodes:
                require(self._results[rev]["grades"]==outcomes,"Disagreement across repeated branches")
                for key,choices in variants.items():
                    current=self._responses[rev][key]
                    self._responses[rev][key]=sorted(set(current)|set(choices))
                continue
            parents=[line[i-1]]if i else []
            self._nodes[rev]=dict(label=rev,parents=parents,physical_parents=parents,
                weight_sha=project.logical_id(rev),params={})
            self._answers[rev]=values
            self._responses[rev]=variants
            self._results[rev]=dict(label=rev,suite=self.suite,suite_hash=digest(self._spec),
                revision=rev,grades=outcomes,run_hash=digest(rows))

    @classmethod
    def campaign(cls,study,*,suite="study"):
        """Connect a complete measured factorial to the attribution tool without copying any model."""
        from workshop_core.campaign import _exclusive
        from workshop_lab.evidence.cube import word
        n=study.n
        require(n<=10,"Use Campaign.diagnose for a larger study")
        with _exclusive(study.folder):
            records,control,head=study._read()
            require(len(records)+1==1<<n and all(r["usable"]for r in records.values()),
                    "Complete all switch configurations before full attribution")
            obj=None
            for i,mask in enumerate(records):
                path=inside(study.folder,f"trials/{i:09d}/evidence.json")
                report=load(path,limit=512<<20)
                require(report["id"]==records[mask]["report"],"A trial changed")
                if obj is None:obj=cls(study.project,report,suite=suite)
                else:obj._add(report)
            labels={"0":study.parent}
            for m in range(1,1<<n):labels[str(m)]=records[word(m,n)]["revision"]
            require(len(set(labels.values()))==1<<n,"Indistinguishable trial identifiers")
            for m in range(1,1<<n):
                item=obj._nodes[labels[str(m)]]
                item["params"]["active"]=[k for i,k in enumerate(study.labels)if m&1<<i]
                item["parents"]=[labels[str(m^1<<i)]for i in range(n)if m&1<<i]
            obj._campaign=dict(factors=study.labels,members=labels,ledger=head)
            return obj

    def signature(self,*,errors=0,erasures=0,nodes=100000,revisions=None,runner=None,scratch=None):
        """Find questions that distinguish known checkpoints on a development panel.

        Pass the original runner to re-grade the smaller panel across every
        checkpoint, batch size and repetition. This can expose context effects
        that were invisible in the full experiment. Keep final tests separate.
        """
        from .fingerprint import design,_observe
        from workshop_core.resident import checkout
        panel=_copy(self._spec["panel"])
        require(panel.get("split") in ("train","validation"),"Design on training or validation examples only")
        ordered=[c["id"]for c in panel["cases"]]
        if revisions is None:revisions=self.names()
        require(type(revisions)in (list,tuple)and len(revisions)==len(set(revisions))
                and all(r in self._results for r in revisions),"Use distinct, known checkpoints")
        codes={r:"".join("1"if self._results[r]["grades"][k]else "0"for k in ordered)for r in revisions}
        result=design(ordered,codes,errors=errors,erasures=erasures,nodes=nodes)
        result.update(reference=digest(self._spec),runtime=self._spec["engine"],verified=False)
        if runner is not None:
            require(runner.identity==result["runtime"],"Replay with the original runtime")
            indices=list(result["indices"])
            need=max(panel["batches"])-len(indices)
            if need>0:indices.extend([i for i in range(len(ordered))if i not in indices][:need])
            panel["cases"]=[panel["cases"][i]for i in sorted(indices)]
            for rev in revisions:
                with checkout(self.project,rev,scratch=scratch)as path:
                    grades=_observe(path,runner,panel,result["ids"])
                require(grades==result["codes"][rev]and runner.identity==result["runtime"],
                        "The smaller panel changed the grades or runtime. Keep the full panel")
            result.update(verified=True,panel=panel,probe_size=len(panel["cases"]))
        return result

    def explain(self):
        """Return per-question credit, hidden losses and recoveries in the logical switch graph."""
        from .attribution import explain
        require(self._campaign is not None,"Build the table using EvidenceTable.campaign")
        report=explain(self,self.suite,self._campaign)
        return dict(report,ledger=self._campaign["ledger"],scope="validation",parents="logical switch subsets")

    def _read(self,kind,key):
        if kind=="suites"and key==self.suite:return _copy(self._spec)
        require(kind=="runs/"+self.suite and key in self._nodes,"Unknown observation")
        return _copy(self._results[key])

    def names(self,kind="nodes"):
        if kind=="suites":return [self.suite]
        return list(self._nodes)if kind in ("nodes","runs/"+self.suite)else []

    def node(self,key):
        return _copy(self._nodes[key])

    def ancestors(self,key):
        require(key in self._nodes,"Unknown observation")
        items=[]
        seen=set()
        pending=[(key,False)]
        while pending:
            name,visited=pending.pop()
            if visited:items.append(name)
            elif name not in seen:
                seen.add(name)
                pending.append((name,True))
                pending.extend((v,False)for v in self._nodes[name]["parents"])
        return items

    def verify(self,key):
        """Recheck the physical revision separately from alternative logical switch parents."""
        self.project.verify(key)
        require(self._nodes[key]["weight_sha"]==self.project.logical_id(key),"Model changed")

    def cases(self,suite):
        require(suite==self.suite,"Unknown suite")
        rows={}
        for case in self._spec["panel"]["cases"]:
            rows[case["id"]]=dict(id=case["id"],group=case.get("group",case["id"]),exact=True,
                accept=[canonical(x).decode()for x in case["accept"]],panel_case=_copy(case))
        return rows

    def answers(self,suite,key,deep=False):
        require(suite==self.suite,"Unknown suite")
        if deep:self.verify(key)
        return _copy(self._answers[key])

    def variants(self,key):
        """All observed answers per case. Decode the JSON strings back to their native types."""
        return {k:[loads(z)for z in values]for k,values in self._responses[key].items()}

    def compare(self,baseline="base",nodes=None):
        """Analyze verified cases by condition and compare the cost of alternate checkpoints."""
        from workshop_lab.device import impact,rescue
        if nodes is None:nodes=[k for k in self.names()if k!=baseline]
        return dict(impact=impact.report(self,self.suite,baseline,nodes),
                    alternatives=rescue.compare(self,self.suite,baseline),
                    scope="stable binary grades",metric="case accuracy",
                    identity="logical model digest")


__all__=["EvidenceTable"]
