"""Model Frankenstining with explicit donor coordinates and separate behavioral confirmation.

Use Frankenstein(project, donor).match(plan) for donor suggestions based on
paired captures. Stage a proposal or compare groups before promotion. Existing
matrix edits and architecture growth use different histories by design.
"""
from __future__ import annotations

from workshop_core.archive import ArchiveProject
from workshop_core.common import require
from workshop_core.history import Project
from workshop_core.transplant import Alignment,Pair,stage_graft
from workshop_core.resize import stage_growth
from workshop_core.wiring import validate_matches,propose,compile_groups
from workshop_core.campaign import Campaign
from workshop_core.evaluation import evaluate


class Frankenstein:
    """One host and one donor. The donor can be replaced for the next revision."""
    def __init__(self,host,donor,*,parent="base",trusted=False):
        require(isinstance(host,(Project,ArchiveProject)),"Choose a tensor or structural project")
        host.ledger.path(parent)
        self.host=host
        self.donor=donor
        self.parent=parent
        self.trusted=trusted

    @staticmethod
    def combine(plan,output,*,source_dir=None,trusted=False):
        """Pack compatible dense or convolutional streams into one native model at several depths."""
        from workshop_core.weave import build
        return build(plan,output,source_dir=source_dir,trusted=trusted)

    @staticmethod
    def connect(project,layout,plan,*,parent="base",**options):
        """Stage new links in physical cross blocks of a combined model."""
        from workshop_core.weave import connect
        return connect(project,layout,plan,parent=parent,**options)

    @staticmethod
    def crossfit(project,layout,training,validation,*,parent="base",**options):
        """Fit only the named cross-stream connections. Keep original blocks fixed."""
        from workshop_core.crossfit import fit
        return fit(project,layout,training,validation,parent=parent,**options)

    @staticmethod
    def influence(project,layout,revision,examples,*,against="base",**options):
        """Check both directions by changing one input stream at a time."""
        from workshop_core.weave import influence
        return influence(project,layout,revision,examples,against=against,**options)

    def match(self,plan,*,source_dir=None):
        """Propose groups of matching connected weights from independent activation samples."""
        require(isinstance(self.host,Project),"Use a tensor project for matching")
        return propose(self.host,self.donor,plan,parent=self.parent,trusted=self.trusted,source_dir=source_dir)

    def _check(self,proposal):
        from workshop_core.common import digest
        require(proposal["parent"]==self.parent and proposal["base"]==self.host.base_id and
                proposal["id"]==digest({k:v for k,v in proposal.items()if k!="id"}),"Different plan or parent")

    def stage(self,proposal,*,selected=None,label="Connection experiment"):
        """Write only the chosen sites as a new reversible checkpoint."""
        self._check(proposal)
        return compile_groups(self.host,proposal,selected=selected,label=label)

    def search(self,proposal,folder,validation,runner,*,protect=(),goals=()):
        """Return a resumable campaign. Test groups individually, then search combinations."""
        self._check(proposal)
        request=dict(proposal["campaign"],references=list(protect),goals=list(goals))
        return Campaign(self.host,folder,request,validation,runner,parent=self.parent)

    def implant(self,plan,*,source_dir=None):
        """Use named channel IDs, orientation and optional maps or guard samples."""
        if isinstance(self.host,ArchiveProject):
            return stage_growth(self.host,self.donor,plan,parent=self.parent,
                                trusted=self.trusted,source_dir=source_dir)
        return stage_graft(self.host,self.donor,plan,parent=self.parent,
                           trusted=self.trusted,source_dir=source_dir)

    def score(self,revision,panel,runner,**options):
        """Repeat from the original and every intermediate revision using the caller's runner."""
        return evaluate(self.host,revision,panel,runner,**options)


__all__=["Frankenstein","Alignment","Pair","validate_matches","stage_graft","stage_growth"]
