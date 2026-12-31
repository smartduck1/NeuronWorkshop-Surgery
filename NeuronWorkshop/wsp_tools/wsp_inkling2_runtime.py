"""Local runtime interface rebuilt for caller-owned models and arbitrary inference engines.

Use PortableRuntime.open(path, history, runner=...) and ask(input), or pass a
function as forward for zero-export, resident inference. Every implant is a
recoverable child. Runtime prompts never select a file, command or checkpoint.
"""
from __future__ import annotations

from workshop_core.adapters import stage_lora,from_state
from workshop_core.common import require
from workshop_core.history import Project
from workshop_core.probe import preview
from workshop_core.resident import Resident,checkout
from workshop_core.runners import Sequential,runner_from_config,batches,response


class PortableRuntime:
    """Keep the convenience of switching a live model without requiring a specific tokenizer or engine."""
    def __init__(self,project,*,runner=None,forward=None,revision="base",cache_bytes=256<<20):
        self.engine=(runner_from_config(runner,trusted=project.trusted)if type(runner)is dict else runner)
        require((self.engine is None or callable(self.engine))and
                (forward is None or callable(forward)),"Expected a local runner or callable")
        self.forward=forward
        self.session=Resident(project,revision=revision,cache_bytes=cache_bytes)
        self.project=project
        self.closed=False

    @classmethod
    def open(cls,model,history,*,trusted=False,**options):
        """Open or create a history, with a caller-supplied runtime or forward function."""
        return cls(Project(model,history,trusted=trusted),**options)

    @classmethod
    def from_pretrained(cls,model,*,history,**options):
        """Open a local file. Network resolution of model identifiers is deliberately absent."""
        return cls.open(model,history,**options)

    def _active(self):
        require(not self.closed,"The runtime is closed")

    @property
    def revision(self):
        self._active()
        return self.session.revision

    def checkout(self,revision):
        """Select a verified branch. Does not replace the source files."""
        self._active()
        self.project.verify(revision)
        self.session.select(revision)
        return revision

    def rollback(self):
        """Select the parent. The previous selection remains reusable by its ID."""
        current=self.revision
        require(current!="base","At the original checkpoint")
        return self.checkout(self.project.ledger.read(current)["parent"])

    def apply(self,recipe,*,source_dir=None):
        self._active()
        return self.session.stage(recipe,source_dir=source_dir)

    def apply_safetensors_implant(self,adapter,**settings):
        """Stage explicit A/B factor pairs. For dense values use capture instead."""
        result=stage_lora(self.project,adapter,parent=self.revision,**settings)
        self.checkout(result["revision"])
        return result

    def capture(self,state,**options):
        """Import the changed values from a named mapping or PyTorch module."""
        return self.checkout(from_state(self.project,state,parent=self.revision,**options))

    def ask(self,sample,*,revision=None,details=False):
        """Forward one input. A native callback may accept any object, including images and audio."""
        self._active()
        if self.forward is not None:
            require(not details,"Custom forwards return their own native result")
            return self.session.run(self.forward,sample,revision=revision)
        require(self.engine is not None,"Provide an inference engine")
        key=self.revision if revision is None else revision
        result=preview(self.project,key,dict(inputs=[sample],repeats=1),self.engine,against=key)
        record=result["rows"][0]["after"][0]
        if details:return record
        require(record["stop"]=="stop","Incomplete result. Use details=True for the partial observation.")
        return record["answer"]

    def preview(self,inputs,*,against="base",**options):
        """Compare ungraded answers and available layer or token traces."""
        require(self.engine is not None,"Provide a registered engine for repeatable previews")
        return preview(self.project,self.revision,inputs,self.engine,against=against,**options)

    def temporary_model(self,**options):
        """Use as a context manager to pass a short-lived native artifact to a separate engine."""
        return checkout(self.project,self.revision,**options)

    def verify(self):
        return self.project.verify(self.revision)

    def evaluate(self,panel,**options):
        self._active()
        require(self.engine is not None,"Provide an independent engine for scoring")
        return self.session.score(panel,self.engine,**options)

    def finalize(self,output,*,evidence=None,weights_only=False,guards=()):
        """Open a fresh native model and rerun the supplied tests before a graded export."""
        from workshop_core.consensus import ReplaySuite
        replay=None
        if evidence is not None:
            require(self.engine is not None,"Provide the original evaluation runtime")
            replay=ReplaySuite(self.project,self.revision,evidence,self.engine,
                                additional=[(item,self.engine)for item in guards])
        else:require(not guards,"Guards need primary evidence")
        return self.project.bake(self.revision,output,evidence=evidence,weights_only=weights_only,replay=replay)

    def close(self):
        """Drop this session's cache and release its callbacks. Keep all saved edits."""
        self.session.clear()
        self.forward=None
        self.engine=None
        self.closed=True

    def __enter__(self):
        self._active()
        return self

    def __exit__(self,*args):
        self.close()


Inkling2CognitiveRuntime=PortableRuntime
__all__=["PortableRuntime","Inkling2CognitiveRuntime"]
