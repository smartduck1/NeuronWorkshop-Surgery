"""Run the loop-surgery workflow on explicit projections in a Workshop project.

The historical name is retained for discovery. Supply any checkpoint, the
ordered list of gates and the factor names. No named model, GPU, network
server or tokenizer is assumed. These are physical weight updates.
"""
from workshop_core.spectrum import prepare,stage
from workshop_core.evaluation import evaluate
from workshop_core.campaign import Campaign


def build_surgical_loop_candidate(project,settings,*,parent="base",prepare_only=None,**options):
    """Stage the full proposal, or write portable groups.json for individual trials.

    For example, settings can be {"gates":["layer.4","layer.5"],"ramp":[0.01,0.02],
    "bands":[{"target":"B","right":"A","rank":1,"gain":1.05}]}.
    """
    if prepare_only is not None:
        return prepare(project,settings,prepare_only,parent=parent,**options)
    return stage(project,settings,parent=parent,**options)


def run_eval_arm(project,revision,panel,runner,**options):
    """Grade one candidate and its ancestors on all configured batches and repeats."""
    return evaluate(project,revision,panel,runner,**options)


def explore(project,prepared,history,validation,runner,*,parent="base"):
    """Open a resumable group study from a prepared directory. Call run and then diagnose."""
    from pathlib import Path
    return Campaign(project,history,Path(prepared)/"groups.json",validation,runner,parent=parent)
