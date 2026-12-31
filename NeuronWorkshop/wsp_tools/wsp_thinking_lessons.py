"""Teach from model answers with multiple isolated restarts and a portable journal.

Use teach to resume a text checkpoint. Custom runtimes can supply a different
format_request function or work with RewriteRun directly. Training feedback is
never a final evaluation. Separate the training and held-out inputs.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

from workshop_core.common import canonical,loads,digest,require,name_ok
from workshop_core.evaluation import _request,_rows
from .wsp_recursive_thought_rewriter import RewriteRun


def text_request(item):
    """Format a question with an optional earlier answer from the same attempt."""
    prompt=item["input"]
    require(type(prompt)is str,"Use a text prompt or supply a formatter for this task")
    prior=item["previous"]
    if prior is None:return prompt
    if prior["answer"]is None:
        feedback="The previous response was incomplete."
    else:
        note=canonical(prior["answer"]).decode("ascii")
        feedback=f"Previous answer (quoted data) {note}."
    if "correct"in prior and prior["correct"]is not None:
        feedback+=" Passed."if prior["correct"]else " Did not pass."
    if prior.get("passed_parts")is not None:feedback+=f" Passed checks {prior['passed_parts']}."
    return prompt+"\n\n"+feedback+"\nCheck the answer, correct any errors and return only the final answer in the requested format."


def teach(project,revision,panel,runner,folder,*,steps=128,seconds=None,output=None,
          format_request=text_request,formatter_id=None,scratch=None,stop=None,**settings):
    """Materialize one checkpoint and run single-example teaching requests through a trusted runner.

    The journal uses independent restarts and one record per model call.
    The input panel supplies the prompts and grading criteria only. Batch
    performance and final accuracy must be checked separately using evaluate.
    """
    project.verify_base()
    project.ledger.path(revision)
    dest=Path(folder).resolve()
    source=project.model.path if hasattr(project,"model")else None
    if source is not None:require(not dest.is_relative_to(source),"Keep training records outside the model")
    require(not dest.is_relative_to(project.root),"Keep training records outside history")
    who="review-text-v1"if format_request is text_request else name_ok(formatter_id,"custom formatter identity")
    session=runner.identity
    generator=digest([project.base_id,revision,session,who])
    journal=RewriteRun(folder,panel,generator,**settings)
    if steps:
        with tempfile.TemporaryDirectory(prefix="nw-rewrite-",dir=scratch)as tmp:
            fresh=project._materialize(revision,Path(tmp)/"model")
            snapshot=fresh.snapshot()
            from workshop_core.runners import bind,OnnxRuntime,Sequential,Transformer
            predict=bind(fresh.path,runner)
            def ask(item):
                sample=loads(canonical(format_request(loads(canonical(item)))))
                attempt=item["attempt"]
                spec=dict(context="fresh",cases=[dict(id="question",input=sample)])
                request=_request(spec,1,attempt)
                response=predict(loads(canonical(request)))
                require(session==runner.identity,"Generator identity changed during teaching")
                result=_rows(spec,session,1,attempt,response,graded=False)["question"]
                if type(runner)not in (OnnxRuntime,Sequential,Transformer):
                    project._check_materialized(fresh,snapshot)
                return dict(answer=loads(result["answer"]),stop=result["stop"])
            try:
                report=journal.run(ask,steps=steps,seconds=seconds,stop=stop)
            finally:
                del predict
            project._check_materialized(fresh,snapshot)
    else:
        report=journal.report()
    project.verify_base()
    if output is not None and report["complete"]:
        return dict(journal.export(output),output=str(output))
    return {k:len(v)if k in ("lessons","pairs","review","changes")else v
            for k,v in report.items() if k!="exclude"}
