"""Offline result verification. Code checks use a restricted interpreter and never use eval or exec."""

from .wsp_live_surgery import (paired as paired, checked as checked, trace as trace, digest as digest,
                               compare as compare, need as need, prefix_leads as prefix_leads)
from .live_rubric import grade, review, earlier_proof, proof, full_clock

MODES = ("base", "donor", "proposal")


def mark(item, answer, stop):
    if item["kind"] == "function":
        from .code_checks import assessment

        return assessment(item, answer, stop)
    ok, why = review(item, answer, stop)
    clock = full_clock(item, answer, stop)
    evidence = earlier_proof(item, answer, stop) or proof(item, answer, stop)
    return dict(
        ok=bool(ok or evidence or clock),
        recorded=bool(ok or evidence),
        reason=evidence or clock or why,
        strict=bool(grade(item, answer, stop)[0]),
    )
