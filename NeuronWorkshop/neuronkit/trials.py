"""Share one verified parent run across alternative sparse live surgeries.

A sweep changes no durable model state. Every candidate starts at the
same parent. Commit always reruns the live grader. Use an isolated copy
with deterministic evaluation and explicit per-run seeds.
"""

from __future__ import annotations
from dataclasses import dataclass
import copy
from hashlib import sha256
from collections.abc import Mapping
import torch
from .object_store import require, canonical
from .campaign import Campaign
from .ledger import GuardedSession, _signature


def _id(x):
    return sha256(canonical(x)).hexdigest()


def _plain(x):
    # The original token trace represents a pair of offsets as a tuple.
    # Normalize sequences once, so fresh and resumed verdicts agree.
    if isinstance(x, dict):
        require(all(type(k) is str for k in x), "non-string evidence key")
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x


def _policies(chain):
    names = sorted(getattr(chain, "observers", {}))
    return dict(
        schedules=names,
        require_gain=getattr(chain, "require_gain", True),
        repeats=getattr(chain, "repeats", None),
        repeat_check=getattr(chain, "repeat_check", None),
        references=_id(getattr(chain, "references", [])),
    )


@dataclass(frozen=True)
class Candidate:
    name: str
    parent: str
    evidence: str
    patch: dict
    verdict: dict
    revision: str | None
    cached: bool
    _seal: str

    @property
    def passed(self):
        return self.verdict.get("accepted") is True

    def public(self):
        """Aggregate counts only. Even names and per-case IDs can contain private data."""
        return dict(
            passed=self.passed,
            gained=len(self.verdict.get("gains", [])),
            stabilized=len(self.verdict.get("stabilized", [])),
            cached=self.cached,
            tensors=len(self.patch),
        )


def _prepared(session, changes, head):
    db = session.ledger
    with db._use():
        require(db.head_id == head, "parent changed during sweep")
        staged = db._prepare(changes)
        stamps = {name: sha256(record.pack()).hexdigest() for name, record in staged}
        frozen = {name: (record.index, record.after) for name, record in staged}
    return stamps, frozen


@torch.no_grad()
def sweep(session, candidates, *, campaign=None, protocol=None, limit=128, audit="each"):
    """Evaluate (label, changes) pairs, or a dict. No automatic promotion.

    When resuming through a Campaign specify protocol as a JSON object
    binding the grader, code, seeds, layouts, data and execution environment.
    A changed parent, reference, patch, protocol or baseline grade invalidates
    reuse. Only candidate grades may be cached. The parent is always observed.
    Never count a cache hit as an independent measurement.

    audit="each" checks the entire live model before and after every proposal.
    audit="endpoints" checks whole-model bytes at the endpoints only, with
    version and cell checks in between. This faster setting is for trusted
    local screening. It cannot detect out-of-band transient writes that
    restore themselves. No saving or resume in that mode.
    """
    require(
        isinstance(session, GuardedSession)
        and type(limit) is int
        and limit > 0
        and audit in ("each", "endpoints"),
        "invalid live session or options",
    )
    require(
        campaign is None
        or (
            isinstance(campaign, Campaign)
            and isinstance(protocol, dict)
            and protocol
            and audit == "each"
        ),
        "cached runs require a protocol and full checks",
    )
    db = session.ledger
    chain = session.chain
    parent = db.head_id
    settings = _policies(chain)
    with db._use():
        db._verify(parent)
        try:
            rows = chain.baseline(db.model)
            require(db._version == _signature(db.model), "baseline observer changed model")
            db._verify(parent)
            evidence = _id(rows)
        except BaseException:
            db._recover([])
            raise
    repeat = getattr(chain, "repetitions", [])
    extra = _id(repeat[-1]) if repeat and getattr(chain, "repeat_check", False) else None
    group = dict(
        parent=parent,
        baseline=evidence,
        repeated=extra,
        protocol=copy.deepcopy(protocol),
        settings=settings,
    )
    key = _id(group)
    anchor = None
    if campaign is not None:
        anchor = campaign.execute(
            "baseline",
            group,
            lambda: dict(digest=evidence),
            verify=lambda m: m == dict(digest=evidence),
        )
    result = {}
    items = candidates.items() if isinstance(candidates, Mapping) else candidates
    for name, changes in items:
        require(len(result) < limit, "trial limit exceeded")
        require(
            type(name) is str and name.strip() and name not in result, "invalid or duplicate label"
        )
        require(_policies(chain) == settings, "changed grading policy")
        stamp, values = _prepared(session, changes, parent)
        tag = dict(parent=parent, preview=True, patches=stamp, baseline=key)

        def trial():
            with db.trial(values, audit=audit == "each") as model:
                require(db.head_id == parent, "parent drift")
                v = copy.deepcopy(
                    chain.assess(model, copy.deepcopy(rows), name, identity=copy.deepcopy(tag))
                )
                require(isinstance(v, dict) and type(v.get("accepted")) is bool, "incomplete grade")
                require(_policies(chain) == settings, "grader changed policy")
            # A cached path to a former observer directory can be stale.
            v.pop("record", None)
            return dict(evidence=key, verdict=_plain(v), patches=stamp)

        if campaign is None:
            data = trial()
            revision = None
            hit = False
        else:

            def valid(m):
                return (
                    m.get("evidence") == key
                    and m.get("patches") == stamp
                    and isinstance(m.get("verdict"), dict)
                    and type(m["verdict"].get("accepted")) is bool
                )

            item = campaign.execute(
                "live",
                dict(label=name, patches=stamp),
                trial,
                parents={"base": anchor},
                verify=valid,
            )
            data = item.metrics
            revision = item.revision
            hit = item.cached
        certificate = _id([name, parent, key, stamp, data["verdict"], revision, hit])
        result[name] = Candidate(
            name, parent, key, stamp, data["verdict"], revision, hit, certificate
        )
    require(result, "no trials")
    db.verify()
    require(db.head_id == parent, "different final parent")
    return result


def confirm(session, receipt, changes, *, notes=None):
    """Check the parent and exact sparse payload, then obtain fresh live evidence."""
    require(
        isinstance(session, GuardedSession) and isinstance(receipt, Candidate) and receipt.passed,
        "need a passing preview",
    )
    require(
        receipt._seal
        == _id(
            [
                receipt.name,
                receipt.parent,
                receipt.evidence,
                receipt.patch,
                receipt.verdict,
                receipt.revision,
                receipt.cached,
            ]
        ),
        "preview changed",
    )
    stamp, frozen = _prepared(session, changes, receipt.parent)
    require(stamp == receipt.patch, "patch differs from preview")
    return session.commit(
        frozen,
        receipt.name,
        notes=dict(preview=receipt.evidence, trial=receipt.revision, details=notes),
    )
