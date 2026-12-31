"""Finish synchronous checkpointed work at a safe stage boundary.

The caller supplies a finite sequence of stages and a time estimate for
each. This is cooperative admission control. It never kills a callback.
Use small, recoverable stages. A slow operation or I/O stall can overrun
the estimate. Leave independent time for cleanup and external deadlines.
No worker or timer survives the call. No task execution occurs on import.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from time import monotonic
import math
from .campaign import Campaign
from .object_store import require


@dataclass(frozen=True)
class Step:
    """A single Campaign request. Inputs must include all result-affecting choices."""

    name: str
    inputs: dict
    run: Callable
    seconds: float
    verify: Callable | None = None
    consume: bool = False


@dataclass(frozen=True)
class Progress:
    results: tuple
    elapsed: float
    reason: str
    next_index: int
    head: str

    def report(self):
        """Return restart information and the receipt for the last journal entry."""
        n = len(self.results)
        hits = sum(int(z.cached) for z in self.results)
        return dict(
            complete=self.reason == "complete",
            reason=self.reason,
            processed=n,
            hits=hits,
            fresh=n - hits,
            next_index=self.next_index,
            elapsed=self.elapsed,
            head=self.head,
        )


def _number(x):
    return type(x) in (int, float) and 0 <= x < 1e12 and math.isfinite(x)


def advance(
    campaign,
    steps,
    *,
    seconds,
    reserve=2.0,
    max_new=None,
    chain=False,
    cancelled=None,
    clock=monotonic,
):
    """Run consecutive requests. Replay cached receipts without repeating work.

    Use the same full sequence on resume. A stop callback must return a bool.
    chain=True binds each step to the preceding receipt. With consume=True
    a step receives that receipt as its only argument. Use chain=False when
    stages are independent. Each estimate includes callback, verification
    and publication time. Admission checks happen again inside the writer
    lock. Cache reads also take time. A hard deadline needs an extra margin.
    """
    require(
        isinstance(campaign, Campaign)
        and isinstance(steps, (tuple, list))
        and 0 < len(steps) <= 100000
        and _number(seconds)
        and _number(reserve)
        and type(chain) is bool
        and (max_new is None or type(max_new) is int and max_new >= 0)
        and (cancelled is None or callable(cancelled))
        and callable(clock),
        "invalid journal, steps or time window",
    )
    start = clock()
    last = start
    require(_number(start), "invalid monotonic clock")

    def elapsed():
        nonlocal last
        tick = clock()
        require(_number(tick) and tick >= last, "the clock moved backwards")
        last = tick
        return tick - start

    steps = tuple(steps)
    require(
        all(
            isinstance(s, Step)
            and type(s.name) is str
            and 0 < len(s.name) <= 256
            and type(s.inputs) is dict
            and callable(s.run)
            and _number(s.seconds)
            and s.seconds > 0
            and type(s.consume) is bool
            and (not s.consume or (chain and i > 0))
            and (s.verify is None or callable(s.verify))
            for i, s in enumerate(steps)
        ),
        "invalid stage",
    )
    completed = []
    count = 0

    def reason(extra=0.0):
        if cancelled is not None:
            answer = cancelled()
            require(type(answer) is bool, "invalid cancellation response")
            if answer:
                return "cancelled"
        if elapsed() + reserve + extra >= seconds:
            return "time reserve"
        return None

    class Pause(Exception):
        pass

    outcome = "complete"
    for step in steps:
        stop = reason()
        if stop:
            outcome = stop
            break

        def enter():
            if max_new is not None and count >= max_new:
                raise Pause("new step limit")
            pending = reason(step.seconds)
            if pending:
                raise Pause(pending)
            return step.run(completed[-1]) if step.consume else step.run()

        prior = {"previous": completed[-1]} if completed and chain else None
        try:
            result = campaign.execute(
                step.name, step.inputs, enter, parents=prior, verify=step.verify
            )
        except Pause as exc:
            outcome = str(exc)
            break
        completed.append(result)
        if not result.cached:
            count += 1
    return Progress(tuple(completed), elapsed(), outcome, len(completed), campaign.db.head())


def demo(folder, *, resume=False, seconds=30.0, max_new=None):
    """Run three independent CPU choices, each followed by a separate test stage."""
    from pathlib import Path
    import torch, sys
    from safetensors.torch import save, load
    from .campaign import file_id
    from .readout import fingerprint
    from .object_store import canonical
    from . import weave
    from hashlib import sha256

    require(
        type(resume) is bool
        and _number(seconds)
        and (max_new is None or type(max_new) is int and max_new >= 0),
        "invalid session options",
    )
    seeds = (461926, 33671891, 977153)
    cases = [weave.demo(seed, columns=13) for seed in seeds]
    folder = Path(folder)
    src = {f.name: file_id(f) for f in Path(__file__).parent.glob("*.py")}
    config = dict(
        kind="window-1",
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        python=list(sys.version_info[:3]),
        seeds=list(seeds),
        sources=sha256(canonical(src)).hexdigest(),
        data=[c.identity() for c in cases],
    )
    journal = Campaign(folder, config, create=not resume)

    def fit(c):
        weight, info = weave.choose(c)
        return dict(
            levels=info["levels"], identity=info["identity"], tests=info["verified_mixtures"]
        ), {"weights": save({"weight": weight.contiguous()})}

    def measure(c, receipt):
        # Bind the saved proposal to the measured state, without reading test
        # labels during selection. The materialization checks the exact edit.
        w = load(journal.read(receipt, "weights"))["weight"]
        require(
            fingerprint(w) == receipt.metrics["identity"]
            and torch.equal(c.materialize(torch.tensor(receipt.metrics["levels"])), w),
            "edit changed before replay",
        )
        p = c.panel
        out = {}
        for k, term in enumerate(("fit", "development", "test")):
            j = torch.where(p.split == k)[0]
            out[term] = weave.assessment(p.states[j], p.accepted[j], p.weight, w, j)
        return dict(ready=all(v["improved"] for v in out.values()), results=out)

    steps = []
    for i, c in enumerate(cases):
        settings = dict(seed=seeds[i], identity=c.identity())
        steps.extend(
            [
                Step("choose", settings, lambda c=c: fit(c), 1.0),
                Step(
                    "measure", settings, lambda receipt, c=c: measure(c, receipt), 1.0, consume=True
                ),
            ]
        )
    state = advance(journal, steps, seconds=seconds, reserve=2.0, max_new=max_new, chain=True)
    print(state.report())
    for i, r in enumerate(state.results):
        if i % 2:
            scores = r.metrics["results"]["test"]
            print(
                "Seed",
                seeds[i // 2],
                "| earlier",
                scores["before_any"],
                "| verified",
                scores["after_all"],
                "| losses",
                len(scores["lost"]),
                "| replay",
                r.cached,
            )
    if state.reason != "complete":
        print("Resume with the same folder and --resume. No running work remains.")
    return state
