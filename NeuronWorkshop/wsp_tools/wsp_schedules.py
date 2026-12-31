"""Track correctness across repeated batch layouts. No PyTorch dependency."""

from __future__ import annotations
import copy
from pathlib import Path
from .wsp_chaintrace import need, digest, split


def _index(grid, ids):
    need(
        isinstance(grid, dict) and grid and all(type(k) is str and k.strip() for k in grid),
        "supply named schedules",
    )
    schedule = {}
    for mode, row in sorted(grid.items()):
        need(
            isinstance(row, dict)
            and row
            and all(
                type(k) is str and k and (v is None or type(v) is bool) for k, v in row.items()
            ),
            "case grades must be true, false or unknown",
        )
        if ids is None:
            ids = set(row)
        need(ids == row.keys(), "mismatched cases")
        schedule[mode] = row
    return schedule, ids


def survival(baseline, candidate, *protected):
    """True, False, or None per case, indexed by fixed run names.

    Preserve the union of earlier wins even if an earlier win happened once.
    Distinguish new wins on every run from stabilizing an intermittent win.
    Unknown outcomes block any promotion. No label strings are compared here.
    """
    prior, ids = _index(baseline, None)
    after, _ = _index(candidate, ids)
    need(prior.keys() == after.keys(), "unmatched runs")
    refs = [prior]
    for r in protected:
        other, _ = _index(r, ids)
        need(prior.keys() == other.keys(), "unmatched references")
        refs.append(other)
    pending = []
    new = []
    stabilized = []
    held = []
    missed = []
    regressed = []
    intermittent = []
    first = {}
    base_hits = common = 0
    before_hits = {k: set(n for n, v in d.items() if v is True) for k, d in prior.items()}
    hits = {k: set(n for n, v in d.items() if v is True) for k, d in after.items()}
    counts = {}
    for name, now in hits.items():
        was = before_hits[name]
        counts[name] = dict(
            before=len(was), after=len(now), gained=len(now - was), lost=len(was - now)
        )
    for k in sorted(ids):
        old = [ref[r][k] for ref in refs for r in prior]
        current = [after[r][k] for r in prior]
        parent_all = all(prior[r][k] is True for r in prior)
        base_hits += parent_all
        if None in old or None in current:
            pending.append(k)
        if True in current and False in current:
            intermittent.append(k)
        if all(current):
            common += 1
            if all(a is False for a in old):
                new.append(k)
            elif True in old:
                held.append(k)
                if not parent_all:
                    stabilized.append(k)
        elif True in old:
            missed.append(k)
            first[k] = next(r for r in prior if after[r][k] is not True)
            if parent_all:
                regressed.append(k)
    return dict(
        cases=len(ids),
        runs=len(prior),
        before_all=base_hits,
        after_all=common,
        required=len(held) + len(missed),
        retained=len(held),
        gains=new,
        stabilized=stabilized,
        missing=missed,
        consistent_losses=regressed,
        intermittent=intermittent,
        pending=pending,
        first_missing_schedule=first,
        by_run=counts,
        clear=not pending and not missed,
        identity=digest([baseline, candidate, *protected]),
    )


def _panels(group):
    from .wsp_live_surgery import checked

    need(
        isinstance(group, dict)
        and len(group) >= 2
        and all(type(k) is str and k.strip() for k in group),
        "need at least two named schedules",
    )
    indexed = {}
    for schedule, passes in group.items():
        need(
            type(passes) in (list, tuple) and len(passes) >= 2,
            "repeat every schedule at least twice",
        )
        for i, rows in enumerate(passes):
            name = f"{i + 1}/{schedule}"
            indexed[name] = checked(rows)
    return indexed


def cluster_report(rows, clusters):
    """Sensitivity bounds for unknown responses, never promotion criteria.

    Each panel is reduced to an all-repetitions grade per case. A known
    failure refutes an all-run success. For a pending sequence, report
    both extreme completions and keep automatic promotion closed.
    """
    if "." in (__package__ or ""):
        from ..neuronkit.effects import paired
    else:
        from neuronkit.effects import paired
    ids = sorted(next(iter(rows[0].values())))
    need(
        isinstance(clusters, dict)
        and set(clusters) == set(ids)
        and all(type(k) is str and k.strip() for k in clusters.values())
        and len(set(clusters.values())) > 1,
        "supply one named cluster per prompt, at least two groups",
    )
    labels = [clusters[i] for i in ids]

    def grades(row):
        sure = [all(r[i] is True for r in row.values()) for i in ids]
        possible = [all(r[i] is not False for r in row.values()) for i in ids]
        return sure, possible

    def effect(a, b):
        r = paired(a, b, labels)
        for f in ("gained", "lost"):
            r[f] = [ids[i] for i in r[f]]
        return r

    a, b = grades(rows[0])
    c, d = grades(rows[1])
    if a == b and c == d:
        return dict(status="determined", paired=effect(a, c), identity=digest(clusters))
    return dict(
        status="unresolved", lower=effect(b, c), upper=effect(a, d), identity=digest(clusters)
    )


def compare_schedules(parent, candidate, *references, require_gain=True, clusters=None):
    """Compare full free token runs, including individual test inputs for code."""
    need(type(require_gain) is bool, "invalid gain setting")
    all_sets = [_panels(group) for group in (parent, candidate, *references)]
    start = all_sets[0]
    first = next(iter(start.values()))
    # Match each token sequence and each individual test verdict everywhere,
    # including two non-baseline passes which agreed on their answer tokens.
    identity = {}
    for key, v in first.items():
        identity[key] = (
            v["prompt_ids"],
            v["context"],
            v["tokenizer"],
            v["rubric"],
            len(v.get("checks", [])),
        )
    known = {}
    rows = []
    individual = []
    for variants in all_sets:
        need(variants.keys() == start.keys(), "run identifiers or repetitions drifted")
        grid = {}
        sub = {}
        for mode, items in variants.items():
            need(items.keys() == first.keys(), "case panel drift")
            grid[mode] = {}
            sub[mode] = {}
            for k, r in items.items():
                i = (
                    r["prompt_ids"],
                    r["context"],
                    r["tokenizer"],
                    r["rubric"],
                    len(r.get("checks", [])),
                )
                need(
                    i == identity[k],
                    "different task, prompt, tokenizer, context, rubric or input checks",
                )
                obs = k, tuple(r["ids"]), r["stop"]
                truth = (r["answer"], r["ok"], tuple(r.get("checks", [])))
                need(
                    known.setdefault(obs, truth) == truth, "decoder, grader or input outcome drift"
                )
                done = r["stop"] == "stop"
                grid[mode][k] = r["ok"] if done else None
                for j, flag in enumerate(r.get("checks", [])):
                    sub[mode][f"{j}/{k}"] = flag if done else None
        rows.append(grid)
        individual.append(sub)
    result = survival(*rows)
    inputs = survival(*individual) if any(next(iter(individual)).values()) else None
    forks = {}
    rewrites = set()
    for name, previous in start.items():
        now = all_sets[1][name]
        diff = {}
        for k, b in now.items():
            a = previous[k]
            n = split(a["ids"], b["ids"])
            if n is None and a["stop"] == b["stop"]:
                continue
            same = a["ok"] is True and b["ok"] is True and a["stop"] == b["stop"] == "stop"
            if same:
                rewrites.add(k)
            diff[k] = dict(
                first=n if n is not None else len(a["ids"]),
                before=a["ok"],
                after=b["ok"],
                equivalent=same,
            )
        if diff:
            forks[name] = diff
    result.update(
        input_cases=inputs,
        rewritten=sorted(rewrites),
        forks=forks,
        complete_evidence=digest([parent, candidate, *references]),
    )
    if clusters is not None:
        result["cluster_impact"] = cluster_report(rows, clusters)
    result["eligible"] = (
        result["clear"]
        and (inputs is None or inputs["clear"])
        and (not require_gain or bool(result["gains"] or result["stabilized"]))
    )
    return result


class ScheduleChain:
    """Use in place of LiveChain for multiple batch sizes and permutations.

    Each observer takes the same model and returns the complete, independently
    graded panel. Embedding identifiers, cases and rubrics must stay fixed.
    The named observers choose the layout. A run label cannot prove the layout
    actually changed. Preserve the executed order and batch size in run notes.
    """

    def __init__(
        self,
        observers,
        *,
        repeats=2,
        references=(),
        directory=None,
        require_gain=True,
        clusters=None,
    ):
        need(
            type(repeats) is int
            and repeats >= 2
            and isinstance(observers, dict)
            and len(observers) >= 2
            and all(type(k) is str and k.strip() and callable(v) for k, v in observers.items())
            and type(require_gain) is bool,
            "need multiple named observers and repeats",
        )
        self.observers = dict(observers)
        self.repeats = repeats
        self.references = copy.deepcopy(list(references))
        for v in self.references:
            _panels(v)
        self.require_gain = require_gain
        self.clusters = copy.deepcopy(clusters)
        self.events = []
        self.directory = Path(directory) if directory is not None else None
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=False)

    def journal(self, model, directory, *, identity, resume=False, **options):
        from .wsp_live_surgery import LiveChain

        return LiveChain.journal(
            self, model, directory, identity=identity, resume=resume, **options
        )

    def baseline(self, model):
        from .wsp_live_surgery import checked

        records = {k: [] for k in self.observers}
        for _ in range(self.repeats):
            for key, get in self.observers.items():
                records[key].append(list(checked(get(model)).values()))
        return records

    def assess(self, model, parent, label, *, limits=True, identity=None):
        from .wsp_live_surgery import immutable

        need(
            type(limits) is bool and type(label) is str and label.strip(), "invalid limits or label"
        )
        next_panel = self.baseline(model)
        verdict = compare_schedules(
            parent,
            next_panel,
            *self.references,
            require_gain=self.require_gain,
            clusters=self.clusters,
        )
        verdict.update(label=label, limits=limits, accepted=limits and verdict["eligible"])
        if self.directory is not None:
            verdict["record"] = str(len(self.events)).zfill(6) + ".json"
            immutable(
                self.directory / verdict["record"],
                dict(
                    identity=identity,
                    verdict=verdict,
                    parent=parent,
                    proposed=next_panel,
                    references=self.references,
                    clusters=self.clusters,
                ),
            )
        self.events.append(copy.deepcopy(verdict))
        return verdict


def trace_schedules(nodes, *, protected=()):
    """Re-grade one tree in each executed layout and repetition.

    The parent-first input has name, parent, rows. Here rows is the ordinary
    ScheduleChain.baseline output. An edge audit protects all earlier wins
    along that branch, even ones observed only once. The per-run histories
    report first observed losses and recoveries, without assuming monotonic
    behavior. Incomplete observations stay under review.
    """
    from .wsp_live_surgery import trace

    rows = list(nodes)
    need(bool(rows), "empty schedule tree")
    refs = tuple(protected)
    panels = {}
    history = {}
    records = []
    groups = {}
    for i, node in enumerate(rows):
        name = node["name"]
        parent = node["parent"]
        need(
            type(name) is str
            and name.strip()
            and name not in panels
            and ((i == 0 and parent is None) or (i > 0 and parent in panels)),
            "invalid scheduled checkpoint order",
        )
        grid = node["rows"]
        sets = _panels(grid)
        if i == 0:
            groups = {k: [] for k in sets}
        need(groups.keys() == sets.keys(), "scheduled checkpoints do not match")
        for k, v in sets.items():
            groups[k].append(dict(name=name, parent=parent, rows=list(v.values())))
        prior = history.get(parent, ())
        report = compare_schedules(
            panels.get(parent, grid),
            grid,
            *(panels[p] for p in prior[:-1]),
            *refs,
            require_gain=False,
        )
        # A historical check never authorizes an edit.
        report.pop("eligible")
        records.append(dict(name=name, parent=parent, by_run={}, retention=report))
        history[name] = prior + (name,)
        panels[name] = grid
    for k, sequence in groups.items():
        for record, entry in zip(records, trace(sequence), strict=True):
            record["by_run"][k] = entry
    return records
