"""Inspect one graded branch across every replay, with explicit recurrent loss episodes.

Use trace_report on stored evidence. No inference, native dependency, or model
file is required for replay. Supplying history adds the exact edited tensors at
each transition. This locates an observed boundary. A causal interpretation
needs an intervention on the named candidates.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .common import digest, loads, name_ok, require


def _metadata(payload, history):
    revisions = payload["lineage"]
    nodes = [
        dict(
            revision=rev,
            step=i,
            label="Original" if i == 0 else f"Checkpoint {i}",
            changes=[],
        )
        for i, rev in enumerate(revisions)
    ]
    if history is None:
        return nodes
    from .archive import ArchiveLog
    from .history import Ledger

    if isinstance(history, (Ledger, ArchiveLog)):
        ledger = history
    else:
        ledger = (
            ArchiveLog(history)
            if (Path(history) / "archive.json").is_file()
            else Ledger(history)
        )
    require(
        ledger.base_id == payload["base"], "History belongs to another starting point"
    )
    records = ledger.path(payload["revision"])
    require(
        [k for k, _ in records] == revisions[1:],
        "Checkpoint ancestry differs from evidence",
    )
    for node, (key, record) in zip(nodes[1:], records, strict=True):
        changes = []
        for item in record.get("changes", []):
            if "name" not in item:
                changes.append(
                    dict(
                        name=f"{item['left'] or 'new'} → {item['right'] or 'removed'}",
                        operations=["file"],
                        changed=None,
                        peak=None,
                        collateral=None,
                    )
                )
                continue
            m = item.get("metrics", {})
            changes.append(
                dict(
                    name=item["name"],
                    operations=[op["op"] for op in item.get("ops", [])],
                    changed=m.get("changed"),
                    peak=m.get("max_abs"),
                    collateral=m.get("collateral"),
                )
            )
        node.update(label=record.get("label", node["label"]), changes=changes)
    return nodes


def _trial(left, right, *, batch, repeat, tokens, content):
    from wsp_tools.wsp_chaintrace import compare

    from .evaluation import cascade

    row = dict(batch=batch, repeat=repeat, ok=right["ok"], stop=right["stop"])
    if "error" in right:
        row["error"] = right["error"]
    if "checks" in right:
        row["failed_checks"] = [
            i for i, v in enumerate(right["checks"]) if v is not True
        ]
    if content:
        row["answer"] = loads(right["answer"])
    if left is not None:
        d = compare(left, right, details=False)
        row.update(
            previous=left["ok"],
            first_difference=d["first"],
            unit="token" if tokens else "JSON byte",
            rewrite=d["rewritten"],
            same_text=d["same_text"],
        )
        if content:
            row.update(left=d["left"], right=d["right"])
        try:
            moves = cascade(left, right)
        except ValueError:
            row["incomparable_traces"] = True
        else:
            row.update(
                first_changed_layer=moves[0] if moves else None,
                changed_layers=len(moves),
                observed_layers=len(right.get("trace", [])),
            )
    return row


def _inspect(case, summary, tests, settings, tokens, labels, *, content):
    steps = []
    episodes = []
    required = case.get("protect", False)
    checks = set(case.get("protect_checks", []))
    seen_pass = False
    prior_good = None
    prior = None
    active = None
    for i, (rev, trial) in enumerate(zip(labels, tests, strict=True)):
        passed = all(r["ok"] is True for r in trial)
        unavailable = sum(r["ok"] is None for r in trial)
        total = sum(r["ok"] is True for r in trial)
        status = (
            "correct"
            if passed
            else "incomplete"
            if unavailable
            else "mixed"
            if total
            else "incorrect"
        )
        broken = sorted(
            k for k in checks if any(r["checks"][k] is not True for r in trial)
        )
        metric = summary.get("quality", {}).get("history")
        quality = metric[i] if metric else None
        risk = []
        if required and not passed:
            risk.append("answer")
        if broken:
            risk.append("subcheck")
        if quality and quality["blocked"]:
            risk.append("drift")
        detail = []
        for j, (width, rep) in enumerate(settings):
            previous = prior[j] if prior is not None else None
            detail.append(
                _trial(
                    previous,
                    trial[j],
                    batch=width,
                    repeat=rep,
                    tokens=tokens,
                    content=content,
                )
            )
        lost = bool(risk)
        change = ""
        if lost and active is None:
            active = dict(
                first=i,
                from_step=i - 1 if i else None,
                last_clear=prior_good,
                causes=risk,
                recovered=None,
            )
            episodes.append(active)
            change = "loss" if i else "base shortfall"
        elif lost:
            change = "still blocked"
        elif active is not None:
            active["recovered"] = i
            active = None
            change = "recovered"
        elif i and passed and not seen_pass:
            change = "new pass"
        elif i and any(row.get("rewrite") for row in detail):
            change = "correct rewrite"
        if not lost and passed:
            prior_good = i
        if any(r["ok"] is True for r in trial):
            required = True
            seen_pass = True
        # Gains in any completed input check become requirements at later steps.
        for row in trial:
            checks.update(j for j, ok in enumerate(row.get("checks", [])) if ok is True)
        steps.append(
            dict(
                step=i,
                revision=rev,
                status=status,
                correct=total,
                incomplete=unavailable,
                blocked=lost,
                issues=risk,
                failed_checks=broken,
                event=change,
                quality=quality,
                passes=detail,
            )
        )
        prior = trial
    require(
        summary["loss"] == steps[-1]["blocked"],
        "Detailed replay disagrees with the promotion gate",
    )
    first = next((episode["first"] for episode in episodes if episode["first"]), None)
    category = (
        "loss"
        if summary["loss"]
        else "review"
        if summary["review"]
        else "gain"
        if summary["gain"]
        else (
            "recovered"
            if episodes
            else "rewrite"
            if summary["rewrite"]
            else "held"
            if summary["after"]
            else "unresolved"
        )
    )
    result = dict(
        id=case["id"],
        group=case.get("group", "overall"),
        grade=case.get("grade", "exact"),
        outcome=category,
        first_loss=first,
        episodes=episodes,
        steps=steps,
        review=summary["review"],
    )
    if content:
        result["input"] = case["input"]
    return result


def trace_report(evidence, *, history=None, case=None, include_answers=False):
    """Regrade the evidence and find breaks, recoveries, and later relapses.

    Repeats and checkpoints are zero based. Tokens are reported only when
    the runtime returned token IDs. Otherwise the differing position is in
    the canonical JSON bytes. Prompt and answer content is opt-in.
    """
    require(type(include_answers) is bool, "Explicitly choose the content setting")
    from .evaluation import _rows, check_evidence

    payload, score = check_evidence(evidence)
    nodes = _metadata(payload, history)
    panel = payload["panel"]
    tests = panel["cases"]
    if case is not None:
        name_ok(case)
        tests = [c for c in tests if c["id"] == case]
        require(tests, "Unknown case ID")
    wanted = {c["id"] for c in tests}
    keys = payload["lineage"]
    settings = [(w, i) for w in panel["batches"] for i in range(panel["repeats"])]
    observations = {q: [] for q in wanted}
    explicit = {}
    for rev in keys:
        for seq in observations.values():
            seq.append([])
        for (w, i), reply in zip(settings, payload["runs"][rev], strict=True):
            rows = _rows(panel, payload["runtime"], w, i, reply)
            for q in wanted:
                observations[q][-1].append(rows[q])
            for row in reply["rows"]:
                present = "tokens" in row
                require(
                    present == explicit.setdefault(row["id"], present),
                    "Mixed token and JSON traces",
                )
    details = {q["id"]: q for q in score["cases"]}
    cases = [
        _inspect(
            c,
            details[c["id"]],
            observations[c["id"]],
            settings,
            explicit[c["id"]],
            keys,
            content=include_answers,
        )
        for c in tests
    ]
    for i, node in enumerate(nodes):
        state = [q["steps"][i] for q in cases]
        new = [q["id"] for q, row in zip(cases, state) if row["event"] == "loss"]
        node.update(
            passed=sum(r["status"] == "correct" for r in state),
            blocked=sum(r["blocked"] for r in state),
            started=new,
            recovered=[
                q["id"] for q, r in zip(cases, state) if r["event"] == "recovered"
            ],
        )
    return dict(
        type="workshop.trace.v1",
        evidence_id=digest(payload),
        base=payload["base"],
        revision=keys[-1],
        included_answers=include_answers,
        total_questions=score["questions"],
        split=panel.get("split", "test"),
        eligible=score["eligible"],
        passed=score["passed"],
        passes=score["passes_per_revision"],
        counts=dict(Counter(q["outcome"] for q in cases)),
        nodes=nodes,
        cases=cases,
    )


def document(report):
    """Produce an offline HTML trace with no external scripts or model dependencies."""
    import base64
    import hashlib

    from .common import canonical

    assets = Path(__file__).with_name("ui")
    js = (assets / "trace.js").read_text("utf-8")
    css = (assets / "trace.css").read_text("utf-8")
    script = js + "\nWorkshopTrace.start();"
    sri = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    data = (
        canonical(report)
        .decode()
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{sri}'; base-uri 'none'; form-action 'none'">
<title>Live Surgery · Branch history</title>
<style>{css}</style>
<body class="trace-shell"><main id="trace-view" class="trace-ui"><h1>Live Surgery</h1><p>Enable local JavaScript to explore the saved trace.</p></main>
<script id="trace-data" type="application/json">{data}</script>
<script>{script}</script></body></html>
"""


def commands(p, model=None):
    """Register portable replay and experiment commands on an argparse parser."""
    from .cli import _revision, _runtime, _trust

    sub = p.add_subparsers(dest="operation", required=True)
    for op, help_text in (
        ("verify", "Replay grades for all checkpoints without loading a model"),
        ("pinpoint", "Locate a single question and review every recorded repeat"),
        (
            "compare",
            "Measure a staged revision and all its ancestors in a fresh runtime",
        ),
    ):
        child = sub.add_parser(op, help=help_text, allow_abbrev=False)
        if op == "compare":
            if model is not None:
                child.set_defaults(model=Path(model))
                child.add_argument("history", type=Path)
                child.add_argument("revision")
                _trust(child)
            else:
                _revision(child)
            child.add_argument("panel", type=Path)
            child.add_argument(
                "--out",
                type=Path,
                required=True,
                help="new directory for full evidence and a report",
            )
            child.add_argument("--scratch", type=Path)
            _runtime(child)
        else:
            child.add_argument(
                "--file", type=Path, required=True, help="Workshop evaluation JSON"
            )
            child.add_argument(
                "--history", type=Path, help="also list edited tensors or changed files"
            )
            child.add_argument("--html", type=Path, help="new standalone report path")
            child.add_argument("--json", type=Path, help="new structured trace path")
        child.add_argument(
            "--id", required=op == "pinpoint", help="focus on a single case"
        )
        child.add_argument(
            "--include-answers",
            action="store_true",
            help="include private input, output and token details",
        )
    challenge = sub.add_parser(
        "challenge", help="Build a portable reasoning and code panel"
    )
    challenge.add_argument("--out", required=True, type=Path)
    challenge.add_argument(
        "--split", choices=["train", "validation", "test"], default="validation"
    )
    challenge.add_argument("--seed", type=int, default=8741)
    challenge.add_argument("--difficulty", type=int, default=2)
    challenge.add_argument("--size", type=int, default=6)
    challenge.add_argument("--batch", type=int, action="append")
    challenge.add_argument("--repeats", type=int, default=3)


def execute(args):
    """Run one local chain action. Never overwrite an existing result."""
    from .archive import ArchiveProject
    from .cli import _resolve, runner
    from .common import json_new, publish_dir, write_new
    from .evaluation import evaluate
    from .history import Project

    op = args.operation
    if op == "challenge":
        from wsp_tools.wsp_bench import challenge

        data = challenge(
            seed=args.seed,
            difficulty=args.difficulty,
            repeats=args.repeats,
            size=args.size,
            batches=args.batch or [1, 4],
            split=args.split,
        )
        json_new(args.out, data)
        return dict(panel=str(args.out), questions=len(data["cases"]), split=args.split)
    if op == "compare":
        require(not args.out.exists(), "Choose a new output directory")
        if (args.history / "archive.json").is_file():
            project = ArchiveProject(args.model, args.history, create=False)
        else:
            project = Project(
                args.model, args.history, trusted=args.trusted, create=False
            )
        revision = _resolve(project, args.revision)
        evidence = evaluate(
            project, revision, args.panel, runner(args), temp_dir=args.scratch
        )
        trace = trace_report(
            evidence,
            history=project.ledger,
            case=args.id,
            include_answers=args.include_answers,
        )
        with publish_dir(args.out) as out:
            json_new(out / "evidence.json", evidence)
            write_new(out / "trace.html", document(trace))
            json_new(out / "trace.json", trace)
        locations = dict(directory=str(args.out))
    else:
        outputs = [p for p in (args.html, args.json) if p]
        require(
            len(set(p.resolve() for p in outputs)) == len(outputs)
            and all(not p.exists() for p in outputs),
            "Choose a new, distinct filename for each result",
        )
        trace = trace_report(
            args.file,
            history=args.history,
            case=args.id,
            include_answers=args.include_answers,
        )
        if args.html:
            write_new(args.html, document(trace))
        if args.json:
            json_new(args.json, trace)
        if not outputs and args.id:
            return trace
        locations = dict(files=[str(p) for p in outputs])
    return dict(
        locations,
        eligible=trace["eligible"],
        passed=trace["passed"],
        passes=trace["passes"],
        questions=trace["total_questions"],
        shown=len(trace["cases"]),
        counts=trace["counts"],
        evidence_id=trace["evidence_id"],
        nodes=[
            {
                k: n[k]
                for k in (
                    "step",
                    "revision",
                    "blocked",
                    "passed",
                    "started",
                    "recovered",
                )
            }
            for n in trace["nodes"]
        ],
    )
