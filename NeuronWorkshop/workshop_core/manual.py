"""Read the current command-line interfaces without executing a tool.

Named inputs, required choices, version-specific switches and repeatable
arguments come from the same parsers as workshop.py. This module needs only
the Python standard library. It never loads a model or runs a supplied command.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import as_int, require

_SECTIONS = {
    "Start and check": "studio first-run doctor check-model inspect window verify test tools try-tool unpack kit workspace",
    "Weight history": "init stage stage-batch history diff layer-map survey branch reserve from-pocket to-pocket",
    "Models and formats": "link-strata mirror capture compact-onnx pack-onnx grow combine crossfit influence crosslink",
    "Find and repair": "review-plan run-plan signals pair-signals spectrum wire graft lora forecast screen-path transmission review-answers harvest bias merge-models preference fit repair-votes repair-head fit-head",
    "Run experiments": "campaign diagnose confirm prefix-probe challenge ab intervene preview evaluate regrade parity audit-grades signature identify chain pin-media",
    "Finalize and restore": "bake verify-recovery restore-original verify-bake undo seal delivery make-delta apply-delta carry check-transfer resume",
    "Earlier studies": "relay session density conflict weave circuit implant arc merge strength connect teach demo rank gates repair surgery gradual anchor feedback imagine stability trace audit",
}

_HINTS = {
    "output": "path for a new result",
    "out": "new output path",
    "new_folder": "directory to create for this run",
    "parent": "start the proposed edit from this checkpoint",
    "folder": "working directory",
    "plan": "plan JSON for this tool",
    "panel": "cases and evaluation policy",
    "scratch": "existing temporary working area with enough free space for the model",
    "baked": "export folder containing model and receipt.json",
    "history": "checkpoint history directory",
    "seed": "random seed for reproducible draws",
    "revision": "checkpoint ID or base",
    "against": "reference checkpoint",
    "match": "exact substring in a tensor name",
    "top": "number of results to display",
    "transpose": "use the opposite matrix orientation",
    "rank": "dimension of the low-rank approximation",
    "ridge": "regularization strength",
    "split": "role of these examples",
    "reverse": "apply the stored patch in reverse",
    "tensor": "exact tensor name from inspect",
    "read_mib": "upper bound for a container member read in MiB",
    "errors": "maximum number of mistaken grades",
    "erasures": "maximum number of missing grades",
    "assets": "base directory for relative data paths",
    "label": "human-readable checkpoint name",
    "plans": "JSON list of edit recipes",
    "recipe": "JSON recipe with an edits array",
    "adapter": "folder or file containing low-rank adapter weights",
    "repeats": "independent passes per setting",
    "batch": "batch size, repeat the option for multiple sizes",
    "strength": "multiplier on the proposed change",
    "original": "input file before editing",
    "final": "finished file",
    "patch": "reversible .nwd file",
    "notebook": "saved Pocket Workshop notebook",
    "before": "earlier checkpoint",
    "after": "later checkpoint",
    "device": "local runtime device",
    "training": "training examples",
    "validation": "validation examples for candidate selection",
    "terms": "keywords or API names",
    "details": "show usage information",
    "deep": "also verify stored edit payloads",
    "json": "write a machine-readable answer to standard output",
    "resume": "continue an interrupted run",
    "previous": "earlier checkpoint for comparison",
}

_NOTES = {
    "kit": "Choose a matching OS, CPU and CPython version. Only prepare --download requests package downloads.",
    "check-model": "Without --run this only plans a test. Full checks use temporary copies and never authorize a release.",
    "init": "Keep the base and history in separate locations. A history is bound to the source hashes.",
    "layer-map": "Weight density measures stored coefficients. Use labeled tests to measure model behavior.",
    "stage": "Keep the new revision ID. The base is unchanged until and after export.",
    "stage-batch": "Each recipe starts at the same parent. Use separate stage calls for successive edits.",
    "evaluate": "Use a fresh report path. A validation result cannot authorize a graded export.",
    "chain": "Follow the same case through repeated passes and ancestors. Differences in wording can still pass the grade.",
    "run-plan": "Review the plan and trust all selected routines before enabling execution with your permissions.",
    "review-plan": "Static review lists tools and dependencies. It cannot certify arbitrary program behavior.",
    "mirror": "A codec is a trusted local executable. Pass each program argument as a separate item.",
    "bake": "Use a matching test report with its runtime or explicitly choose weights only. Private recovery can reconstruct original data.",
    "verify-recovery": "Compare with the recovery SHA-256 saved separately when the export was made.",
    "restore-original": "Supply an intact export and the saved recovery pin. This reconstructs the initial files in a new folder without history.",
    "undo": "Keep the exported model and its history. Choose an ancestor on this branch.",
    "carry": "The transfer includes model data. Check permissions and keep private inputs local.",
    "resume": "Use a new output and keep the original transfer intact.",
    "capture": "An external program writes the new candidate separately. The structural history records file-level changes.",
    "try-tool": "This runs a supplied example in a temporary copy. See the module page for custom inputs.",
    "preview": "Use unlabeled example inputs. Preview results do not authorize a graded export.",
    "audit-grades": "Inspect alternative wording, missing answers and related cases. Derived panels are for validation only.",
    "regrade": "Check the recorded evidence. A full evaluation is still necessary after changing weights.",
    "density": "This earlier command expects gated SafeTensors projections. Use layer-map for a general project.",
}


def _argument(a):
    flags = tuple(a.option_strings)
    kind = (
        "switch"
        if isinstance(a, argparse._StoreTrueAction)
        else "append"
        if isinstance(a, argparse._AppendAction)
        else "tail"
        if a.nargs == argparse.REMAINDER
        else "many"
        if a.nargs in ("*", "+")
        else "value"
    )
    dtype = (
        "path"
        if a.type is Path
        else "integer"
        if a.type is int
        else "number"
        if a.type is float
        else "text"
    )
    default = a.default if type(a.default) in (int, float, str) else None
    choices = list(a.choices) if a.choices is not None else []
    hint = a.help or _HINTS.get(a.dest, "")
    return dict(
        key=a.dest,
        flag=flags[-1] if flags else None,
        kind=kind,
        dtype=dtype,
        choices=choices,
        required=bool(a.required and a.nargs not in ("?", "*")),
        default=default,
        hint=hint,
    )


def _walk(parser, words, description=""):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            help_map = {row.dest: row.help for row in action._get_subactions()}
            for name, child in action.choices.items():
                yield from _walk(child, [*words, name], help_map.get(name, ""))
            return
    head = words[0]
    groups = [k for k, v in _SECTIONS.items() if head in v.split()]
    require(len(groups) == 1, "Missing or repeated command section for " + head)
    rows = [
        _argument(a) for a in parser._actions if not isinstance(a, argparse._HelpAction)
    ]
    require(
        len({a["key"] for a in rows}) == len(rows), "Multiple arguments under one key"
    )
    constraints = [
        dict(required=bool(g.required), keys=[a.dest for a in g._group_actions])
        for g in parser._mutually_exclusive_groups
    ]
    name = " ".join(words)
    note = _NOTES.get(head, "")
    if groups[0] == "Earlier studies" and not note:
        note = "Historical experiment. Check the supplied scripts and task assumptions before using your own data."
    yield dict(
        name=name,
        words=words,
        group=groups[0],
        alias=name,
        status="Has required inputs"
        if any(r["required"] for r in rows) or any(c["required"] for c in constraints)
        else "Ready with defaults",
        description=description or parser.description or name,
        usage=parser.format_usage().strip(),
        notes=note,
        arguments=rows,
        exclusive=constraints,
        path="workshop.py",
    )


def commands():
    """List terminal operations and valid argument combinations for this exact installation."""
    import workshop

    return list(_walk(workshop.command_parser(prog="python workshop.py"), []))


def find(query="", *, limit=12):
    """Find instructions by command, purpose, input name or option."""
    as_int(limit, "result limit", 1, 4096)
    require(type(query) is str, "Use a text query")
    terms = query.casefold().split()
    matches = []
    for spec in commands():
        values = [spec[k] for k in ("name", "group", "description", "usage", "notes")]
        haystack = " ".join(values).casefold()
        if all(k in haystack for k in terms):
            matches.append(spec)
    return sorted(
        matches, key=lambda x: (x["name"] != query.strip().casefold(), x["name"])
    )[:limit]


def markdown(rows=None):
    """Produce a printable local reference with one entry for every terminal command."""
    rows = commands() if rows is None else rows
    parts = [
        "# Terminal reference for Neuron Workshop 208",
        "",
        f"These {len(rows)} command forms come directly from this edition’s argument parser. "
        "Open **Tool library → Commands** to fill in arguments and copy a command for your shell. "
        "Use a new output path for each result.",
        "",
        "Run source examples from the folder that contains `workshop.py`. On Windows a portable copy accepts `.\\workshop.cmd`. "
        "On Linux use `./workshop.sh` from the extracted bundle. With the installed wheel use `neuron-workshop`. "
        "Append `--help` to any operation for current details.",
        "",
        "The notation `[ ]` marks optional arguments. Choose one alternative separated by `|`. "
        "An ellipsis after `--process` means the remainder of the command names an executable and its arguments. "
        "Use only trusted executables, plans and models. A local runner has your file permissions.",
        "",
        "[Start here](README.md) · [Portable edition](PORTABLE.md) · [Formats](FORMATS.md) · [Research](STUDY-208.md)",
        "",
    ]
    for heading in _SECTIONS:
        parts.extend(
            [
                "## " + heading,
                "",
                " · ".join(
                    f"[`{x['name']}`](#{x['name'].replace(' ', '-')})"
                    for x in rows
                    if x["group"] == heading
                ),
                "",
            ]
        )
        for x in rows:
            if x["group"] != heading:
                continue
            help_text = x["description"].strip()
            parts.extend(
                [
                    "### " + x["name"],
                    "",
                    help_text[:1].upper() + help_text[1:].rstrip(".") + ".",
                    "",
                ]
            )
            if x["notes"]:
                parts.extend([x["notes"], ""])
            parts.extend(["```text", x["usage"].removeprefix("usage: "), "```", ""])
            if x["arguments"]:
                parts.extend(["| Argument | Value | Notes |", "|---|---|---|"])
                for a in x["arguments"]:
                    title = a["flag"] or a["key"]
                    ty = {
                        "switch": "flag",
                        "append": "repeatable",
                        "tail": "argument list",
                        "many": "list",
                    }.get(a["kind"], a["dtype"])
                    note = a["hint"]
                    if a["choices"]:
                        note += (" · " if note else "") + ", ".join(
                            map(str, a["choices"])
                        )
                    if a["default"] is not None:
                        note += (
                            (" · " if note else "")
                            + "Default `"
                            + str(a["default"])
                            + "`"
                        )
                    note = (
                        note.replace("|", r"\|").replace("\n", " ").replace("<", "&lt;")
                    )
                    parts.append(f"| `{title}` | {ty} | {note.strip()} |")
                parts.append("")
    return "\n".join(parts).rstrip() + "\n"
