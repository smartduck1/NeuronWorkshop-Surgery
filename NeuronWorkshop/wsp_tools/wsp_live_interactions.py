"""Probe co-occurring live edits and undo every trial. Kept separate from earlier interaction tools."""

import itertools, math, torch

if __package__:
    from .wsp_weight_lab import ModuleDelta
    from .wsp_surgery import _evaluation, anchor_check, _float_logits
    from .wsp_live_surgery import need, immutable
else:
    from wsp_weight_lab import ModuleDelta
    from wsp_surgery import _evaluation, anchor_check, _float_logits
    from wsp_live_surgery import need, immutable


def combine(tree, groups, scale):
    """Concatenating ranks sums same-target edits without repeated in-place rounding."""
    by_name = {}
    for group in groups:
        for d in tree._prepare(group.deltas):
            by_name.setdefault(d.module_name, []).append(d)
    return [
        ModuleDelta(
            name,
            torch.cat([d.lora_B for d in values], dim=1) * scale,
            torch.cat([d.lora_A for d in values], dim=0),
        )
        for name, values in by_name.items()
    ]


def subsets(labels, budget):
    # Always include the joint edit first. Then all single omissions, singletons and larger subsets.
    seen = set()
    for size in [len(labels), len(labels) - 1, *range(1, len(labels))]:
        if size <= 0:
            continue
        for group in itertools.combinations(labels, size):
            if group in seen:
                continue
            if len(seen) == budget:
                return
            seen.add(group)
            yield group


def explain(rows):
    """List minimal observed sufficient gain/loss sets and measured effects of single omissions."""
    result = {}
    for scale in sorted(set(r["scale"] for r in rows)):
        series = [r for r in rows if r["scale"] == scale]
        bygroup = {frozenset(r["parts"]): r for r in series}
        for status in ("gains", "missing"):
            for k in sorted(set(i for r in series for i in r[status])):
                matches = sorted(
                    [g for g, r in bygroup.items() if k in r[status]],
                    key=lambda g: (len(g), sorted(g)),
                )
                minimal = [
                    sorted(g) for g in matches if not any(h < g for h in matches)
                ]
                toggles = []
                for g in matches:
                    for part in sorted(g):
                        prior = bygroup.get(g - {part})
                        if prior is not None and k not in prior[status]:
                            toggles.append(
                                dict(part=part, with_others=sorted(g - {part}))
                            )
                result.setdefault(k, []).append(
                    dict(
                        scale=scale,
                        effect=status,
                        minimal_observed=minimal,
                        changes=toggles,
                    )
                )
    return result


@torch.no_grad()
def isolate(
    tree,
    candidates,
    *,
    scales=(1.0,),
    budget=64,
    anchor_fn=None,
    max_kl=0.01,
    max_case_kl=None,
    accepted_ids=None,
    destination=None,
):
    """Compare complete answers for simultaneous edits. Return the evidence and a candidate or None.
    A candidate must preserve the parent and references and reproduce every gain discovered here.
    A bounded search only claims results over the measured combinations.
    """
    gate = tree.chain
    need(gate is not None and gate.repeat_check, "a repeated LiveChain is required")
    candidates = list(candidates)
    labels = tuple(c.name for c in candidates)
    need(
        labels
        and len(set(labels)) == len(labels)
        and all(isinstance(n, str) and n for n in labels),
        "name each part once",
    )
    bank = dict(zip(labels, candidates))
    scales = tuple(float(s) for s in scales)
    need(
        scales
        and len(set(scales)) == len(scales)
        and all(math.isfinite(s) and s > 0 for s in scales),
        "invalid scales",
    )
    need(
        type(budget) is int and budget >= len(scales),
        "budget must cover the joint trial",
    )
    need(
        all(math.isfinite(t) and t >= 0 for t in (max_kl, max_case_kl) if t is not None)
        and max_kl is not None,
        "bad KL",
    )
    need(
        anchor_fn is not None or (max_case_kl is None and accepted_ids is None),
        "supply anchors",
    )
    tree.verify_current()
    start = tree.head_id
    trials = []
    with _evaluation(tree.model):
        ref = _float_logits(anchor_fn(tree.model)) if anchor_fn else None
        parent = gate.baseline(tree.model)
        for group in subsets(labels, budget // len(scales)):
            for scale in scales:
                edits = combine(tree, [bank[n] for n in group], scale)
                tx = tree._transaction(edits)
                try:
                    tx.apply()
                    guard = (
                        anchor_check(
                            ref, _float_logits(anchor_fn(tree.model)), accepted_ids
                        )
                        if anchor_fn
                        else None
                    )
                    limits = guard is None or (
                        not guard["lost"]
                        and guard["mean"] <= max_kl
                        and (max_case_kl is None or guard["peak"] <= max_case_kl)
                    )
                    identity = dict(parent=start, parts=list(group), scale=scale)
                    observed = gate.assess(
                        tree.model, parent, "subset", limits=limits, identity=identity
                    )
                    need(tree.head_id == start, "observer changed checkpoint")
                    trials.append(
                        dict(
                            **identity,
                            limits=limits,
                            guard=guard,
                            gains=observed["gains"],
                            input_gains=observed["input_gains"],
                            input_losses=observed["input_losses"],
                            missing=observed["missing"],
                            pending=observed["pending"],
                            eligible=observed["accepted"],
                            record=observed.get("record"),
                            norm=math.sqrt(sum(d.fro_norm() ** 2 for d in edits)),
                        )
                    )
                finally:
                    tx.rollback()
                tree.verify_current()
    target = sorted({k for t in trials for k in t["gains"]})

    def input_set(t, key):
        return {(k, i) for k, v in t[key].items() for i in v}

    input_target = set().union(*(input_set(t, "input_gains") for t in trials))
    eligible = [
        t
        for t in trials
        if t["eligible"]
        and t["gains"] == target
        and input_set(t, "input_gains") == input_target
    ]
    winner = min(eligible, key=lambda t: (t["norm"], len(t["parts"])), default=None)
    report = dict(
        head=start,
        parts=list(labels),
        tested=len(trials),
        exhaustive=len(trials) == len(scales) * (2 ** len(labels) - 1),
        trials=trials,
        observed_gains=target,
        observed_input_gains=[list(v) for v in sorted(input_target)],
        interactions=explain(trials),
        input_interactions=explain(
            [
                dict(
                    t,
                    gains=[
                        f"{k} [{i}]" for k, i in sorted(input_set(t, "input_gains"))
                    ],
                    missing=[
                        f"{k} [{i}]" for k, i in sorted(input_set(t, "input_losses"))
                    ],
                )
                for t in trials
            ]
        ),
        winner=winner,
    )
    result = (
        None
        if not winner
        else combine(tree, [bank[n] for n in winner["parts"]], winner["scale"])
    )
    if destination is not None:
        immutable(destination, report)
    return report, result
