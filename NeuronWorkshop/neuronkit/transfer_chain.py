"""Test selective use of representations across several depths.

A complete group has two binary axes, both questions for every corner,
and all rotations and nuisance variables fixed. Run each site intervention
separately, with the original example and causal prefix held fixed. Joint
rates require success on the *same groups* at all sites. A successful
series does not establish that the sites are the only mediating pathway.
"""

from collections import defaultdict, Counter
from .crosscheck import partners, crossed
from .object_store import require


def review(groups, outcomes, axis, truth, baseline, sites):
    """sites[name] maps self, relevant, other1 and remove to prediction lists.

    Count transfers with the expected identity, relevant and irrelevant
    outcomes. Report removal separately. Removing an important signal can
    leave a correct output when another path carries redundant information.
    """
    n = len(groups)
    require(
        isinstance(sites, dict)
        and sites
        and all(len(s) == 2 for s in outcomes)
        and n
        and len(truth) == len(baseline) == n
        and all(type(k) is str and k for k in sites),
        "need aligned observations with two axes",
    )
    plan = partners(groups, outcomes, axis)
    positions = defaultdict(list)
    known = {}
    for i, k in enumerate(groups):
        positions[k].append(i)
        label = axis[i], outcomes[i][axis[i]]
        require(
            type(truth[i]) in (str, int) and known.setdefault(label, truth[i]) == truth[i],
            "inconsistent orientation or scoring token",
        )
    require(all(len(p) == 8 for p in positions.values()), "missing corner question")
    require(all(known[a, 0] != known[a, 1] for a in (0, 1)), "answers do not separate both states")
    correct = [u == v for u, v in zip(baseline, truth, strict=True)]

    def complete(flags):
        return [all(flags[i] for i in p) for p in positions.values()]

    stable = complete(correct)
    joint = correct[:]
    always = [True] * n
    effects = {}
    failures = Counter()
    for name, t in sites.items():
        require(
            set(t) == {"self", "relevant", "other1", "remove"}
            and all(len(v) == n for v in t.values()),
            "need all four interventions",
        )
        info = {
            k: crossed(baseline, t[k], truth, plan[k], expect="irrelevant" if k == "other1" else k)
            for k in plan
        }

        def matches(i):
            return (
                correct[i]
                and t["self"][i] == truth[i]
                and t["relevant"][i] == truth[plan["relevant"][i]]
                and t["other1"][i] == truth[i]
            )

        full = [matches(i) for i in range(n)]
        joint = [a and b for a, b in zip(joint, full, strict=True)]
        removed = [u != v for u, v in zip(t["remove"], truth, strict=True)]
        always = [a and b for a, b in zip(always, removed, strict=True)]
        for i, v in enumerate(full):
            if correct[i] and not v:
                key = tuple(k for k in plan if t[k][i] != truth[plan[k][i]])
                failures[(name, *key)] += 1
        info.update(
            retained_after_removal=n - sum(removed),
            previously_correct_disrupted=sum(
                a and b for a, b in zip(correct, removed, strict=True)
            ),
            selective=sum(full),
            full_groups=sum(complete(full)),
            through_here=sum(complete(joint)),
        )
        effects[name] = info
    level = complete(joint)
    survived = [i for i, k in enumerate(positions) if level[i]]
    return dict(
        rows=n,
        correct=sum(correct),
        groups=len(positions),
        eligible=sum(stable),
        selective=sum(joint),
        all_sites=sum(level),
        selective_and_removal_at_every_site=sum(
            a and b for a, b in zip(joint, always, strict=True)
        ),
        eligible_indices=[i for i, c in enumerate(stable) if c],
        joint_indices=survived,
        sites=effects,
        failures=[dict(site=k[0], arms=list(k[1:]), n=n) for k, n in sorted(failures.items())],
    )
