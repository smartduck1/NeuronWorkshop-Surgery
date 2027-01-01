"""A bounded, one-expert-at-a-time shared draft experiment with explicit requests and scoped writes."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SKILLS = ("core", "north", "east", "south", "west")
BUDGETS = {"low": 1, "medium": 4, "high": 12, "auto": 7}


@dataclass(frozen=True)
class Specialist:
    name: str
    domain: str
    order: int
    cost: int
    path: Path
    reward: dict

    def knows(self, skill):
        return skill in ("core", self.domain)

    def load(self):
        return np.load(self.path, allow_pickle=False)


def features(x, order):
    x = np.asarray(x, dtype=np.float64)
    base = [np.ones_like(x[..., 0]), *np.moveaxis(x, -1, 0)]
    if order > 1:
        base.extend(x[..., i] * x[..., j] for i in range(6) for j in range(i, 6))
    return np.stack(base, axis=-1)


def reference(skill, x):
    if skill == "core":
        return x[..., 0] > 0.6 * x[..., 1]
    k = SKILLS.index(skill)
    return x[..., k] * x[..., (k + 1) % 6] + 0.65 * x[..., 0] > 0.1 * x[..., 5]


def classify(matrix, order, skill, x):
    return (features(x, order) @ matrix[:, int(skill != "core")]) > 0


def train(directory, seed=7421):
    """Shared examples for the core. Each pair of candidates sees its own specialty shard."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(160, 6))
    catalog = []
    for domain in SKILLS[1:]:
        unique = rng.normal(size=(960, 6))
        cal = rng.normal(size=(480, 6))
        for order, cost in [(1, 1), (2, 3)]:
            name = domain + str(order)
            file = directory / (name + ".npy")
            matrix = np.column_stack(
                [
                    np.linalg.lstsq(
                        features(x, order), reference(s, x) * 2.0 - 1.0, rcond=None
                    )[0]
                    for s, x in [("core", common), (domain, unique)]
                ]
            )
            np.save(file, matrix, allow_pickle=False)
            reward = {
                s: float(
                    np.mean(
                        np.where(
                            classify(matrix, order, s, cal) == reference(s, cal),
                            1.0,
                            -1.0,
                        )
                    )
                )
                for s in ("core", domain)
            }
            catalog.append(Specialist(name, domain, order, cost, file, reward))
    return catalog


def initial(catalog, counts, strength):
    """Budgeted deterministic selection by measured local rewards. Enumerate the small catalog."""
    from itertools import product

    limit = BUDGETS[strength]
    choices = [[None] + [m for m in catalog if m.domain == s] for s in SKILLS[1:]]

    def score(group):
        cost = sum(m.cost for m in group)
        if cost > limit or not group:
            return (-float("inf"), 0)
        # Unassigned scopes remain open. Coverage is worth one point per section.
        total = sum(
            n * (1 + max((m.reward[s] for m in group if m.knows(s)), default=-1))
            for s, n in counts.items()
        )
        return (total - 0.04 * cost, -cost)

    options = [[m for m in part if m is not None] for part in product(*choices)]
    return max(options, key=score) if catalog else []


def dispatch(catalog, paths, inputs, strength="auto", grouped=True, limit=12):
    """Each section has a list of requested skills. Never send the scorer or target to a worker."""
    if len(paths) != len(inputs) or any(not p for p in paths) or not 1 <= limit <= 128:
        raise ValueError("Invalid draft")
    selected = initial(catalog, Counter(p[0] for p in paths), strength)
    work = [[] for _ in paths]
    requests = []
    schedule = []
    unknown = []
    hot = None
    weights = None
    loads = 0

    # Callbacks use the full registry. Only the first pass consumes initial credits.
    def pick(skill, pool):
        fits = [m for m in pool if m.knows(skill)]
        if not fits:
            return None
        rate = {"low": 0.15, "medium": 0.06, "high": 0.0, "auto": 0.025}[strength]
        return max(
            fits, key=lambda m: (m.reward[skill] - rate * m.cost, -m.cost, m.name)
        )

    def serve(worker, slots, phase):
        nonlocal hot, weights, loads
        if not slots:
            return
        if hot != worker.name:
            weights = None
            weights = worker.load()
            loads += 1
            hot = worker.name
        schedule.append([phase, worker.name, len(slots)])
        for i in slots:
            step = len(work[i])
            skill = paths[i][step]
            if not worker.knows(skill) or step >= limit:
                raise ValueError("Invalid write lease")
            # The only context is this slot and the previous stage's bit.
            prev = work[i][-1][1] if step else False
            bit = bool(classify(weights, worker.order, skill, inputs[i][step])) ^ prev
            work[i].append((worker.name, bit))
            if step + 1 < len(paths[i]):
                if step + 1 < limit:
                    requests.append((i, worker.name))
                else:
                    unknown.append([i, "depth limit"])

    opening = [pick(p[0], selected) for p in paths]
    for m in selected:
        serve(m, [i for i, v in enumerate(opening) if v == m], "opening")
    preview = [list(a) for a in work]
    requests.extend((i, "dispatcher") for i, v in enumerate(opening) if v is None)
    while requests:
        groups = {}
        for i, caller in requests:
            task = paths[i][len(work[i])]
            chosen = pick(task, catalog)
            if chosen is None:
                unknown.append([i, task])
                continue
            if chosen.name not in groups:
                groups[chosen.name] = (chosen, [])
            groups[chosen.name][1].append((i, caller))
        requests = []
        # No callback can overtake the opening tour or overwrite a filled slot.
        if grouped:
            for m, items in sorted(
                groups.values(),
                key=lambda r: (-len(r[1]), r[0].name != hot, r[0].cost, r[0].name),
            ):
                serve(m, [i for i, _ in items], "return")
        else:
            singles = [(i, m) for m, items in groups.values() for i, _ in items]
            for i, m in sorted(singles, key=lambda r: r[0]):
                serve(m, [i], "return")
    return {
        "draft": work,
        "initial": [m.name for m in selected],
        "spent": sum(m.cost for m in selected),
        "loads": loads,
        "preview": preview,
        "schedule": schedule,
        "unresolved": unknown,
    }


def grade(result, paths, x):
    # Local credit for a single edge uses the actual received input, even if it was wrong.
    correct = done = 0
    credits = Counter()
    for i, steps in enumerate(result["draft"]):
        target = False
        previous = False
        caller = "dispatcher"
        if steps[: len(result["preview"][i])] != result["preview"][i]:
            raise ValueError("Preview changed")
        for j, (model, bit) in enumerate(steps):
            delta = bool(reference(paths[i][j], x[i][j]))
            credits[caller + " > " + model] += 1 if bit == previous ^ delta else -1
            previous, caller = bit, model
            target ^= delta
        if len(steps) == len(paths[i]):
            done += 1
            correct += int(previous == target)
    return {"complete": done, "right": correct, "handoff_credit": dict(credits)}


def experiment():
    rng = np.random.default_rng(89413)
    with tempfile.TemporaryDirectory() as d:
        registry = train(Path(d))
        alternate = Path(d) / "alternate"
        alternate.mkdir()
        backup = train(alternate, seed=3405)
        pool = [m for m in registry if m.domain != "west"]
        swap = pool + [m for m in backup if m.domain == "west"]
        conditions = {k: (registry, k, True) for k in BUDGETS}
        conditions.update(
            individual=(registry, "auto", False),
            missing=(pool, "auto", True),
            replaced=(swap, "auto", True),
        )
        rows = []
        for batch in range(32):
            paths = [
                rng.choice(SKILLS, int(rng.integers(1, 5))).tolist() for _ in range(24)
            ]
            x = [rng.normal(size=(len(path), 6)) for path in paths]
            cached = None
            for tag, (models, strength, grouped) in conditions.items():
                record = dispatch(models, paths, x, strength, grouped)
                if tag == "auto":
                    cached = record["draft"]
                if tag == "individual" and record["draft"] != cached:
                    raise ValueError("Grouping changed predictions")
                score = grade(record, paths, x)
                row = {
                    "panel": batch,
                    "policy": tag,
                    "n": len(paths),
                    "loads": record["loads"],
                    "spent": record["spent"],
                    "open": len(record["unresolved"]),
                    "digest": hashlib.sha256(
                        json.dumps(record["draft"]).encode()
                    ).hexdigest(),
                    **score,
                }
                if batch == 0:
                    row.update(example=record, requests=paths)
                rows.append(row)
        return {
            "seed": 89413,
            "credits": BUDGETS,
            "calibration": {m.name: m.reward for m in registry},
            "runs": rows,
        }


def run(folder):
    target = folder / "relay" / "results.json"
    target.parent.mkdir(exist_ok=True, parents=True)
    results = experiment()
    text = json.dumps(results, allow_nan=False, indent=1) + "\n"
    if target.exists() and target.read_text(encoding="utf8") != text:
        raise FileExistsError(target)
    if not target.exists():
        target.write_text(text, encoding="utf8")
    for key in dict.fromkeys(row["policy"] for row in results["runs"]):
        print(
            key,
            {
                k: sum(r[k] for r in results["runs"] if r["policy"] == key)
                for k in ("n", "loads", "complete", "right", "open")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
