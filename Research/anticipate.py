"""Seal sparse forecasts before making checkpoint copies. Verify all choices after export."""

import hashlib

import torch
from counterpath import tally
from observations import load, panels, parent_refs, summarize_input
from preview import Slice, packed, score, sparse_repair, sparse_sweep, unpacked
from study import SEEDS, file_hash, freeze, predict, read, restore, setup, store

KNOWN = ("late", "early", "books0", "books1", "books2", "books3")


def fingerprint(v):
    return hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()


def joined(folder, s, names=KNOWN):
    parts = [load(folder, name, s) for name in names]
    return {key: torch.cat([d[key] for d in parts]) for key in parts[0]}


def capture(model, data):
    p = Slice.capture(model.veto, data["h"], data["b"], data["z"])
    if not torch.equal(p.forecast(), data["after"]):
        raise ValueError("Capture differs from observed choices")
    return p


def planned_edits(delta, naive, p, seed):
    sol = packed(delta)
    bad = packed(naive)
    # A mix of edits which affect many outputs, negative controls, and grouped interventions.
    edits = [sol, bad, []]
    edits.extend([entry] for entry in sol)
    edits.extend(sol[:i] + sol[i + 1 :] for i in range(len(sol)))
    for a in (0.25, 0.5, 0.75, 1.25, 1.5, 2.0, 3.0):
        edits.append([[k, j, v * a] for k, j, v in sol])
    rng = torch.Generator().manual_seed(75312 + seed)
    for i in range(24):
        patch = []
        for row in torch.randperm(len(p.h), generator=rng)[: 1 + i % 8]:
            k = int(p.rival[row])
            j = int(p.h[row].argmax())
            patch.append([k, j, float(1.3 * (1 + i % 4) / p.h[row, j])])
        edits.append(patch)
    return edits


@torch.no_grad()
def plan(folder, s):
    model = restore(folder, parent_refs(folder, s)[1])
    data = joined(folder, s)
    p = capture(model, data)
    before = fingerprint(model.veto.weight)
    delta, naive, channels = sparse_repair(p, data["y"])
    edits = planned_edits(delta, naive, p, s)
    outputs = sparse_sweep(p, edits)
    proposed = []
    for patch, out in zip(edits, outputs, strict=True):
        proposed.append(
            {
                "patch": patch,
                "forecast": score(p, data["y"], out),
                "predictions": fingerprint(out),
            }
        )
    if fingerprint(model.veto.weight) != before:
        raise ValueError("Preview modified the source model")
    if proposed[0]["forecast"]["missed"]:
        raise ValueError("Unsafe preview")
    path = read(folder / "forecast/observed-late.json")["scores"][str(s)]
    trace = []
    for t in path["traces"]:
        row = int((load(folder, "late", s)["pos"] == t["position"]).nonzero()[0, 0])
        if p.left[row] != data["y"][row] or outputs[2, row] == data["y"][row]:
            raise ValueError("Trace misalignment")
        contributions = [
            [j + 320, v * float(p.h[row, j])]
            for k, j, v in edits[0]
            if k == t["rival"] and p.h[row, j] > 0
        ]
        trace.append(
            dict(
                t,
                delta=contributions,
                after=int(outputs[0, row]),
                needed=float(p.boundary[row]),
            )
        )
    print(
        "Preflight",
        s,
        len(edits[0]),
        "edits",
        len(edits),
        "plans",
        proposed[1]["forecast"]["dropped"],
        "naive losses",
        flush=True,
    )
    return {
        "seed": s,
        "parent": parent_refs(folder, s)[1],
        "unchanged": before,
        "cases": trace,
        "edits": proposed,
        "channels": channels,
        "n": len(p.h),
    }


@torch.no_grad()
def verify_candidates(folder, s, record):
    model = restore(folder, record["parent"])
    data = joined(folder, s)
    x = data["x"]
    p = capture(model, data)
    original = model.veto.weight.clone()
    output = []
    for i, entry in enumerate(record["edits"]):
        model.veto.weight.copy_(original + unpacked(original.shape, entry["patch"]))
        # Actual edited readout over all cached states. Also rerun two complete model variants below.
        votes = data["b"].clone()
        from crossbook import advice

        votes += torch.relu(advice(data["z"]) - torch.relu(model.veto(data["h"])))
        after = votes.argmax(1)
        if i < 2 and not torch.equal(predict(model, x, 256).argmax(1), after):
            raise ValueError("End-to-end mismatch")
        if (
            fingerprint(after) != entry["predictions"]
            or score(p, data["y"], after) != entry["forecast"]
        ):
            raise ValueError("Forecast error")
        if i == 0:
            checkpoint = dict(
                freeze(folder, model, f"forecast/{s}/repaired"),
                kind="transfer",
                context=32,
            )
            check = restore(folder, checkpoint)
            for batch in [1, 31, 1024]:
                if not torch.equal(predict(check, x, batch).argmax(1), after):
                    raise ValueError("Batch instability")
        output.append(fingerprint(after))
    return {"checkpoint": checkpoint, "decisions": output, "batches": [1, 31, 1024]}


@torch.no_grad()
def full_check(folder, s, plans, records):
    m = restore(folder, records[str(s)]["checkpoint"])
    old = restore(folder, plans[str(s)]["parent"])
    parent = restore(folder, parent_refs(folder, s)[0])
    results = {}
    for name, x, y, pieces in panels(folder):
        inputs = read(folder / f"forecast/observed-{name}.json")
        if inputs["inputs"] != summarize_input(x, y):
            raise ValueError("Panel has changed")
        baseline = predict(parent, x)
        before = predict(old, x, 256)
        after = predict(m, x, 256)
        row = tally(baseline, before, after, y)
        if row["missed"]:
            raise ValueError("Full replay regression")
        for k in ["wins", "losses"]:
            if row["old_" + k] != inputs["scores"][str(s)]["baseline"][k]:
                raise ValueError("Wrong comparator")
        data = load(folder, name, s)
        p = capture(old, data)
        planned = before.argmax(1)
        weights = unpacked(m.veto.weight.shape, plans[str(s)]["edits"][0]["patch"])
        planned[data["pos"]] = p.forecast(p.project(weights))
        if not torch.equal(planned, after.argmax(1)):
            raise ValueError("Preflight disagreed outside active set")
        results[name] = row
        print(
            "Full replay",
            s,
            name,
            row["fixed"] if "fixed" in row else row["recovered"],
            row["missed"],
            flush=True,
        )
    store(
        folder / f"forecast/{s}/full.json",
        {"lock": file_hash(folder / "forecast/confirmed.json"), "scores": results},
    )


def run(folder):
    seal = folder / "forecast/before.json"
    if not seal.exists():
        plans = {str(s): plan(folder, s) for s in SEEDS}
        store(
            seal,
            {
                "plans": plans,
                "method": "single rival / positive-only / constrained L1",
                "panels": {
                    n: file_hash(folder / f"forecast/observed-{n}.json") for n in KNOWN
                },
            },
        )
    plans = read(seal)["plans"]
    final = folder / "forecast/confirmed.json"
    if not final.exists():
        checked = {str(s): verify_candidates(folder, s, plans[str(s)]) for s in SEEDS}
        store(final, {"lock": file_hash(seal), "records": checked})
    records = read(final)["records"]
    for s in SEEDS:
        if not (folder / f"forecast/{s}/full.json").exists():
            full_check(folder, s, plans, records)


if __name__ == "__main__":
    run(setup(__doc__))
