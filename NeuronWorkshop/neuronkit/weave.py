"""Jointly choose real readout columns on CPU. Measure, solve and replay.

Each setting specifies a complete alternative for one column. Level
zero is always the supplied base column. Cases interact through all
nonzero input coordinates, including small ones. The structural proof
only applies to this fixed-state linear readout. For a full host, replay
the resulting edit at its actual site before considering it for use.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save
from . import scope_grid, choice_graph
from .lesson import Panel, arrays, _save
from .readout import fingerprint
from .object_store import require, canonical
from .campaign import file_id
from .systems import finite


@dataclass(frozen=True)
class Columns:
    panel: Panel
    options: torch.Tensor

    def check(self):
        p = self.panel.validate()
        v = self.options
        require(
            isinstance(v, torch.Tensor)
            and v.device.type == "cpu"
            and v.layout == torch.strided
            and v.ndim == 3
            and v.dtype == p.weight.dtype
            and v.shape[1:] == p.weight.shape
            and not v.requires_grad
            and 1 <= len(v) <= 511
            and finite(v)
            and p.weight.size(1) <= 512
            and v.numel() * v.element_size() <= 96 * 1024**2,
            "options must be [alternatives, classes, input columns] on CPU",
        )
        return self

    def identity(self):
        return dict(**self.panel.identity(), options=fingerprint(self.options))

    def levels(self):
        return torch.cat((self.panel.weight[None], self.options))

    def materialize(self, setting):
        w = self.panel.weight
        require(
            isinstance(setting, torch.Tensor)
            and setting.device.type == "cpu"
            and setting.shape == (w.size(1),)
            and setting.dtype == torch.long
            and int(setting.min()) >= 0
            and int(setting.max()) <= len(self.options),
            "invalid setting",
        )
        return self.levels().transpose(1, 2)[setting, torch.arange(len(setting))].T.contiguous()


def demo(seed=461926, columns=24):
    """Overlapping pairs and triples. Alternate acceptable spellings share a label."""
    require(
        type(seed) is int and type(columns) is int and 5 <= columns <= 64, "bad demonstration size"
    )
    g = torch.Generator().manual_seed(seed)

    def rand(*s):
        return torch.rand(*s, generator=g)

    labels = 4
    n = columns * 9
    rows = torch.arange(n)
    base = rows % columns
    left = (base + 1) % columns
    far = (base + 2) % columns
    x = torch.zeros(n, columns)
    x[rows, base] = 0.72 + 0.28 * rand(n)
    x[rows, left] = 0.18 + 0.50 * rand(n)
    multiple = rows % 5 == 1
    x[rows[multiple], far[multiple]] = 0.22 * rand(int(multiple.sum()))
    x[::13] = x[::13].roll(1, 1)
    teacher = F.one_hot(torch.arange(columns) % labels, labels).T.float()
    teacher = torch.cat([teacher, 0.97 * teacher[-1:]])
    target = F.linear(x, teacher).argmax(1)
    accepted = F.one_hot(target, labels + 1).bool()
    accepted[target == labels - 1, -1] = True
    # A different error for each column. All candidate matrices have
    # additional noise. The solver sees states and valid classes only.
    option_id = torch.randint(0, 4, (columns,), generator=g)
    bank = []
    for i in range(4):
        delta = (torch.arange(columns) + i - option_id) % labels
        mat = F.one_hot(delta, labels).T.float()
        mat = torch.cat([mat, (1.03 if i % 2 else 0.95) * mat[-1:]])
        bank.append(mat + rand(*mat.shape) * 0.006)
    return Columns(
        Panel(bank[0], x, accepted, rows // (3 * columns), rows // 3), torch.stack(bank[1:])
    ).check()


def load(source):
    values = arrays(
        source, tuple(Panel.__dataclass_fields__) + ("options",), tensor_keys=("options",)
    )
    options = values.pop("options")
    return Columns(Panel(**values), options).check()


def evidence(x, y, w):
    result = F.linear(x, w)
    require(finite(result), "score overflow")
    answer = result.argmax(1)
    hit = y.gather(1, answer[:, None]).squeeze(1)
    margin = result.masked_fill(~y, -torch.inf).amax(1) - result.masked_fill(y, -torch.inf).amax(1)
    require(finite(margin), "margin overflow")
    return dict(answer=answer, correct=hit, margin=margin)


def assessment(x, y, before, after, ids):
    # Vary the shapes and input order. Compare against the prior
    # under each schedule and cross-check the union of earlier wins.
    n = len(x)
    live = []
    old = []
    changed = []
    for size, order in (
        (n, torch.arange(n)),
        (13, torch.arange(n).flip(0)),
        (7, torch.arange(n).roll(2)),
    ):

        def run(w):
            t = [evidence(x[s], y[s], w) for s in order.split(size)]
            return {k: torch.cat([v[k] for v in t])[order.argsort()] for k in t[0]}

        b = run(before)
        a = run(after)
        old.append(b["correct"])
        live.append(a["correct"])
        changed.append((b["answer"] != a["answer"]) & b["correct"] & a["correct"])
    prior = torch.stack(old).any(0)
    final = torch.stack(live).all(0)
    joint = torch.stack(changed).any(0)
    lost = ids[prior & ~final].tolist()
    won = ids[~prior & final].tolist()
    return dict(
        n=n,
        before_any=int(prior.sum()),
        after_all=int(final.sum()),
        lost=lost,
        won=won,
        also_valid=ids[joint & prior & final].tolist(),
        pass_guard=not lost,
        improved=bool(won) and not lost,
    )


@torch.no_grad()
def choose(case, *, checks=9, seed=85091, max_runs=4096, max_bytes=512 * 1024**2):
    """Use split zero only. Recompute winners, margins and accuracy on held-out mixtures."""
    c = case.check()
    p = c.panel
    ids = torch.where(p.split == 0)[0]
    x, y = p.states[ids], p.accepted[ids]
    require(
        type(checks) is int
        and 1 <= checks <= 512
        and type(seed) is int
        and type(max_bytes) is int
        and max_bytes > 0,
        "invalid checks or budget",
    )
    scope = scope_grid.support(x, max_bytes=max_bytes)
    tape = scope_grid.plan(scope, len(c.options) + 1, max_runs=max_runs, max_bytes=max_bytes)
    d = x.size(1)
    levels = len(c.options) + 1
    n = len(x)
    require(
        256 * (len(tape.settings) + checks + 1) * n
        + 64 * p.accepted.numel()
        + 4 * c.options.numel() * c.options.element_size()
        <= max_bytes,
        "too many measured responses",
    )
    # Keep the actual linear call identical for every matrix, including
    # its shape. Pool validation and reductions across many trials. Fusing
    # the GEMM itself may change close competitors in reduced precision.
    bank = c.levels().permute(0, 2, 1).contiguous()
    index = torch.arange(d)
    classes = len(p.weight)
    work = 64 * (n + d) * classes
    batch = min(512, max_bytes // (4 * work))
    require(batch > 0, "too many projected logits")

    def sweep(settings):
        outputs = []
        for chunk in settings.split(batch):
            matrices = bank[chunk, index].transpose(1, 2).contiguous()
            logits = torch.stack([F.linear(x, item) for item in matrices])
            require(finite(logits), "score overflow")
            answer = logits.argmax(-1)
            hit = y[torch.arange(n), answer]
            gap = logits.masked_fill(~y, -torch.inf).amax(2) - logits.masked_fill(
                y, -torch.inf
            ).amax(2)
            require(finite(gap), "margin overflow")

            # Compare arbitrary mixed observations in one bit-exact check.
            def bits(u):
                return (
                    u.reshape(-1)
                    .clone(memory_format=torch.contiguous_format)
                    .view(torch.uint8)
                    .reshape(len(chunk), n, -1)
                )

            outputs.append((hit, torch.cat([bits(v) for v in (answer, hit, gap)], -1)))
        return tuple(torch.cat(q) for q in zip(*outputs))

    good, observed = sweep(tape.settings)
    require(not tape.settings[0].any(), "first trial must be baseline")
    # Eligibility and reward are separately checked by solve. The full
    # measurement table is verified by check_mixed before returning.
    reward = good.long() * (1 + d)
    breach = good[:1] & ~good
    price = torch.ones(d, levels, dtype=torch.long)
    price[:, 0] = 0
    opt = choice_graph.solve(tape, reward, breach=breach, cost=price, max_bytes=max_bytes)
    require(opt.report["breaches"] == 0, "an unchanged model should remain feasible")
    gen = torch.Generator().manual_seed(seed)
    mixtures = torch.cat([torch.randint(levels, (checks, d), generator=gen), opt.choice[None]])
    final, measured = sweep(mixtures)
    mismatch = tape.check_mixed(observed, mixtures, measured, max_bytes=max_bytes)
    require(not mismatch.any(), "mixed settings differ from local predictions")
    weight = c.materialize(opt.choice)
    # Rebuild the selected matrix in isolation, outside the pooled path.
    isolated = evidence(x, y, weight)
    require(torch.equal(final[-1], isolated["correct"]), "final replay disagrees")
    return weight, dict(
        schedule=tape.report,
        verified_mixtures=len(mixtures),
        cost=opt.report,
        levels=opt.choice.tolist(),
        changed_columns=int((weight != p.weight).any(0).sum()),
        changed_weights=int((weight != p.weight).sum()),
        fit_before=int(good[0].sum()),
        fit_after=int(final[-1].sum()),
        identity=fingerprint(weight),
    )


@torch.no_grad()
def experiment(case, dest, *, origin="provided", **opts):
    """Freeze the choice first. Withhold the candidate after any protected loss."""
    p = case.check().panel
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    proof = case.identity()
    _save(dest / "plan.json", canonical(dict(origin=origin, identity=proof, options=opts)))
    weight, info = choose(case, **opts)
    _save(dest / "selection.json", canonical(info))
    result = dict(source=origin, choice=info, review={})
    for j, name in enumerate(("fit", "development", "test")):
        require(
            case.identity() == proof and fingerprint(weight) == info["identity"], "stale selection"
        )
        ids = torch.where(p.split == j)[0]
        entry = assessment(p.states[ids], p.accepted[ids], p.weight, weight, ids)
        _save(dest / (name + ".json"), canonical(entry))
        result["review"][name] = entry
        if not entry["improved"]:
            result["status"] = "withheld at " + name
            break
    else:
        f = dest / "columns.safetensors"
        _save(
            f,
            save(
                dict(
                    weight=weight,
                    original=p.weight.contiguous().clone(),
                    level=torch.tensor(info["levels"]),
                )
            ),
        )
        result.update(status="passed", export=file_id(f))
    require(
        case.identity() == proof and fingerprint(weight) == info["identity"],
        "source or result changed",
    )
    result["unchanged_source"] = True
    _save(dest / "report.json", canonical(result))
    return result


def run(folder, source=None, **opts):
    trial = experiment(
        load(source) if source else demo(),
        folder,
        origin="provided" if source else "synthetic",
        **opts,
    )
    plan = trial["choice"]["schedule"]
    print(
        plan["runs"],
        "joint trials for",
        plan["full"],
        "combinations under the measured dependency scopes",
    )
    for k, row in trial["review"].items():
        print(
            k, row["before_any"], "to", row["after_all"], "of", row["n"], len(row["lost"]), "lost"
        )
    print(trial["status"], "in", folder)
    return trial
