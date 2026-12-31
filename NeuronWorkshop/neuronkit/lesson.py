"""One complete, repeatable experiment for a real or generated linear readout.

Fit from split 0, compare on splits 0 and 1, freeze a single selection
and evaluate split 2. No full language model or network access required.
The input is the last hidden state of each example, with a label or a
nonempty set of acceptable classes. Preserve earlier correct decisions.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import math
import os
import sys
import tempfile
import zipfile
import numpy as np
import torch
from safetensors.torch import save
from .campaign import Campaign, file_id
from .graft import Surgery
from .object_store import require, canonical
from .ranking import RankFit
from .readout import fingerprint
from .systems import finite

if "." in (__package__ or ""):
    from ..wsp_tools.wsp_live_surgery import LiveChain
    from ..wsp_tools.wsp_schedules import compare_schedules
else:
    from wsp_tools.wsp_live_surgery import LiveChain
    from wsp_tools.wsp_schedules import compare_schedules


@dataclass(frozen=True)
class Panel:
    weight: torch.Tensor
    states: torch.Tensor
    accepted: torch.Tensor
    split: torch.Tensor
    group: torch.Tensor

    def validate(self):
        w, x, y, f, g = self.weight, self.states, self.accepted, self.split, self.group
        require(
            all(
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.layout == torch.strided
                and not t.requires_grad
                for t in (w, x, y, f, g)
            ),
            "need detached dense CPU inputs",
        )
        require(
            w.ndim == x.ndim == 2
            and w.dtype == x.dtype
            and x.dtype in (torch.float32, torch.float64)
            and x.size(1) == w.size(1)
            and len(w) > 1
            and finite(x)
            and finite(w),
            "bad weights or features",
        )
        require(
            y.shape == (len(x), len(w))
            and y.dtype == torch.bool
            and y.any(1).all()
            and (~y).any(1).all(),
            "supply a boolean mask with valid and invalid choices on every row",
        )
        require(
            g.dtype == f.dtype == torch.long
            and f.shape == g.shape == (len(x),)
            and set(f.tolist()) == {0, 1, 2},
            "split must include fit=0, development=1, test=2",
        )
        seen = {}
        rows = {}
        for i, (a, b) in enumerate(zip(g.tolist(), f.tolist())):
            require(seen.setdefault(a, b) == b, "related examples cross splits")
            # Fold signed zero. Exact duplicate rows are not new examples.
            key = sha256((x[i] + 0.0).contiguous().numpy().tobytes()).digest()
            require(rows.setdefault(key, b) == b, "identical states cross splits")
        return self

    def identity(self):
        return {k: fingerprint(getattr(self, k)) for k in self.__dataclass_fields__}


def sample():
    rng = torch.Generator().manual_seed(580317)
    size = 16
    # Four latent classes, two answer forms for the last. Shared background
    # noise makes every example distinct. One parent direction is damaged.
    labels = torch.arange(192) % 4
    q = torch.linalg.qr(torch.randn(size, size, generator=rng, dtype=torch.double))[0].float()
    x = q[labels] + 0.085 * torch.randn(len(labels), size, generator=rng)
    mask = labels[:, None] == torch.arange(5)
    mask[:, 4] = labels == 3
    w = q[[0, 1, 2, 3, 4]].clone()
    w[4] = q[3] + q[5] * 0.3
    w[0] = q[0] * 0.45 + q[2] * 0.73
    w[1] = q[1] + q[3] * 0.92
    w[2] = q[2] * 0.44
    return Panel(
        w, x, mask, torch.arange(len(labels)) // 64, torch.arange(len(labels)) // 4
    ).validate()


def load_panel(source, *, limit=256 * 1024**2):
    """Numeric .npz with exactly weight, states, accepted, split and group."""
    names = set(Panel.__dataclass_fields__)
    return Panel(**arrays(source, names, limit=limit)).validate()


def arrays(source, names, *, limit=256 * 1024**2, tensor_keys=()):
    """Bounded, numeric, non-Fortran vectors and matrices. Never accept pickles."""
    require(type(limit) is int and limit > 0, "bad input size limit")
    with Path(source).open("rb") as f:
        with zipfile.ZipFile(f) as archive:
            parts = archive.infolist()
            require(
                len(parts) == len(names)
                and {p.filename for p in parts} == {k + ".npy" for k in names}
                and sum(p.file_size for p in parts) <= limit,
                "unexpected archive contents or size",
            )
            data = {}
            for opt in parts:
                with archive.open(opt) as raw:
                    v = np.lib.format.read_magic(raw)
                    require(v == (1, 0) or v == (2, 0), "unsupported NPY version")
                    header = (
                        np.lib.format.read_array_header_1_0
                        if v == (1, 0)
                        else np.lib.format.read_array_header_2_0
                    )
                    shape, fortran, dtype = header(raw)
                    ranks = (3,) if opt.filename[:-4] in tensor_keys else (1, 2)
                    require(
                        len(shape) in ranks
                        and min(shape) > 0
                        and not fortran
                        and dtype
                        in (
                            np.dtype("bool"),
                            np.dtype("int64"),
                            np.dtype("float32"),
                            np.dtype("float64"),
                        )
                        and math.prod(shape) * dtype.itemsize == opt.file_size - raw.tell(),
                        "invalid NPY geometry or type",
                    )
                    array = np.frombuffer(raw.read(), dtype=dtype).reshape(shape)
                    data[opt.filename[:-4]] = torch.from_numpy(array.copy())
    return data


def _stamp(value):
    return sha256(canonical(value)).hexdigest()


def _save(path, payload):
    path = Path(path)
    if path.exists():
        require(
            not path.is_symlink()
            and path.is_file()
            and file_id(path) == sha256(payload).hexdigest(),
            "existing result differs from the current experiment",
        )
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        from workshop_core.common import publish_file
        publish_file(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def observers(panel, indices):
    states = panel.states
    ids = torch.as_tensor(indices, dtype=torch.long)
    require(
        ids.ndim == 1
        and len(ids)
        and len(ids) == len(ids.unique())
        and ids.min() >= 0
        and ids.max() < len(states),
        "bad examples",
    )
    meta = {
        i: dict(
            id=f"row-{i}",
            context=fingerprint(states[i]),
            tokenizer="class-index-v1",
            rubric=fingerprint(panel.accepted[i]),
            prompt_ids=[i],
            free=True,
        )
        for i in ids.tolist()
    }

    def observe(size, ordered):
        @torch.no_grad()
        def forward(m):
            scores = torch.cat([m(states[b]) for b in ordered.split(size)])
            require(finite(scores), "nonfinite grade")
            result = scores.argmax(1)
            ok = panel.accepted[ordered, result].tolist()
            return [
                dict(**meta[i], answer=str(c), ids=[c], ok=valid, stop="stop")
                for i, c, valid in zip(ordered.tolist(), result.tolist(), ok)
            ]

        return forward

    return {
        "rows-1": observe(1, ids),
        "reverse-7": observe(7, ids.flip(0)),
        "shuffle-29": observe(
            29, ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(99871))]
        ),
    }


def _chain(panel, take, repeats):
    return LiveChain.scheduled(observers(panel, torch.where(take)[0]), repeats=repeats)


def _options(panel, m, ridge, levels, steps):
    i = panel.split == 0
    fit = RankFit(panel.states[i], ridge=ridge)
    solutions = {}
    diagnosis = {}
    seen = set()
    known = panel.split != 2
    x, y, g = panel.states[known], panel.accepted[known], panel.group[known]
    for rank in levels:
        result = fit.solve(
            panel.weight, panel.accepted[i], rank, clearance=0.12 * rank, steps=steps
        )
        label = "margin-" + str(rank)
        diagnosis[label] = result.report
        if result.weight is None:
            continue
        # Keep the old proposals as controls. Add a data-dependent proposal
        # selected without seeing any outcome from the release split.
        shares = [0.35, 0.7, 1.0]
        biggest = (
            (144 * len(panel.weight) + 1024) * int(y.sum(1).max()) + 1024 + 16 * len(panel.weight)
        )
        if biggest <= 256 * 1024**2:
            choice = LiveChain.strengths(m, x, result.weight, y, group=g, margin=0.01)[0]
            if choice["status"] == "selected":
                shares.append(choice["strength"])
        else:
            choice = {"status": "one row exceeds interval workspace"}
        diagnosis[label] = {**result.report, "blend": choice}
        for share in shares:
            q = torch.lerp(panel.weight, result.weight, share)
            if torch.equal(panel.weight, q) or fingerprint(q) in seen:
                continue
            seen.add(fingerprint(q))
            active = (q != panel.weight).any(1).nonzero().flatten()
            changes = Surgery(m).stage("weight", 0, active, q[active]).changes()
            solutions[label + "-share-" + str(share)] = changes
    return solutions, diagnosis


def _settings(panel, ridge, levels, repeats, steps):
    files = [Path(__file__).parent, Path(__file__).parent.parent / "wsp_tools"]
    hashes = {
        p.parent.name + "/" + p.name: file_id(p)
        for root in files
        for p in sorted(root.glob("*.py"))
    }
    return dict(
        protocol=2,
        ridge=ridge,
        margins=list(levels),
        repeats=repeats,
        steps=steps,
        input=panel.identity(),
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
        python=list(sys.version_info[:3]),
        source=_stamp(hashes),
        schedules=["rows-1", "reverse-7", "shuffle-29"],
    )


def _model(panel):
    layer = torch.nn.Linear(panel.weight.size(1), len(panel.weight), bias=False, device="meta")
    layer.weight = torch.nn.Parameter(panel.weight.clone(), requires_grad=False)
    return layer.eval()


def _report(v):
    return {
        k: v[k]
        for k in (
            "cases",
            "runs",
            "before_all",
            "after_all",
            "retained",
            "required",
            "pending",
            "missing",
            "gains",
            "stabilized",
            "intermittent",
            "rewritten",
            "first_missing_schedule",
            "by_run",
            "clear",
            "forks",
        )
    }


@torch.no_grad()
def teach(
    panel, folder, *, resume=False, ridge=0.08, levels=(0.08, 0.22, 0.55), repeats=2, steps=192
):
    """Explore sparse edits. Keep the original as the journal head.

    Candidate selection is finished and written before testing split 2.
    A test regression withholds the export. Rerunning the same directory
    is a reproducibility check and cannot count as independent evidence.
    Only use a trusted local workspace with one writer at a time.
    """
    panel.validate()
    require(
        type(resume) is bool
        and type(steps) is int
        and steps > 0
        and type(repeats) is int
        and repeats >= 2
        and isinstance(levels, (list, tuple))
        and 1 <= len(levels) <= 32
        and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (ridge, *levels))
        and len(set(levels)) == len(levels),
        "invalid teacher settings",
    )
    path = Path(folder)
    if resume:
        require(path.is_dir() and (path / "plan.json").is_file(), "no matching run to resume")
    else:
        path.mkdir(parents=True, exist_ok=False)
    plan = _settings(panel, ridge, levels, repeats, steps)
    _save(path / "plan.json", canonical(plan))
    identity = _stamp(plan)
    m = _model(panel)
    view = _chain(panel, panel.split != 2, repeats)
    book = path / "weights"
    session = view.journal(m, book, identity=identity, resume=book.exists())
    db = session.ledger
    db.verify()
    if db.head_id != db.root_id:
        db.checkout(db.root_id)
    folder = path / "sweeps"
    archive = Campaign(folder, plan, create=not folder.exists())
    options, diagnosis = _options(panel, m, ridge, levels, steps)
    _save(path / "fits.json", canonical(diagnosis))
    dev = {f"row-{i}" for i in torch.where(panel.split == 1)[0].tolist()}
    results = {}
    selected = None
    hold = None
    revision = None
    if options:
        results = session.sweep(options, campaign=archive, protocol=plan)

        def key(label):
            q = results[label].verdict
            cells, values = options[label]["weight"]
            movement = float((values.double() - panel.weight.flatten()[cells].double()).norm())
            return (
                len(dev.intersection(q["gains"])),
                len(dev.intersection(q["stabilized"])),
                len(q["gains"]),
                -len(cells),
                -movement,
            )

        eligible = [k for k, v in results.items() if v.passed and key(k)[0] + key(k)[1] > 0]
        if eligible:
            selected = max(eligible, key=key)
    table = {
        name: dict(
            _report(value.verdict),
            passed=value.passed,
            revision=value.revision,
            changed=len(options[name]["weight"][0]),
        )
        for name, value in results.items()
    }
    choice = dict(identity=identity, chosen=selected, trials=table, origin=db.root_id)
    _save(path / "selection.json", canonical(choice))
    status = "no eligible change"
    if selected is not None:
        patch = options[selected]
        # Confirm does a new live grade on all named schedules before write.
        revision = session.confirm(results[selected], patch, notes={"plan": identity})
        try:
            db.verify()
            w = m.weight.detach().clone()
            _save(
                path / "selection-id.json",
                canonical(dict(revision=revision, weight=fingerprint(w))),
            )
            timeline = session.timeline()
            _save(path / "timeline.json", canonical(timeline))
        finally:
            db.checkout(db.root_id)
        require(torch.equal(m.weight, panel.weight), "original was not restored")
        # No test state, label, or score participated in selection.
        test = _chain(panel, panel.split == 2, repeats)
        baseline = test.baseline(m)
        with db.view(revision) as target:
            require(torch.equal(target.weight, w), "checkout changed selected candidate")
            observation = test.baseline(target)
        hold = _report(compare_schedules(baseline, observation, require_gain=False))
        _save(
            path / "held-out.json",
            canonical(dict(result=hold, baseline=baseline, candidate=observation)),
        )
        if hold["clear"] and (hold["gains"] or hold["stabilized"]):
            status = "test gain with no observed losses"
            _save(path / "candidate.safetensors", save({"weight": w.contiguous()}))
        elif not hold["clear"]:
            status = "withheld after test regression or uncertain grade"
        else:
            status = "withheld without a test gain"
    require(
        torch.equal(m.weight, panel.weight) and db.head_id == db.root_id and db.verify(),
        "rollback failed",
    )
    require(panel.identity() == plan["input"], "experiment inputs changed")
    exported = status == "test gain with no observed losses"
    require(exported == (path / "candidate.safetensors").exists(), "stale export")
    report = dict(
        plan=identity,
        selected=selected,
        status=status,
        revision=revision,
        screened=len(results),
        exported=exported,
        restored=True,
        campaign=archive.audit(),
        held_out=hold,
        root=db.root_id,
        artifacts={
            f.name: file_id(f)
            for f in path.iterdir()
            if f.is_file()
            and f.name
            in {
                "plan.json",
                "fits.json",
                "selection.json",
                "selection-id.json",
                "timeline.json",
                "held-out.json",
                "candidate.safetensors",
            }
        },
    )
    _save(path / "report.json", canonical(report))
    return report | dict(reused=sum(1 for r in results.values() if r.cached))


def run(folder, source=None, **settings):
    r = teach(sample() if source is None else load_panel(source), folder, **settings)
    print("Local linear readout experiment. Original restored.")
    print("Screened", r["screened"], "candidates. Reused", r["reused"], "recorded grades.")
    print(r["status"])
    if r["held_out"] is not None:
        v = r["held_out"]
        print("Held-out stable wins", v["before_all"], "->", v["after_all"], "of", v["cases"])
        print("Previously correct cases lost", len(v["missing"]))
    print("Inspect", Path(folder) / "report.json")
    return r
