"""Replayable low-rank edits, paired guards and reversible candidate trials.

The tree owns the linear weights it edits for the whole session. Checkpoints
store FP32 factors and SHA-256 identities for affected input and output tensors.
A restore on mismatched input weights or a platform whose arithmetic changes
the edited bytes fails before checkout. Independent behavioral probes are
still required before promotion. See the vision lab guide for examples.
"""

from __future__ import annotations
import argparse, copy, dataclasses, gc, hashlib, json, math, os, re, sys, tempfile, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load as load_bytes, save as save_bytes

if __package__:
    from .wsp_surgery import (
        WeightPatchTransaction,
        _evaluation,
        _float_logits,
        anchor_check,
    )
else:
    from wsp_surgery import (
        WeightPatchTransaction,
        _evaluation,
        _float_logits,
        anchor_check,
    )

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _valid(ok, reason):
    if not ok:
        raise ValueError(reason)


def _json(x):
    return json.dumps(
        x, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _identity(t):
    a = t.detach().to("cpu").contiguous()
    d = hashlib.sha256(_json([str(a.dtype), list(a.shape)]))
    d.update(memoryview(a.view(torch.uint8).numpy()))
    return d.hexdigest()


def _immutable(path, raw):
    if path.exists():
        _valid(
            path.read_bytes() == raw, "Stored checkpoint differs from its fingerprint"
        )
        return
    # The hard link publishes a complete file without replacing a sibling writer.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            _valid(path.read_bytes() == raw, "Conflicting snapshot")
    finally:
        temp.unlink(missing_ok=True)


@dataclasses.dataclass
class ModuleDelta:
    module_name: str
    lora_B: torch.Tensor
    lora_A: torch.Tensor

    def scaled(self, factor):
        _valid(math.isfinite(factor), "Invalid scale")
        return ModuleDelta(
            self.module_name,
            self.lora_B.detach().float() * float(factor),
            self.lora_A.detach().float().clone(),
        )

    def fro_norm(self):
        B, A = self.lora_B.double(), self.lora_A.double()
        return float(((B.T @ B) * (A @ A.T)).sum().clamp_min(0.0).sqrt())


@dataclasses.dataclass
class CandidateDirection:
    name: str
    deltas: List[ModuleDelta]
    description: str = ""
    allow_trust_region_damp: bool = True


@dataclasses.dataclass
class WeightCommit:
    commit_id: str
    parent_id: Optional[str]
    label: str
    deltas: List[ModuleDelta]
    metrics: Dict[str, Any]
    timestamp: float


def _by_module(deltas):
    items = {}
    for d in deltas:
        name = d.module_name
        _valid(
            isinstance(name, str) and name.strip() and name not in items,
            "Invalid or repeated module",
        )
        b, a = d.lora_B, d.lora_A
        _valid(
            b.ndim == a.ndim == 2
            and b.shape[1] == a.shape[0] > 0
            and all(t.is_floating_point() and t.numel() for t in (b, a)),
            "Invalid factors",
        )
        b, a = (
            t.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
            for t in (b, a)
        )
        _valid(torch.isfinite(b).all() and torch.isfinite(a).all(), "Nonfinite factor")
        items[name] = ModuleDelta(name, b, a)
    _valid(items, "Empty edit")
    return items


def _unpack(sd):
    modules = {}
    for key, value in sd.items():
        m = re.fullmatch(r"(.+)\.lora_([AB])(?:\.weight)?", key)
        _valid(m is not None, "Unexpected tensor in low-rank checkpoint")
        name, suffix = m.groups()
        pair = modules.setdefault(name, {})
        _valid(suffix not in pair, "Ambiguous duplicate factor")
        pair[suffix] = value
    _valid(
        modules and all(set(v) == {"A", "B"} for v in modules.values()),
        "Empty or unpaired factor file",
    )
    return [ModuleDelta(k, v["B"], v["A"]) for k, v in sorted(modules.items())]


def read_adapter(path, *, legacy_scale=1.0, extras=False):
    """Read both historical .weight and direct suffixes. Apply alpha/r exactly once."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = f.keys()
        if extras:
            keys = [k for k in keys if re.fullmatch(r".+\.lora_[AB](?:\.weight)?", k)]
        pairs = _unpack({k: f.get_tensor(k) for k in keys})
        scale = (f.metadata() or {}).get("wsp_scales")
    if __package__:
        from .wsp_factors import parse_scales
    else:
        from wsp_factors import parse_scales
    raw = _by_module(pairs)
    values = parse_scales(scale, raw, legacy_scale)
    return list(_by_module([d.scaled(values[k]) for k, d in raw.items()]).values())


def fuse_directions_orthogonally(dir_a, dir_b, name=None):
    """Project the second direction off the active input space of the first B @ A.

    The reduced QR core keeps the dense output x input matrix out of memory.
    A rank-deficient or zero B does not protect unused rows of A. Evaluate the
    result afresh. Disjoint input directions can still change the same answers.
    """
    a = _by_module(dir_a.deltas)
    b = _by_module(dir_b.deltas)
    fused = []
    for key in dict.fromkeys([*a, *b]):
        if key not in b or key not in a:
            fused.append(a.get(key) or b[key])
            continue
        p, q = a[key], b[key]
        _valid(
            p.lora_A.shape[1] == q.lora_A.shape[1]
            and p.lora_B.shape[0] == q.lora_B.shape[0],
            "Different linear layers",
        )
        A, B = p.lora_A.double(), p.lora_B.double()
        Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
        Rb = torch.linalg.qr(B, mode="r").R
        _, s, vh = torch.linalg.svd(Rb @ Ra.T, full_matrices=False)
        basis = (
            vh[s > max(A.shape[1], B.shape[0]) * torch.finfo(s.dtype).eps * s[0]] @ Qa.T
        )
        right = q.lora_A.double()
        right = right - (right @ basis.T) @ basis
        fused.append(
            ModuleDelta(
                key,
                torch.cat((p.lora_B, q.lora_B), dim=1),
                torch.cat((p.lora_A, right.float())),
            )
        )
    return CandidateDirection(
        name or f"hybrid({dir_a.name}+{dir_b.name})",
        fused,
        f"Input-space projection of {dir_b.name} against {dir_a.name}",
    )


class WeightVersionTree:
    """Versioned FP32 factors indexed by branch. Assumes a single, exclusive writer."""

    @staticmethod
    def sparse(model, directory, *, identity, chain=None, resume=False, **options):
        """Open a separate, reversible 207 journal of actual weight coordinates."""
        if __package__:
            from .lab207_frontier.NeuronWorkshop.wsp_tools.wsp_weight_lab import WeightVersionTree
            from .wsp_live_surgery import LiveChain
        else:
            from lab207_frontier.NeuronWorkshop.wsp_tools.wsp_weight_lab import WeightVersionTree
            from wsp_live_surgery import LiveChain
        if isinstance(chain, LiveChain):
            return chain.journal(model, directory, identity=identity, resume=resume, **options)
        return WeightVersionTree.sparse(
            model, directory, identity=identity, chain=chain, resume=resume, **options
        )

    def __init__(self, model, *, chain=None):
        self.chain = chain
        self.model = model
        self._pristine_weights = {}
        self._origins = {}
        self._outputs = {"c0_base": {}}
        self._bindings = {}
        self.head_id = "c0_base"
        self._seq = 0
        self.commits = {
            self.head_id: WeightCommit(
                self.head_id,
                None,
                "pristine_base",
                [],
                dict(anchor_kl=0.0, target_score=0.0),
                time.time(),
            )
        }

    def _get_linear(self, name):
        mod = self.model.get_submodule(name)
        if (
            not isinstance(mod, nn.Linear)
            or not mod.weight.is_floating_point()
            or mod.weight.is_meta
        ):
            raise TypeError(f"Expected a materialized floating linear module at {name}")
        if name in self._bindings:
            _valid(self._bindings[name] is mod.weight, "Target parameter was replaced")
        return mod

    @torch.no_grad()
    def _ensure_pristine_saved(self, name):
        mod = self._get_linear(name)
        p = mod.weight
        if name not in self._pristine_weights:
            _valid(torch.isfinite(p).all(), "Nonfinite base")
            for w in self._bindings.values():
                _valid(
                    w.device != p.device
                    or w.untyped_storage().data_ptr() != p.untyped_storage().data_ptr(),
                    "Aliased targets",
                )
            a = p.detach().to("cpu", copy=True)
            self._origins[name] = _identity(a)
            self._pristine_weights[name] = a
            self._bindings[name] = p
        return mod

    def _lineage(self, cid):
        chain = []
        seen = set()
        while cid is not None:
            _valid(cid not in seen, "Cycle in weight history")
            c = self.commits[cid]
            _valid(c.commit_id == cid, "Invalid node")
            seen.add(cid)
            chain.append(c)
            cid = c.parent_id
        _valid(chain and chain[-1].commit_id == "c0_base", "Orphaned edit")
        return chain[::-1]

    def _expected(self, cid):
        expected = dict(self._origins)
        for c in self._lineage(cid):
            expected.update(self._outputs[c.commit_id])
        return expected

    def _prepare(self, deltas):
        prepared = list(_by_module(deltas).values())
        for d in prepared:
            p = self._get_linear(d.module_name).weight
            _valid(
                p.shape == (d.lora_B.shape[0], d.lora_A.shape[1]), "Delta dimensions"
            )
        return prepared

    def _transaction(self, deltas):
        t = WeightPatchTransaction(self.model)
        for d in deltas:
            t.add_rank_k_patch(
                d.module_name, self._get_linear(d.module_name), d.lora_B, d.lora_A
            )
        return t

    @torch.no_grad()
    def _rebuild(self, cid, extras=(), only=None):
        names = list(self._pristine_weights) if only is None else sorted(only)
        chain = self._lineage(cid)
        staged = {}
        for name in names:
            original = self._pristine_weights[name]
            target = self._get_linear(name).weight
            _valid(
                _identity(original) == self._origins[name]
                and original.dtype == target.dtype
                and target.shape == original.shape,
                "Base snapshot or dtype drift",
            )
            value = original.to(target.device, copy=True)
            with torch.autocast(device_type=value.device.type, enabled=False):
                for c in chain + [None]:
                    for d in c.deltas if c else extras:
                        if d.module_name != name:
                            continue
                        delta = (
                            d.lora_B.to(value.device) @ d.lora_A.to(value.device)
                        ).to(value.dtype)
                        value.add_(delta)
                        _valid(torch.isfinite(value).all(), "Nonfinite replay")
                        if c:
                            _valid(
                                _identity(value) == self._outputs[c.commit_id][name],
                                "Replayed bytes differ from saved edit",
                            )
            staged[name] = value.to("cpu")
        return staged

    @torch.no_grad()
    def checkout(self, commit_id):
        chain = self._lineage(commit_id)
        staged = self._rebuild(commit_id)
        # No live writes until all target tensors have replayed and matched.
        original = {
            n: self._get_linear(n).weight.detach().to("cpu", copy=True) for n in staged
        }
        try:
            for n, value in staged.items():
                self._get_linear(n).weight.copy_(value)
            self.head_id = commit_id
        except BaseException:
            for n, value in original.items():
                self._get_linear(n).weight.copy_(value)
            raise
        return dict(
            head=commit_id,
            label=self.commits[commit_id].label,
            depth=len(chain) - 1,
            deltas_replayed=sum(len(c.deltas) for c in chain),
        )

    def rollback(self, steps=1):
        _valid(type(steps) is int and steps >= 0, "Expected nonnegative steps")
        path = self._lineage(self.head_id)
        return self.checkout(path[max(0, len(path) - 1 - steps)].commit_id)

    @torch.no_grad()
    def commit_deltas(self, label, deltas, metrics=None, already_applied=False):
        _valid(isinstance(label, str) and label.strip(), "Empty label")
        props = copy.deepcopy(dict(metrics or {}))
        _json(props)
        edits = self._prepare(deltas)
        names = {d.module_name for d in edits}
        _valid(
            not already_applied or names.issubset(self._origins),
            "Snapshot every target before an external edit",
        )
        for n in sorted(names):
            self._ensure_pristine_saved(n)
        prev = self._expected(self.head_id)
        prefix = re.sub("[^a-zA-Z0-9_-]+", "_", label[:24]) or "node"
        cid = f"c{self._seq + 1}_{prefix}"
        _valid(cid not in self.commits, "Duplicate commit")
        record = WeightCommit(cid, self.head_id, label, edits, props, time.time())
        t = None
        try:
            if already_applied:
                proposed = self._rebuild(self.head_id, edits, names)
                for n, r in proposed.items():
                    _valid(
                        _identity(self._get_linear(n).weight) == _identity(r),
                        "Live edit differs from factors",
                    )
            else:
                for n in names:
                    _valid(
                        _identity(self._get_linear(n).weight) == prev[n],
                        "Unrecorded change on target",
                    )
            if self.chain:
                if already_applied:
                    self.checkout(record.parent_id)
                with _evaluation(self.model):
                    before = self.chain.baseline(self.model)
            if not already_applied or self.chain:
                t = self._transaction(edits)
                t.apply()
            if self.chain:
                with _evaluation(self.model):
                    report = self.chain.assess(
                        self.model,
                        before,
                        label,
                        identity=dict(parent=record.parent_id, proposed=cid),
                    )
                    _valid(report["accepted"], "Answer retention declined this edit")
                    props["chain"] = report
                    _json(props)
            outputs = {n: _identity(self._get_linear(n).weight) for n in names}
            result = copy.deepcopy(record)
            self.commits[cid] = record
            self._outputs[cid] = outputs
            self.head_id = cid
            self._seq += 1
            return result
        except BaseException:
            if t:
                t.rollback()
            elif already_applied:
                self.checkout(record.parent_id)
            self.commits.pop(cid, None)
            self._outputs.pop(cid, None)
            raise

    def isolate_edits(self, candidates, **options):
        """Test combinations and return their retention report and optional uncommitted factors."""
        if __package__:
            from .wsp_live_interactions import isolate
        else:
            from wsp_live_interactions import isolate
        return isolate(self, candidates, **options)

    def verify_current(self):
        for n, h in self._expected(self.head_id).items():
            _valid(
                _identity(self._get_linear(n).weight) == h,
                "Live weights diverge from HEAD",
            )

    def audit_chain(self, observer=None, *, destination=None):
        if __package__:
            from .wsp_live_surgery import trace_tree
        else:
            from wsp_live_surgery import trace_tree
        return trace_tree(self, observer, destination=destination)

    def history(self):
        return [
            dict(
                commit_id=c.commit_id,
                parent_id=c.parent_id,
                label=c.label,
                num_deltas=len(c.deltas),
                metrics=copy.deepcopy(c.metrics),
            )
            for c in self._lineage(self.head_id)
        ]

    def load_commit_from_safetensors(
        self, st_path, label="loaded_commit", *, legacy_scale=1.0
    ):
        return self.commit_deltas(
            label,
            read_adapter(st_path, legacy_scale=legacy_scale),
            dict(source=Path(st_path).name),
        )

    def save_ledger(self, out_dir):
        """Save all branches. Duplicate factors share an immutable, exact FP32 blob.

        Earlier manifests remain addressable by their SHA. The root ledger is a
        replaceable pointer plus a copy of the latest snapshot for older readers.
        """
        root = Path(out_dir)
        root.mkdir(exist_ok=True, parents=True)
        active = root / "weight_lab_ledger.json"
        for n, h in self._expected(self.head_id).items():
            _valid(
                _identity(self._get_linear(n).weight) == h,
                "Live weights diverge from HEAD",
            )
        if active.exists():
            old = json.loads(active.read_bytes())
            _valid(
                old.get("version") == 2
                and old["commits"]["c0_base"]["timestamp"]
                == self.commits["c0_base"].timestamp,
                "Directory belongs to another tree. Choose a new ledger directory",
            )
            _valid(
                (
                    root / ("revision-" + _sha(active.read_bytes()) + ".json")
                ).read_bytes()
                == active.read_bytes(),
                "Previous ledger damaged",
            )
        meta = dict(
            version=2,
            head_id=self.head_id,
            commits={},
            base_weights=self._origins,
            seq=self._seq,
        )
        files = set()
        for cid, c in self.commits.items():
            self._lineage(cid)
            file = None
            doc = None
            if c.deltas:
                sd = {
                    d.module_name + ".lora_" + part: getattr(
                        d, "lora_" + part
                    ).contiguous()
                    for d in c.deltas
                    for part in ("B", "A")
                }
                data = save_bytes(sd)
                doc = _sha(data)
                file = "delta-" + doc + ".safetensors"
                _immutable(root / file, data)
                files.add(file)
            meta["commits"][cid] = dict(
                commit_id=cid,
                label=c.label,
                parent_id=c.parent_id,
                metrics=c.metrics,
                delta_file=file,
                sha256=doc,
                timestamp=c.timestamp,
                outputs=self._outputs[cid],
            )
        raw = _json(meta)
        rev = _sha(raw)
        _immutable(root / ("revision-" + rev + ".json"), raw)
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                tmp.write(raw)
                tmp.flush()
                os.fsync(tmp.fileno())
            except BaseException:
                tmp.close()
                path.unlink(missing_ok=True)
                raise
        try:
            os.replace(path, active)
        finally:
            path.unlink(missing_ok=True)
        return dict(
            ledger_path=str(active),
            revision=rev,
            commits=len(self.commits),
            delta_files=len(files),
        )

    @torch.no_grad()
    def restore_ledger(self, source, revision=None):
        """Verify graph, pristine weights and hashes before restoring a v2 tree into a new session."""
        _valid(
            len(self.commits) == 1 and self.head_id == "c0_base" and not self._origins,
            "Restore needs a fresh tree",
        )
        root = Path(source)
        if revision is None:
            blob = (root / "weight_lab_ledger.json").read_bytes()
            revision = _sha(blob)
        _valid(
            isinstance(revision, str) and re.fullmatch("[0-9a-f]{64}", revision),
            "Bad revision",
        )
        archive = root / ("revision-" + revision + ".json")
        _valid(archive.is_file(), "Saved revision missing")
        raw = archive.read_bytes()
        _valid(_sha(raw) == revision, "Invalid revision fingerprint")
        meta = json.loads(raw)
        _valid(_json(meta) == raw and meta.get("version") == 2, "Invalid ledger format")
        fresh = type(self)(self.model, chain=self.chain)
        for name, wanted in meta["base_weights"].items():
            fresh._ensure_pristine_saved(name)
            _valid(fresh._origins[name] == wanted, "Base weights differ at " + name)
        counts = set()
        fresh.commits = {}
        for cid, entry in meta["commits"].items():
            n = re.fullmatch("c([0-9]+)_[a-zA-Z0-9_-]+", cid)
            _valid(
                n and entry["commit_id"] == cid and int(n[1]) not in counts,
                "Invalid commit identity",
            )
            counts.add(int(n[1]))
            parent = entry["parent_id"]
            file = entry["delta_file"]
            if cid == "c0_base":
                _valid(
                    parent is None
                    and file is None
                    and not entry["outputs"]
                    and entry["sha256"] is None,
                    "Invalid base",
                )
                edits = []
            else:
                _valid(
                    parent in meta["commits"]
                    and int(parent[1:].split("_")[0]) < int(n[1]),
                    "Broken parent",
                )
                h = entry["sha256"]
                _valid(
                    isinstance(h, str)
                    and re.fullmatch("[a-f0-9]{64}", h)
                    and file == "delta-" + h + ".safetensors",
                    "Invalid delta identity",
                )
                path = root / file
                _valid(path.is_file(), "Missing stored delta")
                raw = path.read_bytes()
                _valid(_sha(raw) == h, "Damaged factor file")
                sd = load_bytes(raw)
                _valid(
                    all(t.dtype == torch.float32 for t in sd.values()),
                    "Expected FP32 factors",
                )
                edits = fresh._prepare(_unpack(sd))
                _valid(
                    {d.module_name for d in edits}
                    == set(entry["outputs"])
                    <= fresh._origins.keys(),
                    "Missing output or base identity",
                )
            fresh.commits[cid] = WeightCommit(
                cid, parent, entry["label"], edits, entry["metrics"], entry["timestamp"]
            )
            fresh._outputs[cid] = entry["outputs"]
        _valid(
            type(meta["seq"]) is int
            and meta["seq"] == len(counts) - 1
            and counts == set(range(len(counts)))
            and meta["head_id"] in fresh.commits
            and "c0_base" in fresh.commits,
            "Incomplete commit graph",
        )
        fresh._seq = meta["seq"]
        # Replay every branch, including dormant siblings, before touching live weights.
        for cid, c in fresh.commits.items():
            if c.deltas:
                fresh._rebuild(cid, only=fresh._outputs[cid])
        result = fresh.checkout(meta["head_id"])
        self.__dict__.update(fresh.__dict__)
        return dict(**result, revision=revision)


class MultiDirectionArena:
    """Independent reversible trials, explicit scales and optional per-case acceptance."""

    def __init__(
        self,
        tree,
        anchor_logits_fn,
        target_score_fn,
        max_anchor_kl=0.01,
        max_norm_ratio=1.15,
        kl_penalty=50.0,
        *,
        max_case_kl=None,
        accepted_ids=None,
    ):
        self.tree = tree
        self.anchor_logits_fn = anchor_logits_fn
        self.target_score_fn = target_score_fn
        self.max_anchor_kl = float(max_anchor_kl)
        self.max_norm_ratio = float(max_norm_ratio)
        self.kl_penalty = float(kl_penalty)
        self.max_case_kl = None if max_case_kl is None else float(max_case_kl)
        self.accepted_ids = accepted_ids
        _valid(
            all(
                math.isfinite(v) and v >= 0
                for v in (
                    self.max_anchor_kl,
                    self.max_norm_ratio,
                    self.kl_penalty,
                    self.max_case_kl,
                )
                if v is not None
            ),
            "Invalid guard",
        )

    @torch.no_grad()
    def evaluate_candidates(
        self,
        candidates,
        try_orthogonal_hybrid=True,
        auto_commit_best=True,
        min_gain_to_commit=1e-4,
    ):
        started = time.monotonic()
        start = self.tree.head_id
        model = self.tree.model
        _valid(
            math.isfinite(min_gain_to_commit) and min_gain_to_commit >= 0,
            "Invalid gain threshold",
        )
        candidates = list(candidates)
        _valid(
            len({c.name for c in candidates}) == len(candidates)
            and all(isinstance(c.name, str) and c.name for c in candidates),
            "Invalid or duplicate candidate name",
        )

        def target():
            value = float(self.target_score_fn(model))
            _valid(math.isfinite(value), "Invalid target score")
            return value

        def public(t):
            return {k: v for k, v in t.items() if k != "deltas"}

        def order(t):
            return (t["safe"], t["composite"], t["gain"], -t["anchor_kl"], -t["scale"])

        with _evaluation(model):
            ref = _float_logits(self.anchor_logits_fn(model))
            ref_norm = float(ref.double().norm())
            if self.accepted_ids is not None:
                anchor_check(ref, ref, self.accepted_ids)
            base = target()
            chain = self.tree.chain
            before = chain.baseline(model) if chain else None

            def trial(cand, scale):
                edited = [d.scaled(scale) for d in self.tree._prepare(cand.deltas)]
                tx = self.tree._transaction(edited)
                try:
                    tx.apply()
                    logits = _float_logits(self.anchor_logits_fn(model))
                    guard = anchor_check(ref, logits, self.accepted_ids)
                    norm = float(logits.double().norm())
                    ratio = (
                        norm / ref_norm
                        if ref_norm
                        else (1.0 if norm == 0 else norm / 1.0e-12)
                    )
                    value = target()
                    if chain:
                        limits = (
                            guard["mean"] <= self.max_anchor_kl
                            and ratio <= self.max_norm_ratio
                            and (
                                self.max_case_kl is None
                                or guard["peak"] <= self.max_case_kl
                            )
                            and not guard["lost"]
                        )
                        guard["chain"] = chain.assess(
                            model,
                            before,
                            cand.name,
                            limits=limits,
                            identity=dict(parent=start, scale=scale),
                        )
                    _valid(self.tree.head_id == start, "Probe changed the tree")
                finally:
                    tx.rollback()
                gain = value - base
                composite = gain - self.kl_penalty * guard["mean"]
                _valid(
                    all(math.isfinite(k) for k in (gain, composite, ratio)),
                    "Nonfinite trial",
                )
                safe = (
                    guard["mean"] <= self.max_anchor_kl
                    and ratio <= self.max_norm_ratio
                    and (self.max_case_kl is None or guard["peak"] <= self.max_case_kl)
                    and not guard["lost"]
                )
                if chain:
                    safe = safe and guard["chain"]["accepted"]
                return dict(
                    name=cand.name,
                    scale=scale,
                    safe=safe,
                    anchor_kl=guard["mean"],
                    norm_ratio=ratio,
                    checks=guard,
                    target_score=value,
                    gain=gain,
                    composite=composite,
                    deltas=edited,
                )

            all_trials = []

            def probe(c):
                rows = [
                    trial(c, s)
                    for s in ((1.0, 0.5, 0.25) if c.allow_trust_region_damp else (1.0,))
                ]
                all_trials.extend(rows)
                return max(rows, key=order)

            leaders = [probe(c) for c in candidates]
            top = [
                r
                for r in sorted(leaders, key=order, reverse=True)
                if r["safe"] and r["gain"] > 0
            ]
            if try_orthogonal_hybrid and len(top) >= 2:
                x, y = [CandidateDirection(t["name"], t["deltas"]) for t in top[:2]]
                leaders.append(probe(fuse_directions_orthogonally(x, y)))
            possible = [
                t
                for t in all_trials
                if t["safe"]
                and t["gain"] > 0
                and t["gain"] >= min_gain_to_commit
                and t["composite"] > 0
            ]
            winner = max(possible, key=order, default=None)
        cid = None
        if auto_commit_best and winner is not None:
            record = self.tree.commit_deltas(
                winner["name"], winner["deltas"], metrics=public(winner)
            )
            cid = record.commit_id
        return dict(
            start_head=start,
            new_head=self.tree.head_id,
            committed=cid is not None,
            committed_id=cid,
            base_target_score=base,
            winner=public(winner) if winner else None,
            leaderboard=[public(r) for r in sorted(leaders, key=order, reverse=True)],
            trials=[public(t) for t in all_trials],
            elapsed_s=time.monotonic() - started,
        )


def verify(model_id: str = "./local-model") -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from wsp_tools.cloud_inkling_run import _find_layers, _find_lm_head
    from wsp_tools.wsp_surgery import alpha_edit_linear

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"\n=== WeightSurgeryLab (Git-for-Weights + Multi-Direction Arena) Verification ({model_id}, {device}) ==="
    )
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=False, dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    layers, lpath = _find_layers(model)
    lm_head = _find_lm_head(model)

    # Target final layer output projection
    l_idx = len(layers) - 1
    target_name = f"{lpath}.{l_idx}.self_attn.o_proj"
    target_mod = model.get_submodule(target_name)
    in_d = target_mod.in_features
    W_lm = lm_head.weight.detach().float().to(device)

    anchors = [
        "The capital of France is",
        "Water boils at 100 degrees",
        "The chemical symbol for gold is",
        "Python is a programming",
    ]
    anchor_ids = [tok(p, return_tensors="pt").input_ids.to(device) for p in anchors]

    # Probe target: two orthogonal steering objectives on a prompt!
    probe_ids = tok("Check reasoning status now:", return_tensors="pt").input_ids.to(
        device
    )

    def _tid(s: str) -> int:
        return tok.encode(s, add_special_tokens=False)[-1]

    tid_v, tid_d = _tid(" Verify"), _tid(" Wait")
    tid_ok, tid_no = _tid(" Done"), _tid(" Error")

    # Collect preserved anchor activations + probe activation at `target_mod`
    K_buf: List[torch.Tensor] = []
    h_p = target_mod.register_forward_hook(
        lambda _m, inp, _o: K_buf.append(inp[0].detach().float().reshape(-1, in_d))
    )
    with torch.no_grad():
        for ids in anchor_ids:
            _ = model(input_ids=ids)
    K_pres = torch.cat(K_buf, dim=0)
    K_buf.clear()
    with torch.no_grad():
        _ = model(input_ids=probe_ids)
    k_probe = K_buf[-1][-1]  # last token input at target_mod!
    h_p.remove()

    # Build 4 competing surgical directions to test simultaneously in the Arena!
    #   Dir 1 (good_verify): clean AlphaEdit pushing `Verify > Wait` inside anchor nullspace
    #   Dir 2 (good_done)  : clean AlphaEdit pushing `Done > Error` on a slightly perturbed orthogonal key
    #   Dir 3 (too_strong) : 12x over-amplified edit that violates KL at 1.0x -> Arena auto-damps via trust region!
    #   Dir 4 (destructive): huge random noise -> MUST be rejected by safety gate!
    u_v = F.normalize(W_lm[tid_v] - W_lm[tid_d], dim=0)
    u_d = F.normalize(W_lm[tid_ok] - W_lm[tid_no], dim=0)
    W0 = target_mod.weight.detach().float()

    B1, A1, _ = alpha_edit_linear(
        target_mod,
        K_pres,
        k_probe,
        torch.mv(W0, k_probe) + u_v * 6.0,
        energy_keep=0.995,
    )
    B2, A2, _ = alpha_edit_linear(
        target_mod,
        K_pres,
        k_probe,
        torch.mv(W0, k_probe) + u_d * 6.0,
        energy_keep=0.995,
    )
    B_bad = torch.randn(target_mod.out_features, 8, device=device) * 0.8
    A_bad = torch.randn(8, in_d, device=device) * 0.8

    candidates = [
        CandidateDirection(
            "dir_verify", [ModuleDelta(target_name, B1.cpu(), A1.cpu())]
        ),
        CandidateDirection("dir_done", [ModuleDelta(target_name, B2.cpu(), A2.cpu())]),
        CandidateDirection(
            "dir_overstrong", [ModuleDelta(target_name, (B1 * 4.0).cpu(), A1.cpu())]
        ),
        CandidateDirection(
            "dir_destructive_noise",
            [ModuleDelta(target_name, B_bad.cpu(), A_bad.cpu())],
            allow_trust_region_damp=False,
        ),
    ]

    anchor_fn = lambda m: torch.cat(
        [m(input_ids=ids).logits[:, -1, :] for ids in anchor_ids], dim=0
    )

    def target_score_fn(m: nn.Module) -> float:
        lg = m(input_ids=probe_ids).logits[0, -1].float()
        return float((lg[tid_v] - lg[tid_d] + lg[tid_ok] - lg[tid_no]).item())

    # Snapshot exact pristine weight to prove 0.0e+00 rollback!
    pristine_snap = target_mod.weight.detach().cpu().clone()

    tree = WeightVersionTree(model)
    arena = MultiDirectionArena(
        tree, anchor_fn, target_score_fn, max_anchor_kl=0.01, kl_penalty=20.0
    )
    res = arena.evaluate_candidates(
        candidates, try_orthogonal_hybrid=True, auto_commit_best=True
    )

    print(
        f"  Arena tested {len(res['leaderboard'])} directions (incl. auto hybrid!) in {res['elapsed_s']}s | base_score={res['base_target_score']:.2f}:"
    )
    for row in res["leaderboard"]:
        print(
            f"    - {row['name']:28s} | safe={str(row['safe']):5s} | scale={row['scale']:4.2f} "
            f"| KL={row['anchor_kl']:.2e} | gain={row['gain']:+6.2f} | comp={row['composite']:+7.2f}"
        )

    # Verify destructive noise was strictly rejected!
    bad_row = next(
        r for r in res["leaderboard"] if r["name"] == "dir_destructive_noise"
    )
    ok_reject = not bad_row["safe"]
    ok_commit = (
        res["committed"] and res["winner"] is not None and res["winner"]["gain"] > 1.0
    )
    if not res["committed"] or res["winner"] is None:
        tree.verify_current()
        print("  No qualifying edit committed. The original checkpoint is intact.")
        return False

    # Test Save Ledger -> Second Commit -> Exact Bit-for-Bit Rollback to c0_base -> Checkout back to winner!
    with tempfile.TemporaryDirectory(prefix="wsp-check-") as tmp_dir:
        saved_info = tree.save_ledger(tmp_dir)
    win_id = tree.head_id
    win_score = target_score_fn(model)

    # Rollback to pristine base -> MUST be exact 0.0e+00 tensor diff!
    tree.rollback(steps=1)
    rb_diff = float(
        (target_mod.weight.detach().cpu() - pristine_snap).abs().max().item()
    )

    # Jump forward again to committed winner -> MUST match exact win_score!
    tree.checkout(win_id)
    fwd_score = target_score_fn(model)
    ok_timetravel = (rb_diff == 0.0) and (abs(fwd_score - win_score) < 1e-4)

    print(
        f"  [1] Destructive edit blocked      : rejected={ok_reject} (KL={bad_row['anchor_kl']:.2e}) {'OK' if ok_reject else 'FAIL'}"
    )
    print(
        f"  [2] Winner auto-committed         : head={win_id}, gain={res['winner']['gain']:+.2f}, KL={res['winner']['anchor_kl']:.2e} {'OK' if ok_commit else 'FAIL'}"
    )
    print(
        f"  [3] Bit-for-bit rollback & replay : base_diff={rb_diff:.1e}, replay_score={fwd_score:.2f} (exp {win_score:.2f}) | saved={saved_info['delta_files']} files {'OK' if ok_timetravel else 'FAIL'}"
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok_reject and ok_commit and ok_timetravel


def main():
    ap = argparse.ArgumentParser(description="WeightSurgeryLab Verification")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.model) else 1)


if __name__ == "__main__":
    main()
