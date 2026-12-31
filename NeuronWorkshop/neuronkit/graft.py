"""Trial edits of plain linear layers. Only selected slices are journaled."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from itertools import combinations
import hashlib, json, os, tempfile
from itertools import chain
import torch
from torch import nn


def _require(test, reason):
    if not test:
        raise ValueError(reason)


def _ids(seq, n):
    if isinstance(seq, (list, tuple)):
        _require(not any(isinstance(x, bool) for x in seq), "boolean indices")
    x = torch.as_tensor(seq, device="cpu")
    _require(
        x.ndim == 1
        and x.dtype in (torch.int32, torch.int64)
        and len(x) > 0
        and x.unique().numel() == len(x)
        and x.min() >= 0
        and x.max() < n,
        "invalid, duplicate or empty neuron indices",
    )
    return x.long().clone()


def _linear(net, key):
    m = net.get_submodule(key)
    _require(
        isinstance(m, nn.Linear) and not m.weight.is_meta and m.weight.is_floating_point(),
        "expected a materialized floating Linear",
    )
    return m


def _fingerprint(x):
    return hashlib.sha256(
        x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


@dataclass(frozen=True)
class Edit:
    name: str
    axis: int
    ids: torch.Tensor
    old: torch.Tensor
    new: torch.Tensor


def _stamp(e):
    return (
        e.name,
        e.axis,
        tuple((tuple(t.shape), str(t.dtype), _fingerprint(t)) for t in (e.ids, e.old, e.new)),
    )


def _overlap(p, v):
    if v.device != p.device or v.is_meta or v.layout != torch.strided:
        return False
    a, b = p.untyped_storage(), v.untyped_storage()
    return a.data_ptr() < b.data_ptr() + b.nbytes() and b.data_ptr() < a.data_ptr() + a.nbytes()


def _publish(path, payload):
    target = Path(path)
    fd, image = tempfile.mkstemp(dir=target.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        from workshop_core.common import publish_file
        publish_file(image, target)
    finally:
        Path(image).unlink(missing_ok=True)


class Surgery:
    """One plan per model. Use in a single thread, outside training. One edit per tensor."""

    def __init__(self, model):
        self.net = model
        self.edits = []
        self._checks = []
        self.active = False

    def _verify_plan(self):
        _require(self._checks == [_stamp(e) for e in self.edits], "staged edit has changed")

    def _resolve(self, name):
        p = self.net.get_parameter(name)
        _require(
            not p.is_meta
            and p.layout == torch.strided
            and p.is_floating_point()
            and p.is_contiguous()
            and p.numel(),
            "need a contiguous floating parameter",
        )
        aliases = [
            k
            for k, v in chain(
                self.net.named_parameters(remove_duplicate=False),
                self.net.named_buffers(remove_duplicate=False),
            )
            if _overlap(p, v)
        ]
        _require(aliases == [name], "shared storage or noncanonical key")
        return p

    @torch.no_grad()
    def stage(self, name, axis, indices, values):
        _require(
            not self.active and not any(e.name == name for e in self.edits),
            "late or duplicate edit",
        )
        p = self._resolve(name)
        _require(type(axis) is int and 0 <= axis < p.ndim, "bad axis")
        ids = _ids(indices, p.size(axis))
        old = p.index_select(axis, ids.to(p.device)).cpu()
        raw = torch.as_tensor(values)
        _require(
            not raw.is_complex() and not raw.is_meta and raw.layout == torch.strided,
            "unsupported edit storage",
        )
        new = raw.detach().to(device="cpu", dtype=p.dtype).contiguous().clone()
        _require(
            new.shape == old.shape and torch.isfinite(old).all() and torch.isfinite(new).all(),
            "shape mismatch or nonfinite edit",
        )
        entry = Edit(name, axis, ids, old, new)
        self.edits.append(entry)
        self._checks.append(_stamp(entry))
        return self

    def _check(self, e, expected):
        p = self._resolve(e.name)
        cur = p.detach().index_select(e.axis, e.ids.to(p.device))
        _require(
            cur.dtype == expected.dtype
            and cur.shape == expected.shape
            and _fingerprint(cur) == _fingerprint(expected),
            "weight drift at " + e.name,
        )
        return p

    @torch.no_grad()
    def _put(self, e, v):
        p = self.net.get_parameter(e.name)
        p.index_copy_(e.axis, e.ids.to(p.device), v.to(p.device))

    @torch.no_grad()
    def changes(self, *, max_bytes=512 * 1024**2):
        """Translate a staged surgery to Ledger coordinates. No full-size ID grid.

        Rechecks every before image, even a no-op. Preserves signed-zero
        changes. Call at the same checkpoint you plan to preview or commit to.
        While a Ledger owns the model, pass these changes to its trial
        method. Direct Surgery.trial() changes version counters and breaks
        the ledger's exclusivity check even when it restores every byte.
        max_bytes caps estimated expanded coordinate and value workspace.
        """
        from .ledger import _bits

        _require(
            type(max_bytes) is int and max_bytes > 0 and not self.active and self.edits,
            "expected an inactive, nonempty plan with a positive budget",
        )
        self._verify_plan()
        out = {}
        used = 0
        for e in self.edits:
            p = self._check(e, e.old)
            n = e.new.numel()
            _require(
                used + n * (64 + 4 * p.element_size()) <= max_bytes,
                "slice conversion exceeds budget",
            )
            keep = (_bits(e.old) != _bits(e.new)).any(1).nonzero().flatten()
            if not len(keep):
                continue
            # A contiguous dimension of length one can have arbitrary stride.
            if p.size(e.axis) == 1:
                cells = keep
            else:
                from math import prod

                step = prod(p.shape[e.axis + 1 :])
                split = step * len(e.ids)
                cells = (
                    (keep // split) * (step * p.size(e.axis))
                    + e.ids[(keep // step) % len(e.ids)] * step
                    + keep % step
                )
            out[e.name] = (cells, e.new.flatten()[keep])
            used += len(keep) * (8 + p.element_size())
        _require(out, "surgery contains no changed cells")
        return out

    @contextmanager
    def trial(self):
        _require(not self.active and self.edits, "empty or already active plan")
        self._verify_plan()
        # Keep a private before-image, indices and reference to the *actual*
        # tensor. Neither edits to this public plan nor reassignment of the
        # module may redirect recovery into a different parameter.
        pending = []
        for e in self.edits:
            p = self._check(e, e.old)
            pending.append((Edit(e.name, e.axis, e.ids.clone(), e.old.clone(), e.new), p))
        used = []
        self.active = True
        try:
            for e, p in pending:
                used.append((e, p))
                self._put(e, e.new)
            for e, p in pending:
                self._check(e, e.new)
            yield self.net
        finally:
            failed = []
            try:
                with torch.no_grad():
                    for e, p in reversed(used):
                        try:
                            p.index_copy_(e.axis, e.ids.to(p.device), e.old.to(p.device))
                            _require(self._check(e, e.old) is p, "parameter replaced")
                        except Exception as exc:
                            failed.append((e.name, exc))
            finally:
                self.active = False
            if failed:
                raise ValueError(
                    "cannot verify restoration of " + ", ".join(k for k, _ in failed)
                ) from failed[0][1]
            self._verify_plan()

    def save(self, path, *, legacy=False):
        from safetensors.torch import save

        _require(self.edits and not self.active, "finish your trial first")
        _require(type(legacy) is bool, "invalid format setting")
        self._verify_plan()
        data = {}
        entries = []
        for i, e in enumerate(self.edits):
            p = self._check(e, e.old)
            item = [e.name, e.axis, _fingerprint(e.old)]
            if not legacy:
                item.extend([list(p.shape), str(p.dtype), _fingerprint(e.ids), _fingerprint(e.new)])
            entries.append(item)
            data[str(i) + ".ids"] = e.ids
            data[str(i) + ".value"] = e.new
        payload = save(
            data,
            metadata={"manifest": json.dumps(entries), "format": "nw201" if legacy else "nw207"},
        )
        _publish(path, payload)
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def load(cls, model, path, *, sha256=None):
        from safetensors import safe_open

        def verify_file():
            if sha256 is None:
                return
            sc = hashlib.sha256()
            with Path(path).open("rb") as stream:
                for part in iter(lambda: stream.read(1024 * 1024), b""):
                    sc.update(part)
            _require(type(sha256) is str and sc.hexdigest() == sha256, "patch digest mismatch")

        verify_file()
        plan = cls(model)
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            _require(meta.get("format") in ("nw201", "nw207"), "wrong patch format")
            modern = meta["format"] == "nw207"
            entries = json.loads(meta.get("manifest", "null"))
            _require(
                isinstance(entries, list)
                and entries
                and set(f.keys())
                == {f"{i}.{s}" for i in range(len(entries)) for s in ("ids", "value")},
                "bad manifest",
            )
            for i, entry in enumerate(entries):
                _require(
                    isinstance(entry, list) and len(entry) == (7 if modern else 3),
                    "malformed patch entry",
                )
                key, axis, sha = entry[:3]
                ids = f.get_tensor(str(i) + ".ids")
                value = f.get_tensor(str(i) + ".value")
                if modern:
                    ref = plan._resolve(key)
                    _require(
                        entry[3] == list(ref.shape)
                        and str(ref.dtype) == entry[4]
                        and value.dtype == ref.dtype
                        and ids.dtype == torch.long
                        and _fingerprint(ids) == entry[5]
                        and _fingerprint(value) == entry[6],
                        "patch shape, dtype, or content mismatch",
                    )
                plan.stage(key, axis, ids, value)
                _require(_fingerprint(plan.edits[-1].old) == sha, "mismatched source slices")
        verify_file()
        return plan


@torch.no_grad()
def transplant(
    host,
    donor,
    *,
    host_pair,
    donor_pair,
    host_ids,
    donor_ids,
    blend=1.0,
    input_map=None,
    output_map=None,
):
    """Pairs are (up, down) or (up, down, gate) names. Optional maps reshape the donor coordinates."""
    _require(
        len(host_pair) == len(donor_pair) and len(host_pair) in (2, 3) and 0 < blend <= 1,
        "incompatible pairs or blend",
    )
    plan = Surgery(host)
    h = [_linear(host, k) for k in host_pair]
    d = [_linear(donor, k) for k in donor_pair]
    for m in (h, d):
        _require(
            m[0].out_features == m[1].in_features
            and (len(m) == 2 or m[2].weight.shape == m[0].weight.shape),
            "unpaired feed-forward projections",
        )
    hi = _ids(host_ids, h[0].out_features)
    di = _ids(donor_ids, d[0].out_features)
    _require(len(hi) == len(di), "different neuron counts")
    for slot, (key, target, source) in enumerate(zip(host_pair, h, d)):
        axis = int(slot == 1)
        a = target.weight.index_select(axis, hi.to(target.weight.device)).cpu()
        b = source.weight.index_select(axis, di.to(source.weight.device)).cpu()
        dtype = torch.float64 if torch.float64 in (a.dtype, b.dtype) else torch.float32
        a, b = a.to(dtype), b.to(dtype)
        if axis == 0 and input_map is not None:
            b = b @ torch.as_tensor(input_map, dtype=dtype, device="cpu")
        if axis == 1 and output_map is not None:
            b = torch.as_tensor(output_map, dtype=dtype, device="cpu") @ b
        _require(a.shape == b.shape, "provide an explicit map for unequal widths")
        plan.stage(key + ".weight", axis, hi, b if blend == 1 else torch.lerp(a, b, blend))
        if axis == 0 and (target.bias is not None or source.bias is not None):
            _require(
                target.bias is not None,
                "cannot represent a donor bias in a bias-free host",
            )
            x = target.bias.detach().cpu()[hi].to(dtype)
            y = (
                torch.zeros_like(x)
                if source.bias is None
                else source.bias.detach().cpu()[di].to(dtype)
            )
            plan.stage(key + ".bias", 0, hi, torch.lerp(x, y, blend))
    return plan


@contextmanager
def record_inputs(model, name):
    """Capture the input of a named projection for a bounded probe batch."""
    rows = []

    def save(_, args):
        x = args[0].detach()
        rows.append(x.reshape(-1, x.shape[-1]).float().cpu().clone())

    handle = _linear(model, name).register_forward_pre_hook(save)
    try:
        yield rows
    finally:
        handle.remove()


def expand_pair(model, pair, count):
    """Return a widened copy with silent cells. Plain Linear -> pointwise activation -> Linear only."""
    from copy import deepcopy

    _require(
        type(count) is int and count > 0 and len(pair) == 2 and pair[0] != pair[1],
        "expected an up/down pair and a positive count",
    )
    result = deepcopy(model)
    up, down = [_linear(result, k) for k in pair]
    n = up.out_features
    _require(down.in_features == n and up.weight is not down.weight, "incompatible pair")
    for name, layer, axis in [(pair[0], up, 0), (pair[1], down, 1)]:
        params = ["weight"] + (["bias"] if axis == 0 and layer.bias is not None else [])
        for param in params:
            tensor = Surgery(result)._resolve(name + "." + param)
            shape = list(tensor.shape)
            shape[axis] = count
            value = torch.cat([tensor.detach(), tensor.new_zeros(shape)], axis)
            setattr(layer, param, nn.Parameter(value, requires_grad=tensor.requires_grad))
    up.out_features = down.in_features = n + count
    return result


@torch.no_grad()
def cut_sweep(model, targets, measure, *, order=1, budget=64):
    """Compare a fixed scalar or structured readout with small groups of output columns silenced."""
    from math import comb
    from copy import deepcopy

    pairs = list(targets)
    _require(
        len(set(pairs)) == len(pairs) and 1 <= order <= len(pairs),
        "need unique target pairs and valid order",
    )
    _require(
        1 + sum(comb(len(pairs), j) for j in range(1, order + 1)) <= budget,
        "sweep exceeds budget",
    )
    for name, i in pairs:
        _ids([i], _linear(model, name).in_features)
    rows = [dict(removed=[], outcome=deepcopy(measure(model)))]
    for n in range(1, order + 1):
        for sample in combinations(pairs, n):
            plan = Surgery(model)
            for name in dict.fromkeys(key for key, _ in sample):
                idx = [i for key, i in sample if key == name]
                down = _linear(model, name)
                plan.stage(
                    name + ".weight",
                    1,
                    idx,
                    down.weight.new_zeros(down.out_features, len(idx)),
                )
            with plan.trial():
                rows.append(dict(removed=list(sample), outcome=deepcopy(measure(model))))
    return rows
