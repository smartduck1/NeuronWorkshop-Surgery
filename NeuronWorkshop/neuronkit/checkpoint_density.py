"""Read stored channel density and compare two safetensors checkpoints on CPU.

Supports separate gate, up and down tensors with optional per-channel scales.
Pass one file, a list of explicit shards or a directory of safetensors files.
Only recognized gated projections are analyzed. No model code is imported.
This cannot tell how often a unit activates or whether an answer changed.
Use channel_report.Activity and repeat the full task for those questions.
"""

from __future__ import annotations
from pathlib import Path
from contextlib import ExitStack
import torch
from safetensors import safe_open
from .object_store import require, canonical
from .channel_report import audit
from .readout import fingerprint


_KEYS = (
    ("gate_proj.weight", "up_proj.weight", "down_proj.weight"),
    ("gate", "up", "down"),
    ("g", "u", "d"),
)
_SCALES = ("suv_gate", "suv_up")


def _source(item):
    if isinstance(item, (str, Path)):
        path = Path(item)
        paths = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    else:
        require(isinstance(item, (list, tuple)), "supply a safetensors file or explicit shards")
        paths = list(map(Path, item))
    require(
        1 <= len(paths) <= 1024
        and all(p.suffix == ".safetensors" and p.is_file() for p in paths)
        and len({p.resolve() for p in paths}) == len(paths),
        "missing, duplicate or unsupported checkpoint file",
    )
    return tuple(paths)


def _identity(paths):
    return [(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) for st in map(Path.stat, paths)]


def _groups(paths, scope):
    keys = {}
    sites = {}
    for p in paths:
        data = scope.enter_context(safe_open(p, framework="pt", device="cpu"))
        for k in data.keys():
            require(k not in keys, "duplicate key across shards")
            keys[k] = data
            for suffix in _KEYS:
                gate = suffix[0]
                if k != gate and not k.endswith("." + gate):
                    continue
                site = k[: -len(gate)]
                require(site not in sites, "ambiguous projection names at a site")
                sites[site] = suffix
    groups = {}
    for prefix, parts in sites.items():
        scales = ("sg", "su") if parts[0] == "g" else _SCALES
        scale = [prefix + k in keys for k in scales]
        require(all(scale) or not any(scale), "partial scales for " + prefix)
        needed = tuple(prefix + k for k in parts + (scales if all(scale) else ()))
        require(
            all(k in keys for k in needed), "missing gate, up or down projections for " + prefix
        )
        require(
            not any(prefix + k.replace("weight", "bias") in keys for k in parts if "weight" in k),
            "bias needs separate treatment at " + prefix,
        )
        label = prefix[:-1] if prefix else "<root>"
        require(
            label not in groups
            and label
            and all(c.isprintable() for c in label)
            and len(label) <= 1024,
            "ambiguous or unsafe group label",
        )
        groups[label] = needed
    require(groups, "no complete, separately named gated projections")
    return keys, groups


def _shapes(keys, names, limit):
    sizes = [keys[k].get_slice(k).get_shape() for k in names]
    require(
        len(sizes[0]) == 2
        and min(sizes[0]) > 0
        and sizes[1] == sizes[0]
        and len(sizes[2]) == 2
        and sizes[2][0] > 0
        and sizes[2][1] == sizes[0][0]
        and all(shape == [sizes[0][0]] for shape in sizes[3:]),
        "incompatible projection shapes",
    )
    require(sizes[0][0] * 384 + 8192 < limit, "too many hidden channels for memory limit")
    return sizes


def _stats(current, prior, limit):
    proof = audit(current, before=prior, max_bytes=limit)
    out = proof.report()
    k = out["prior"]
    n = out["channels"]
    old = proof.connected[:k]
    after = proof.connected[k:]
    baseline = audit(prior, max_bytes=limit).connected if prior is not None else None

    def selected(mask):
        return torch.where(mask)[0].tolist()

    # Count changes to prior channels separately from pre-existing zeros.
    missing = [] if baseline is None else selected(baseline & ~old)
    recovered = [] if baseline is None else selected(~baseline & old)
    parts = {}
    for i, (name, t) in enumerate(zip(proof.parts, current, strict=True)):
        v = proof.counts[:, i]
        parts[name] = dict(
            elements=t.numel(),
            nonzero=int(v.sum()),
            density=float(v.sum()) / t.numel(),
            least=int(v.min()),
            most=int(v.max()),
            dtype=str(t.dtype).removeprefix("torch."),
        )
    out.update(
        storage=parts,
        prior_known=prior is not None,
        disconnected_prior=missing,
        reconnected_prior=recovered,
        added=n - k if prior is not None else None,
        blocked_added=(torch.where(~after)[0] + k).tolist() if prior is not None else None,
        clean_extension=bool(0 < k < n and proof.retained.all() and after.all()),
        before=fingerprint(*prior) if prior is not None else None,
        after=fingerprint(*current),
    )
    return out


@torch.no_grad()
def inspect_files(source, *, previous=None, sites=None, max_bytes=128 * 1024**2):
    """Audit named sites or the complete discovered set. Returns a JSON record.

    Site names omit the final dot, e.g. model.layers.4.mlp or <root>.
    The optional previous snapshot must have the same set of selected
    names, shapes and dtypes except for growth on the channel axis.
    Pass one checkpoint at a time. Shard names within a set must be unique.
    max_bytes limits per-layer scratch, excluding memory maps and reports.
    """
    require(
        type(max_bytes) is int
        and max_bytes > 8192
        and (
            sites is None
            or isinstance(sites, (tuple, list))
            and len(sites) > 0
            and all(isinstance(k, str) for k in sites)
            and len(set(sites)) == len(sites)
        ),
        "invalid site list or workspace budget",
    )
    paths = _source(source)
    other = _source(previous) if previous is not None else ()
    stamp = _identity(paths + other)
    results = {}
    with ExitStack() as stack:
        keys, groups = _groups(paths, stack)
        if other:
            parents, earlier = _groups(other, stack)
            if sites is None:
                require(
                    set(earlier) == set(groups),
                    "projection set changed, specify the sites to compare",
                )
        selected = sorted(groups if sites is None else sites)
        require(
            set(selected) <= set(groups) and (not other or set(selected) <= set(earlier)),
            "missing requested site",
        )

        def tensors(index, entries):
            _shapes(index, entries, max_bytes)
            a = tuple(index[name].get_tensor(name) for name in entries)
            require(
                all(
                    t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                    for t in a
                ),
                "expected dense floating point projections",
            )
            return a

        for name in selected:
            values = tensors(keys, groups[name])
            original = tensors(parents, earlier[name]) if other else None
            results[name] = _stats(values, original, max_bytes)
            del values, original
    require(stamp == _identity(paths + other), "checkpoint changed during inspection")
    total = sum(r["channels"] for r in results.values())
    connected = sum(r["connected"] for r in results.values())
    return dict(
        coverage="named subset" if sites is not None else "recognized gated sites",
        compared=bool(other),
        selected=len(results),
        discovered=len(groups),
        channels=total,
        connected=connected,
        blocked=total - connected,
        unchanged_prefix=sum(r["same_prefix"] for r in results.values()),
        disconnections=sum(len(r["disconnected_prior"]) for r in results.values()),
        sites=results,
        interpretation="Nonzero stored edges only. Activation and behavior remain unmeasured.",
    )


def run(
    checkpoint,
    *,
    previous=None,
    sites=None,
    output=None,
    require_growth=False,
    max_bytes=128 * 1024**2,
):
    """Print counts and optionally save a new JSON receipt. Never writes checkpoints."""
    require(
        type(require_growth) is bool and (not require_growth or previous is not None),
        "growth check needs a previous checkpoint",
    )
    if output is not None:
        out = Path(output)
        require(
            out.suffix == ".json" and not out.exists() and out.parent.is_dir(),
            "choose a fresh JSON report path",
        )
    q = inspect_files(checkpoint, previous=previous, sites=sites, max_bytes=max_bytes)
    if output is not None:
        from .lesson import _save

        _save(out, canonical(q))
    print(
        "Stored projections only |",
        q["selected"],
        "sites |",
        q["connected"],
        "connected of",
        q["channels"],
        "channels",
    )
    for name, r in q["sites"].items():
        row = [name, "| blocked", len(r["blocked"])]
        if previous is not None:
            row += [
                "| same prefix",
                r["same_prefix"],
                "of",
                r["prior"],
                "| added",
                r["added"],
                "| blocked additions",
                len(r["blocked_added"]),
            ]
        print(*row)
    if require_growth:
        require(
            all(r["clean_extension"] for r in q["sites"].values()),
            "every selected site must preserve its old prefix and add connected rows",
        )
    return q
