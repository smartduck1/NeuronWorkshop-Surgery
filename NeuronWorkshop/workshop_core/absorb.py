"""Read a static PEFT checkpoint as auditable Workshop operations.

The source checkpoint stays separate. Dynamic routing, unknown factors, missing
companions, ambiguous assignment and unsupported graph changes stop the plan.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import numpy as np

from .common import as_int, hashfile, inside, keys, loads, name_ok, number, require
from .fold import validate
from .formats import open_model

_NAMES = {
    "LORA": {
        "lora_A.weight": "A",
        "lora_B.weight": "B",
        "lora_magnitude_vector": "magnitude",
        "lora_embedding_A": "embedding_A",
        "lora_embedding_B": "embedding_B",
        "lora_B.bias": "offset",
        "lora_A.default.weight": "A",
        "lora_B.default.weight": "B",
        "lora_magnitude_vector.default.weight": "magnitude",
        "lora_embedding_A.default": "embedding_A",
        "lora_embedding_B.default": "embedding_B",
        "lora_B.default.bias": "offset",
    },
    "IA3": {"ia3_l": "gain", "ia3_l.default": "gain"},
}
for _model, _prefix in (("LOHA", "hada"), ("LOKR", "lokr")):
    _NAMES[_model] = {}
    for _index, _tag in (("1", "first"), ("2", "second")):
        for _end in ("_a", "_b") if _model == "LOHA" else ("", "_a", "_b"):
            _NAMES[_model][_prefix + "_w" + _index + _end] = _tag + _end
        if _model == "LOHA" or _tag == "second":
            _NAMES[_model][_prefix + "_t" + _index] = _tag + "_t"


def _literal(values, key, *, empty=True):
    if values is None and empty:
        return set()
    require(
        type(values) is list
        and (empty or values)
        and all(type(v) is str and re.fullmatch("[A-Za-z0-9_.-]+", v) for v in values),
        "Use a list of literal suffixes for " + key,
    )
    require(len(set(values)) == len(values), "Duplicate " + key)
    return set(values)


def _config(config):
    require(
        type(config) is dict
        and type(config.get("peft_type")) is str
        and config["peft_type"] in _NAMES,
        "Expected a static PEFT LoRA, IA3, LoHa or LoKr checkpoint",
    )
    family = config["peft_type"]
    for field in (
        "layer_replication",
        "alora_invocation_tokens",
        "target_parameters",
        "trainable_token_indices",
        "use_qalora",
        "use_bdlora",
        "use_boft",
        "use_mora",
        "megatron_config",
        "arrow_config",
        "lora_ga_config",
        "use_alora",
        "ensure_weight_tying",
        "use_bora",
        "use_rslora" if family != "LORA" else "corda_config",
    ):
        require(
            not config.get(field),
            "Unsafe to flatten " + field + " in an ordinary weight checkpoint",
        )
    for field in ("use_dora", "lora_bias", "use_rslora", "fan_in_fan_out"):
        require(type(config.get(field, False)) is bool, "Invalid flag " + field)
    for field in ("rank_pattern", "alpha_pattern"):
        require(type(config.get(field, {})) is dict, "Invalid " + field)
    require(
        config.get("bias", "none") in ("none", "all", "lora_only"),
        "Unsupported bias policy",
    )
    if family == "LORA":
        init = config.get("init_lora_weights", True)
        require(
            type(init) is bool or init in ("gaussian", "eva"),
            "Use an ordinary or converted LoRA with an unchanged base",
        )
        require(
            not (config.get("use_dora") and config.get("lora_bias")),
            "A DoRA output shift needs a specialized merge",
        )
    else:
        require(
            not config.get("lora_bias")
            and not config.get("use_dora")
            and config.get("bias", "none") == "none",
            "Unsupported family-specific options",
        )
    if family != "IA3":
        as_int(config.get("r"), "rank", 1)
        number(
            config.get("lora_alpha" if family == "LORA" else "alpha"), "adapter alpha"
        )
    return family


def _split(model, config, family):
    modules = {}
    ordinary = []
    heads = _literal(config.get("modules_to_save"), "saved modules")
    saved = set()
    for key in sorted(model.slots):
        for tail, param in _NAMES[family].items():
            if key.endswith("." + tail):
                name = name_ok(key[: -len(tail) - 1])
                group = modules.setdefault(name, {})
                require(
                    param not in group, "Conflicting adapter parameters for " + name
                )
                group[param] = key
                break
        else:
            ordinary.append(key)
    active = set(modules)
    require(active, "No adapter weights found")
    for key in ordinary:
        name, sep, kind = key.rpartition(".")
        require(sep and kind in ("weight", "bias"), "Unsupported adapter tensor " + key)
        name = name_ok(name.removesuffix(".base_layer"))
        if name not in active:
            name = name.removesuffix(".modules_to_save.default")
        matches = {v for v in heads if name == v or name.endswith("." + v)}
        require(len(matches) <= 1, "Ambiguous saved module " + name)
        if matches:
            saved.update(matches)
            require(
                name not in active,
                "Cannot infer precedence of replacement and residual on " + name,
            )
        else:
            policy = config.get("bias", "none")
            require(
                kind == "bias"
                and (policy == "all" or policy == "lora_only" and name in active),
                "Unexpected full tensor " + key,
            )
        group = modules.setdefault(name, {})
        require(kind not in group, "Duplicate replacement for " + name)
        group[kind] = key
    require(heads == saved, "Missing declared saved module")
    for name, group in modules.items():
        if any(name == v or name.endswith("." + v) for v in heads):
            require("weight" in group, "Saved module is missing its weight " + name)
    return modules, active


def _infer(base, name, endings):
    variants = {
        name,
        name.removeprefix("base_model.model."),
        name.removeprefix("base_model."),
    }
    candidates = {v + suffix for v in variants for suffix in endings}
    found = {k for k in candidates if k in base.slots}
    require(len(found) == 1, "Set an explicit target for " + name)
    return found.pop()


def _resolve(base, name, params, targets, flip):
    only_bias = set(params) == {"bias"}
    override = {}
    if targets is not None:
        value = targets[name]
        if isinstance(value, str):
            override = {"target": value}
        else:
            keys(value, ["target"], ["transpose", "bias"])
            override = value
    if only_bias:
        require(not set(override) - {"target"}, "Specify just the bias tensor")
        return None, override.get("target") or _infer(base, name, (".bias",)), False
    dest = (
        name_ok(override["target"])
        if override
        else _infer(base, name, (".weight", ".qweight", ""))
    )
    slot = base.slot(dest)
    flip = override.get(
        "transpose", bool(flip) ^ bool(getattr(slot, "input_first", False))
    )
    require(type(flip) is bool, "Invalid transpose option")
    inferred = (
        dest.rsplit(".", 1)[0] + ".bias"
        if dest.endswith((".weight", ".qweight"))
        else ("bias" if dest in ("weight", "qweight") else dest + ".bias")
    )
    bias = override.get("bias", inferred if inferred in base.slots else None)
    if "bias" in override:
        require(bias is not None, "Provide the name of the bias")
        base.slot(name_ok(bias))
    return dest, bias, flip


def _scale(config, name, family, used_rank, used_alpha):
    from .adapters import _pattern

    rank = as_int(
        _pattern(config.get("rank_pattern", {}), name, config["r"], used_rank),
        "configured rank",
        1,
    )
    key = "lora_alpha" if family == "LORA" else "alpha"
    alpha = number(
        _pattern(config.get("alpha_pattern", {}), name, config[key], used_alpha),
        "alpha",
    )
    return rank, alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)


def _group_rank(model, params, rank):
    for group in ("first", "second"):
        if group in params:
            continue
        b = group + "_b"
        require(
            b in params and model.slot(params[b]).shape[:1] == (rank,),
            "Internal factor rank disagrees with configuration",
        )
        if group + "_t" in params:
            require(
                model.slot(params[group + "_t"]).shape[:2] == (rank, rank),
                "Bad spatial rank",
            )


def _plan(base, model, config, source, *, strength, targets):
    from .adapters import _metadata

    require(
        "wsp_scales" not in _metadata(model.path), "Adapter supplies conflicting scales"
    )
    family = _config(config)
    modules, active = _split(model, config, family)
    feed = (
        _literal(config.get("feedforward_modules"), "IA3 input modules")
        if family == "IA3"
        else set()
    )
    if targets is not None:
        require(
            type(targets) is dict and set(targets) == set(modules),
            "Map every source module exactly once",
        )
    report = []
    edits = []
    dests = set()
    used_rank, used_alpha, used_feed = set(), set(), set()
    for name, fields in sorted(modules.items()):
        embedding = "embedding_A" in fields or "embedding_B" in fields
        dest, bias, flip = _resolve(
            base,
            name,
            fields,
            targets,
            embedding or (name in active and config.get("fan_in_fan_out", False)),
        )
        rank = scale = None
        if name in active and family != "IA3":
            rank, scale = _scale(config, name, family, used_rank, used_alpha)

        def add(
            target, rule, parts, *, transpose=False, mul=None, name=name, rank=rank
        ):
            require(target is not None, "Missing companion bias for " + name)
            slot = base.slot(name_ok(target))
            require(slot.editable, "Target is not editable " + target)
            require(target not in dests, "Overlapping adapter targets " + target)
            dests.add(target)
            validate(
                slot.shape,
                rule,
                {k: model.slot(v).shape for k, v in parts.items()},
                transpose=transpose,
            )
            params = {
                k: dict(
                    file="adapter_model.safetensors", key=v, sha256=source["factors"]
                )
                for k, v in parts.items()
            }
            op = dict(
                op="fold",
                target=target,
                rule=rule,
                params=params,
                strength=strength,
                transpose=transpose,
                label=family + " " + rule,
            )
            if mul is not None:
                op["scale"] = mul
            edits.append(op)
            report.append(
                dict(
                    source=name,
                    target=target,
                    rank=rank,
                    scale=mul,
                    transpose=transpose,
                    rule=rule,
                    shape=list(slot.shape),
                    factors=parts,
                    strength=strength,
                )
            )

        p = dict(fields)
        w, b, offset = p.pop("weight", None), p.pop("bias", None), p.pop("offset", None)
        if name in active:
            if family == "IA3":
                matches = {k for k in feed if name == k or name.endswith("." + k)}
                require(len(matches) <= 1, "Ambiguous IA3 input module")
                used_feed.update(matches)
                require(set(p) == {"gain"}, "Expected a single IA3 vector")
                size = model.slot(p["gain"]).shape
                expected = base.slot(dest).shape
                if flip:
                    expected = expected[::-1]
                axis = int(bool(matches))
                require(
                    len(expected) >= 2 and len(size) == len(expected),
                    "Unsupported IA3 projection",
                )
                # PEFT keeps convolutional gains as [1,channels,1,...] in either direction.
                vector_axis = 1 if len(size) > 2 else axis
                require(
                    size
                    == tuple(
                        expected[axis] if i == vector_axis else 1
                        for i in range(len(size))
                    ),
                    "IA3 channel layout disagrees with the feedforward list",
                )
                add(dest, "gain_input" if matches else "gain_output", p, transpose=flip)
                if not matches and bias is not None:
                    add(bias, "gain_output", p)
            else:
                if family == "LORA":
                    if embedding:
                        require(
                            "A" not in p
                            and "B" not in p
                            and "embedding_A" in p
                            and "embedding_B" in p,
                            "Incomplete or mixed embedding factors",
                        )
                        p["A"], p["B"] = p.pop("embedding_A"), p.pop("embedding_B")
                    require(
                        "A" in p and model.slot(p["A"]).shape[:1] == (rank,),
                        "Incorrect adapter rank for " + name,
                    )
                    add(
                        dest,
                        "dora" if config.get("use_dora") else "low_rank",
                        p,
                        transpose=flip,
                        mul=scale,
                    )
                    require(
                        bool(offset)
                        == (config.get("lora_bias", False) and not embedding),
                        "Adapter bias flags disagree",
                    )
                    if offset:
                        add(bias, "shift", {"value": offset}, mul=scale)
                    if (
                        config.get("bias", "none") != "none"
                        and bias is not None
                        and not embedding
                    ):
                        require(b, "Missing saved bias for " + name)
                else:
                    _group_rank(model, p, rank)
                    add(dest, family.lower(), p, transpose=flip, mul=scale)
        if w:
            add(dest, "replace", {"value": w}, transpose=flip)
            if bias is not None:
                require(b, "Missing saved bias for " + name)
        if b:
            add(bias, "replace", {"value": b})
    require(
        used_rank == set(config.get("rank_pattern", {}))
        and used_alpha == set(config.get("alpha_pattern", {})),
        "Unused PEFT rank or scale pattern",
    )
    require(used_feed == feed, "Unused IA3 feedforward pattern")
    return dict(
        label=family + " " + source["config"] + " " + source["factors"], edits=edits
    ), report


def directory(adapter):
    """Locate the PEFT configuration without resolving unsolicited code or remote paths."""
    path = Path(adapter).absolute()
    if path.is_dir():
        return path
    if (
        path.name == "adapter_model.safetensors"
        and path.with_name("adapter_config.json").exists()
    ):
        return path.parent
    return None


def recipe(base, adapter, *, strength=1.0, targets=None, scale=None):
    """Build a complete name- and digest-bound plan from a PEFT folder, without staging."""
    require(
        scale is None,
        "PEFT declares its own scale. Choose strength to blend the result.",
    )
    strength = number(strength, "strength")
    require(strength != 0, "Choose a nonzero strength")
    folder = directory(adapter)
    require(folder is not None, "Expected a PEFT folder")
    raw = inside(folder, "adapter_config.json").read_bytes()
    path = inside(folder, "adapter_model.safetensors")
    pins = dict(config=hashlib.sha256(raw).hexdigest(), factors=hashfile(path))
    model = open_model(path)
    if isinstance(base, (str, Path)):
        base = open_model(base)
    result, report = _plan(
        base, model, loads(raw), pins, strength=strength, targets=targets
    )
    return result, folder, report


def _identity(project, parent, inputs, op):
    """Recognize exact mathematical identities, never a delta lost to quantization."""
    from .fold import compile_kernel

    target = op["target"]
    slot = project.model.slot(target)
    k = compile_kernel(slot.shape, np.float64, op, inputs)
    if k.rule in ("low_rank", "loha", "lokr"):
        return k.scale == 0 or any(not a.any() for a in k.params.values())
    if k.rule == "shift":
        return k.scale == 0 or not k.params["value"].any()
    if k.rule == "replace":
        w = k.params["value"]
        return np.array_equal(w.T if k.transpose else w, project.read(target, parent))
    if k.rule.startswith("gain_"):
        gain = k.params["gain"].reshape(-1)
        if (gain == 1).all():
            return True
        if len(slot.shape) == 1:
            return not project.read(target, parent)[gain != 1].any()
    return False


def prepare(project, adapter, *, parent="base", **settings):
    """Check every factor and skip only exact identities. Return a plan and a commit-time verifier."""
    from .edits import Inputs

    plan, folder, report = recipe(project.model, adapter, **settings)
    inputs = Inputs(folder)
    family, config_sha, factors_sha = plan["label"].split()
    kept = []
    project.overlay(parent)
    for op, row in zip(plan["edits"], report, strict=True):
        same = _identity(project, parent, inputs, op)
        row["identity"] = same
        if not same:
            kept.append(op)
    plan["edits"] = kept

    def verify(_view):
        require(
            hashfile(inside(folder, "adapter_config.json")) == config_sha
            and hashfile(inside(folder, "adapter_model.safetensors")) == factors_sha,
            "Adapter changed during preparation",
        )
        return True

    verify(None)
    info = dict(
        targets=report,
        parent=parent,
        family=family,
        config_sha256=config_sha,
        factors_sha256=factors_sha,
        changes=len(kept),
        identities=len(report) - len(kept),
    )
    return plan, folder, info, verify
