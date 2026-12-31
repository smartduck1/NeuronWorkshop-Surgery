"""Test both directions of a hidden-state change with replay, self-copy and readback controls.

A probe is a callable. Given a dictionary of named replacements it returns a scalar
score and a dictionary of the actual post-intervention arrays. Use independent
probes for two checkpoints, two inputs or both. Pick one score definition and
semantically aligned sites before the experiment. Layer scores need not be additive.
"""

from __future__ import annotations

import numpy as np
from .common import require, name_ok, as_int, number
from .paths import _array, _copy, _check, _torch


def _close(x, y, tol):
    if _torch(x) != _torch(y) or x.shape != y.shape:
        return False
    a, b = _array(x), _array(y)
    return np.allclose(a, b, atol=tol, rtol=0.0) if tol else np.array_equal(a, b)


def _probe(run, injected, spec, tol):
    score, values = run({k: _copy(x) for k, x in injected.items()})
    if isinstance(score, np.number):
        score = score.item()
    score = number(score, "probe score")
    require(isinstance(values, dict) and values, "Probe must return named observations")
    require(spec is None or set(values) == set(spec), "Observed sites changed")
    states = {name_ok(k): _copy(_check(v)) for k, v in values.items()}
    for k, v in injected.items():
        require(
            k in states and _close(v, states[k], tol),
            "Intervention did not read back at " + k,
        )
    if spec is not None:
        for k, v in states.items():
            require(
                v.shape == spec[k].shape and _torch(v) == _torch(spec[k]),
                "Unaligned site " + k,
            )
    return score, states


def scan(
    reference,
    trial,
    *,
    sites=None,
    groups=None,
    repeats=2,
    tolerance=0.0,
    min_gap=1.0e-6,
    reverse=True,
):
    """Replace each selected activation separately or in groups, then measure the score.

    All runs must be deterministic within tolerance. With reverse=True, supply both
    the reference activation to the trial and the trial activation to the reference.
    Negative effects and overshoot are retained. An indistinguishable baseline gives
    a null restoration ratio. Scores measure intervention effects on these inputs only.
    """
    n = as_int(repeats, "repetitions", 2, 128)
    tol = number(tolerance, "absolute tolerance")
    gap_floor = number(min_gap, "minimum score gap")
    require(min(gap_floor, tol) >= 0 and type(reverse) is bool, "Invalid scan controls")
    calls = 0

    def paired(run, inject, spec=None, own=None):
        nonlocal calls
        first = None
        for _ in range(n):
            score, states = _probe(run, inject, spec, tol)
            calls += 1
            for comparison in (first, own):
                if comparison is None:
                    continue
                expected, base = comparison
                require(
                    abs(score - expected) <= tol
                    and set(states) == set(base)
                    and all(_close(x, base[k], tol) for k, x in states.items()),
                    "Self-copy changed the outcome"
                    if own is comparison
                    else "Unstable repeated probe",
                )
            if first is None:
                first = (score, states)
        return first

    ref, clean = paired(reference, {})
    bad, changed = paired(trial, {}, clean)
    selected = list(clean) if sites is None else sites
    require(
        isinstance(selected, (list, tuple))
        and len(set(selected)) == len(selected)
        and set(selected) <= set(clean),
        "Invalid intervention sites",
    )
    if groups is None:
        groups = {}
    require(
        type(groups) is dict and not set(groups) & set(selected),
        "Use distinct intervention names",
    )
    requests = {k: [k] for k in selected}
    for name, keys in groups.items():
        require(
            type(keys) in (list, tuple)
            and keys
            and len(set(keys)) == len(keys)
            and set(keys) <= set(clean),
            "Unknown or repeated site in intervention group",
        )
        requests[name_ok(name)] = list(keys)
    require(requests, "Choose at least one site or group")
    gap = number(ref - bad)
    meaningful = abs(gap) > max(gap_floor, 2 * tol)

    def ratio(delta):
        return number(delta / gap) if meaningful else None

    rows = []

    def pick(src, keys):
        return {k: src[k] for k in keys}

    for label, keys in requests.items():
        paired(trial, pick(changed, keys), changed, (bad, changed))
        patched = paired(trial, pick(clean, keys), changed)[0]
        change = number(patched - bad)
        back = opposite = None
        if reverse:
            paired(reference, pick(clean, keys), clean, (ref, clean))
            back = paired(reference, pick(changed, keys), clean)[0]
            opposite = number(ref - back)
        rows.append(
            dict(
                name=label,
                sites=keys,
                patched=patched,
                effect=change,
                restoration=ratio(change),
                reverse_score=back,
                reverse_effect=opposite,
                reverse_restoration=ratio(opposite) if reverse else None,
                changed=any(not _close(clean[k], changed[k], tol) for k in keys),
                self_copy=True,
            )
        )
    return dict(
        reference=ref,
        trial=bad,
        gap=gap,
        ratio_defined=meaningful,
        reverse=reverse,
        repeats=n,
        calls=calls,
        tolerance=tol,
        min_gap=gap_floor,
        observations=list(clean),
        effects=rows,
    )


def graph_probe(session, sites, score, *, points=(), links=(), verify=True):
    """Wrap a SignalGraph session. Score receives the replay Trial object."""
    tags = tuple(sites)
    require(tags and len(tags) == len(set(tags)), "Choose distinct graph sites")
    points, links = tuple(points), tuple(links)

    def probe(patches):
        result = session.replay(points, links=links, inject=patches, verify=verify)
        value = score(result)
        if _torch(value):
            require(value.numel() == 1, "Score must be a scalar")
            value = value.item()
        return value, {k: result.result(k) for k in tags}

    return probe


def torch_probe(model, modules, forward, score, *, index=None):
    """Observe chosen PyTorch layers, including non-language networks.

    modules maps site names to modules or their dotted paths. forward(model) runs
    one forward pass. score(output) returns one scalar. Pass a common index or a
    per-site map to intervene on selected positions only. A layer returning a
    tuple is read from its first entry. Use a dedicated model with no concurrent
    callers when using temporary hooks.
    """
    from contextlib import ExitStack
    import torch

    require(
        isinstance(model, torch.nn.Module) and isinstance(modules, dict) and modules,
        "Supply a PyTorch module and a map of observation sites",
    )
    selected = {
        name_ok(k): model.get_submodule(v) if isinstance(v, str) else v
        for k, v in modules.items()
    }
    known = set(model.modules())
    require(
        len(selected) == len(set(selected.values()))
        and set(selected.values()) <= known,
        "Choose distinct layers from the supplied model",
    )
    by_name = isinstance(index, dict)
    require(not by_name or set(index) <= set(selected), "Unknown position selection")

    def probe(patches):
        require(set(patches) <= set(selected), "Unknown patch site")
        obs = {}

        def hook(k):
            cut = index.get(k) if by_name else index

            def apply(m, inputs, out):
                require(
                    k not in obs,
                    "A selected module ran more than once. Unroll repeated calls.",
                )
                sequence = isinstance(out, (list, tuple))
                x = out[0] if sequence else out
                require(
                    isinstance(x, torch.Tensor),
                    "Expected the first layer output to be a tensor",
                )
                if k in patches:
                    y = x.clone()
                    v = patches[k]
                    target = y if cut is None else y[cut]
                    if isinstance(v, np.ndarray):
                        v = torch.as_tensor(v.copy())
                    require(
                        isinstance(v, torch.Tensor) and v.shape == target.shape,
                        "Patch shape differs",
                    )
                    if cut is None:
                        y.copy_(v)
                    else:
                        y[cut] = v.to(device=y.device, dtype=y.dtype)
                    if type(out) is tuple:
                        out = (y, *out[1:])
                    elif type(out) is list:
                        out = [y, *out[1:]]
                    elif isinstance(out, tuple) and hasattr(out, "_fields"):
                        out = type(out)(y, *out[1:])
                    elif sequence:
                        raise ValueError("Unsupported sequence type for patching")
                    else:
                        out = y
                    x = y
                obs[k] = (x if cut is None else x[cut]).detach().clone()
                return out

            return apply

        with ExitStack() as stack, torch.no_grad():
            flags = [(module, module.training) for module in model.modules()]
            try:
                model.eval()
                for k, mod in selected.items():
                    stack.callback(mod.register_forward_hook(hook(k)).remove)
                response = forward(model)
                require(set(obs) == set(selected), "Some selected modules did not run")
                value = score(response)
                if isinstance(value, torch.Tensor):
                    require(value.numel() == 1, "Score must be a scalar")
                    value = value.item()
                return value, {name: obs[name] for name in selected}
            finally:
                for module, state in flags:
                    module.training = state

    return probe


def dense_probe(view, runner, sample, score):
    """Bind native dense weights to a score function over a one-row batch. Sites follow trace names."""
    from .edits import numeric

    weights = runner._weights(view)
    x = numeric([sample], np.float64)
    require(x.ndim == 2, "Supply one input vector")

    def run(patches):
        y, pairs = runner._steps(weights, x, trace=True, patches=patches)
        obs = dict(pairs)
        require(set(patches) <= set(obs), "Unknown dense layer")
        return score(y.copy()), obs

    return run


def onnx_probe(path, runner, sample, score):
    """Expose and replace named intermediate values on temporary copies of a local ONNX graph.

    Graphs must fit the ONNX in-memory representation. The final score uses one
    original graph output. Replacing an intermediate leaves parallel branches
    using their actual values, including any residual paths. Input, output and
    nested control-flow graph rewrites are intentionally excluded.
    """
    from .common import optional

    onnx = optional("onnx", "onnx")
    ort = optional("onnxruntime", "onnx")
    require(runner.layers, "Select intermediate tensor names in the ONNX runtime")
    source = runner._observed(path)
    require(isinstance(source, bytes), "Choose at least one internal ONNX value")
    graph = onnx.load_model_from_string(source).graph
    require(
        not any(
            at.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
            for node in graph.node
            for at in node.attribute
        ),
        "Nested ONNX graphs require an explicit probe",
    )
    known = {s.name: s for s in graph.output}
    target = runner.output if runner.output is not None else graph.output[0].name
    consumed = {v for node in graph.node for v in node.input if v}
    produced = {v for node in graph.node for v in node.output if v}
    require(
        target in known
        and target not in runner.layers
        and set(runner.layers) <= consumed & produced,
        "Choose internal values consumed by other nodes and a separate output",
    )
    existing = consumed | produced | {v.name for v in graph.input}
    names = {k: "__workshop_raw_" + str(i) for i, k in enumerate(runner.layers)}
    require(
        not existing.intersection(names.values()), "Internal ONNX trace name collision"
    )
    provider = runner.provider
    require(provider in ort.get_available_providers(), "Unavailable ONNX provider")

    def materialize(payload):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(payload, options, providers=[provider])
        require(
            session.get_providers()[0] == provider,
            "Selected ONNX provider could not run",
        )
        return session

    base = materialize(source)
    feed = runner._feed(base.get_inputs(), [dict(input=sample)])
    output = [target, *runner.layers]
    base_values = dict(zip(output, base.run(output, feed), strict=True))
    last = (None, None)

    def run(patches):
        nonlocal last
        require(set(patches) <= set(names), "Unknown ONNX intervention")
        mask = frozenset(patches)
        inputs = dict(feed)
        if not mask:
            session = base
        else:
            for key, arr in patches.items():
                require(
                    isinstance(arr, np.ndarray)
                    and arr.dtype == base_values[key].dtype
                    and arr.shape == base_values[key].shape,
                    "ONNX activation type or shape mismatch",
                )
                inputs[key] = arr
            if mask != last[0]:
                last = (None, None)
                doc = onnx.load_model_from_string(source)
                for key in sorted(mask):
                    doc.graph.input.append(known[key])
                for node in doc.graph.node:
                    for i, value in enumerate(node.output):
                        if value in mask:
                            node.output[i] = names[value]
                # The original output value names now refer to the new graph inputs.
                # Check actual post-replacement values as well as the final score.
                last = (mask, materialize(doc.SerializeToString()))
            session = last[1]
        observed = dict(zip(output, session.run(output, inputs), strict=True))
        return score(observed.pop(target)), observed

    return run


def compare_sites(project, revision, runtime, plan, *, against="base", scratch=None):
    """Test matched interventions across two stored revisions and report signed effects.

    A class probe needs input, good and bad (output indices). A text probe takes
    prompt input and two continuations or ID sequences. Optional trial_input
    changes the stimulus. Use the same input to isolate a weight change.
    This diagnostic cannot be used as behavioral promotion evidence.
    """
    from .common import keys, digest
    from .runners import runner_from_config
    from .resident import Resident, checkout
    from contextlib import ExitStack

    keys(
        plan,
        ["input", "good", "bad"],
        [
            "trial_input",
            "sites",
            "groups",
            "repeats",
            "tolerance",
            "min_gap",
            "reverse",
            "positions",
            "backbone",
            "separate",
        ],
        label="causal plan",
    )
    good, bad = plan["good"], plan["bad"]
    a, b = plan["input"], plan.get("trial_input", plan["input"])
    options = {
        k: plan[k]
        for k in ("sites", "groups", "repeats", "tolerance", "min_gap", "reverse")
        if k in plan
    }
    runner = runner_from_config(runtime, trusted=project.trusted)
    kind = runtime["type"]
    require(
        kind in ("dense", "onnx", "openvino", "transformers"),
        "Use dense, ONNX, OpenVINO or a local causal transformer",
    )
    text = {k: plan[k] for k in ("backbone", "positions", "separate") if k in plan}
    if kind != "transformers":
        require(not text, "Backbone, positions and separate apply only to text probes")
        as_int(good, "good class")
        as_int(bad, "bad class")
        require(good != bad, "Choose two different output classes")

    def margin(logits):
        require(
            logits.ndim == 2
            and logits.shape[0] == 1
            and max(good, bad) < logits.shape[1],
            "Expected a one-row score matrix with both requested classes",
        )
        return number(float(logits[0, good])) - number(float(logits[0, bad]))

    project.verify(against)
    project.verify(revision)
    with ExitStack() as stack:
        if kind == "dense":
            live = Resident(project)

            def build(rev, x):
                return dense_probe(live.view(rev), runner, x, margin)

            data = scan(build(against, a), build(revision, b), **options)
            data["readout"] = data["observations"][-1]
        else:
            file1 = stack.enter_context(checkout(project, against, scratch=scratch))
            file2 = (
                stack.enter_context(checkout(project, revision, scratch=scratch))
                if revision != against
                else file1
            )
            if kind in ("onnx", "openvino"):
                test = onnx_probe
                if kind == "openvino":
                    from .openvino_io import intervention
                    test = intervention
                data = scan(
                    test(file1, runner, a, margin),
                    test(file2, runner, b, margin),
                    **options,
                )
            else:
                from .text_model import checkpoint
                from wsp_tools.wsp_circuit_tracer import causal_patch_scan

                require(
                    not runtime.get("layers"),
                    "Select numbered sites or a backbone in the intervention plan",
                )
                require(type(a) is str and type(b) is str, "Supply text prompts")
                require(
                    type(text.get("separate", False)) is bool,
                    "separate must be a boolean",
                )
                if "backbone" in text:
                    keys(
                        text["backbone"],
                        [],
                        ["layers", "head", "norm"],
                        label="backbone",
                    )
                net, tok = checkpoint(file1, runtime.get("device", "cpu"))
                require(
                    not net.config.is_encoder_decoder,
                    "Use torch_probe with an explicit decoder forward pass",
                )
                peer = (
                    checkpoint(file2, runtime.get("device", "cpu"))[0]
                    if file2 != file1
                    else net
                )
                result = causal_patch_scan(
                    net,
                    tok,
                    a,
                    b,
                    good,
                    bad,
                    verbose=False,
                    comparison=peer,
                    **text,
                    **options,
                )
                data = result["controls"]
                data["fork"] = {
                    k: result[k]
                    for k in ("good_id", "bad_id", "prefix", "offset", "positions")
                }
    project.verify_base()
    result = dict(
        type="workshop.intervention.v1",
        base=project.base_id,
        revision=revision,
        against=against,
        runtime=digest(runtime),
        plan=digest(plan),
        same_input=digest(a) == digest(b),
        probe=kind,
        **data,
    )
    return dict(result, id=digest(result))
