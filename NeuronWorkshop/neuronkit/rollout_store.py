"""Keep raw greedy paths locally and reuse them across editing sessions.

Captured activations and original token IDs may be sensitive. The caller
supplies a trusted reference to all upstream state, including how inputs
were formed and any cache. The store checks bytes and the live readout.
Neither a digest nor the store can prove the caller described the run.
"""

from __future__ import annotations
from hashlib import sha256
import torch
from safetensors.torch import load, save
from .branches import Rollout, _pick
from .readout import fingerprint
from .object_store import Objects, canonical, require, token
from .systems import finite


def identity(inputs, *, model, tokenizer, settings):
    """Bind a nonempty named tensor map and JSON parameters to upstream identities."""
    require(
        isinstance(inputs, dict)
        and inputs
        and all(
            type(k) is str
            and k
            and isinstance(t, torch.Tensor)
            and t.numel() > 0
            and t.layout == torch.strided
            and not t.is_meta
            for k, t in inputs.items()
        )
        and all(type(s) is str and s.strip() for s in (model, tokenizer))
        and type(settings) is dict
        and settings,
        "supply inputs, model, tokenizer and generation parameters",
    )

    def check(node):
        if type(node) is dict:
            require(all(type(k) is str for k in node), "use JSON string keys")
            for value in node.values():
                check(value)
        elif type(node) is list:
            for value in node:
                check(value)
        else:
            require(node is None or type(node) in (bool, float, int, str), "use JSON data")

    check(settings)
    binding = dict(
        data={k: fingerprint(t) for k, t in inputs.items()},
        model=model,
        tokenizer=tokenizer,
        settings=settings,
    )
    return sha256(canonical(binding)).hexdigest()


def _check(data, stops, vocab=None):
    fields = {
        "actual",
        "index",
        "predicted",
        "rows",
        "stopset",
        "fixed",
        "observed",
        "hidden",
        "weight",
        "finite",
        "valid",
    }
    require(
        isinstance(data, dict)
        and fields <= set(data)
        and set(data) - fields in (set(), {"bias"}, {"scale"}),
        "incomplete trajectory",
    )
    t = data
    h = t["hidden"]
    require(
        h.ndim == 3
        and h.numel() > 0
        and h.dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)
        and finite(h),
        "malformed hidden states",
    )
    n, b, d = h.shape

    def layout(k, shape, dtype):
        x = t[k]
        require(
            isinstance(x, torch.Tensor)
            and x.shape == shape
            and x.dtype == dtype
            and x.device == h.device
            and (not x.is_floating_point() or finite(x)),
            f"invalid trajectory field {k}",
        )

    rows = t["rows"]
    m = len(rows)
    layout("rows", (m,), torch.long)
    require(
        type(stops) is tuple
        and stops
        and all(type(i) is int and i >= 0 for i in stops)
        and len(set(stops)) == len(stops)
        and m > 0
        and rows[0] >= 0
        and (rows[1:] > rows[:-1]).all(),
        "invalid rows or stops",
    )
    layout("stopset", (len(stops),), torch.long)
    require(t["stopset"].tolist() == list(stops), "changed stop tokens")
    layout("weight", (m, d), h.dtype)
    if "bias" in t:
        layout("bias", (m,), h.dtype)
    if "scale" in t:
        layout("scale", (m,), torch.float32)
    dtype = t["observed"].dtype
    require(dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16), "bad scores")
    layout("observed", (n, b, m), dtype)
    layout("fixed", (n, b), dtype)
    for k in ("actual", "index", "predicted"):
        layout(k, (n, b), torch.long)
        require(t[k].min() >= 0 and (vocab is None or t[k].max() < vocab), "out-of-range token ID")
    if vocab is not None:
        require(rows[-1] < vocab and max(stops) < vocab, "vocabulary mismatch")
    for k in ("finite", "valid"):
        layout(k, (n, b), torch.bool)
    ended = torch.isin(t["actual"], t["stopset"])
    mask = ended.cumsum(0) == ended.long()
    winner = _pick(t["observed"], t["fixed"], t["index"], rows)
    require(
        t["finite"].all()
        and torch.equal(mask, t["valid"])
        and not torch.isin(t["index"], rows).any()
        and torch.equal(winner, t["predicted"])
        and torch.equal(winner[mask], t["actual"][mask]),
        "bad winner, padding or greedy output",
    )


@torch.no_grad()
def store(tape, directory, *, binding, max_bytes=512 * 1024**2):
    """Publish a snapshot in a fresh directory. Save the returned receipt separately."""
    token(binding)
    require(
        isinstance(tape, Rollout)
        and type(tape.group) is int
        and 0 <= tape.group <= 8192
        and type(max_bytes) is int
        and max_bytes >= 256,
        "bad rollout settings",
    )
    tape._check()
    token(tape.source)
    require(
        sum(t.numel() * t.element_size() for t in tape.data.values()) < max_bytes,
        "trajectory exceeds byte limit",
    )
    _check(tape.data, tape.stops)
    payload = save({k: v.detach().contiguous().cpu() for k, v in tape.data.items()})
    require(len(payload) <= max_bytes, "serialized trajectory exceeds byte limit")
    db = Objects(directory, create=True, limit=max_bytes)
    with db.exclusive():
        entry = dict(
            kind="greedy-1",
            data=db.write(payload),
            binding=binding,
            source=tape.source,
            group=tape.group,
            stops=list(tape.stops),
            torch=str(torch.__version__),
            device=str(tape.weight.device),
        )
        key = db.save(entry)
        db.publish(key, None)
        require(db.head() == key, "failed to publish")
    return key


@torch.inference_mode(False)
@torch.no_grad()
def restore(layer, directory, *, receipt, binding, token_scale=False, max_bytes=512 * 1024**2):
    """Verify recorded data, exact readout weights and caller's input binding.

    The restored tensors follow the live layer device. Always inspect a
    fresh calibration, especially after software, kernel or device changes.
    """
    token(binding)
    db = Objects(directory, limit=max_bytes)
    require(db.head() == token(receipt), "snapshot pointer changed")
    meta = db.record(receipt)
    require(
        meta.get("kind") == "greedy-1"
        and meta.get("binding") == binding
        and type(meta.get("group")) is int
        and 0 <= meta["group"] <= 8192
        and type(meta.get("stops")) is list,
        "wrong record, inputs or protocol",
    )
    require(isinstance(layer, torch.nn.Linear), "need the original readout")
    data = load(db.read(token(meta["data"])))
    stops = tuple(meta["stops"])
    _check(data, stops, layer.out_features)
    device = layer.weight.device
    q = Rollout(
        {k: v.to(device) for k, v in data.items()}, stops, token(meta["source"]), meta["group"]
    )
    q.verify(layer, token_scale=token_scale)
    rows = q.rows
    require(
        torch.equal(q.weight, layer.weight[rows])
        and ("scale" in data) == token_scale
        and ("bias" in data) == (layer.bias is not None),
        "trajectory is for another readout",
    )
    if "scale" in data:
        v = layer.logit_scale.detach().float() * layer.logit_scale_factor
        require(torch.equal(q.data["scale"], v[rows]), "changed scale")
    if "bias" in data:
        require(torch.equal(q.data["bias"], layer.bias[rows]), "changed bias")
    return q
