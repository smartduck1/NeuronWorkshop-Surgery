"""Direct edits to paired OpenVINO IR XML and BIN files, CPU trials and interventions.

Inspect and edit stored numeric constants with NumPy alone. The optional
OpenVINO dependency is needed only to execute a trusted graph. Interventions
work on in-memory copies. Select the unique friendly names of intermediate ops.
"""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np

from .common import WorkshopError, as_int, digest, name_ok, optional, require, shape_ok
from .edits import numeric
from .model import KINDS, Model, Slot

_BITS = {
    "U1": 1,
    "U2": 2,
    "U3": 3,
    "U4": 4,
    "I4": 4,
    "NF4": 4,
    "F4E2M1": 4,
    "U6": 6,
    "F8E4M3": 8,
    "F8E5M2": 8,
    "F8E8M0": 8,
}
_DTYPE = {
    "BOOLEAN": "BOOL",
    "F8E4M3": "F8_E4M3",
    "F8E5M2": "F8_E5M2",
    "F8E8M0": "F8_E8M0",
}
_XML_LIMIT = 128 << 20


def _integer(value):
    require(
        type(value) is str and re.fullmatch(r"[0-9]{1,19}", value.strip()),
        "Invalid IR dimension or range",
    )
    return as_int(int(value), "IR dimension or range", maximum=(1 << 63) - 1)


def _tree(path):
    require(
        path.stat().st_size <= _XML_LIMIT, "IR XML exceeds the 128 MiB metadata limit"
    )
    with path.open("rb") as f:
        data = f.read(_XML_LIMIT + 1)
    require(
        len(data) <= _XML_LIMIT
        and b"\x00" not in data
        and not re.search(rb"<!\s*(DOCTYPE|ENTITY)", data, re.I),
        "IR must be UTF-8 XML without declarations of document types or entities",
    )
    try:
        decoded = data.decode("utf-8-sig")
        if decoded.startswith("<?xml "):
            encoding = re.search(
                r"(?i)encoding\s*=\s*[\"']([^\"']+)", decoded.partition("?>")[0]
            )
            require(
                not encoding or encoding[1].lower() in ("utf-8", "utf8", "us-ascii"),
                "Use UTF-8 for the IR",
            )
        doc = ET.fromstring(decoded)
    except (ET.ParseError, UnicodeError) as e:
        raise WorkshopError("Invalid UTF-8 IR XML") from e
    require(
        doc.tag == "net" and doc.get("version") in ("10", "11"),
        "Expected OpenVINO IR v10 or v11",
    )
    require(
        len(doc.findall("layers")) == len(doc.findall(".//layers")) == 1
        and len(doc.findall("edges")) == 1,
        "Nested or incomplete IR graphs need an explicit model adapter",
    )
    return doc


class OpenVINO(Model):
    """Open the XML entry. Shared physical ranges appear once under a shared slot name."""

    format = "openvino-ir"

    def __init__(self, path):
        super().__init__(path)
        doc = _tree(self.path)
        key = self.path.with_suffix(".bin").name
        self.add_file(key)
        records = defaultdict(list)
        ids = set()
        names = Counter()
        allowed = set()
        for layer in doc.findall("layers/layer"):
            identifier = _integer(layer.get("id"))
            require(identifier not in ids, "Duplicate IR layer id")
            ids.add(identifier)
            if layer.get("type") != "Const":
                continue
            label = name_ok(layer.get("name"), "IR constant name")
            names[label] += 1
            require(
                len(layer.findall("data")) == 1,
                "Missing or duplicate IR constant descriptor",
            )
            item = layer.find("data")
            allowed.add(item)
            offset = _integer(item.get("offset"))
            count = _integer(item.get("size"))
            require(
                "shape" in item.attrib
                and "element_type" in item.attrib
                and "value" not in item.attrib,
                "Expected a storage backed IR constant",
            )
            dims = item.get("shape").strip()
            shape = shape_ok([_integer(t) for t in dims.split(",")] if dims else [])
            kind = item.get("element_type").upper()
            kind = _DTYPE.get(kind, kind)
            bits = (
                8 * np.dtype(KINDS[kind]).itemsize if kind in KINDS else _BITS.get(kind)
            )
            require(
                bits and count == (math.prod(shape) * bits + 7) // 8,
                "Unrecognized IR type or storage length for " + label,
            )
            outputs = layer.findall("output/port")
            require(
                len(outputs) == 1
                and tuple(_integer(d.text) for d in outputs[0].findall("dim")) == shape,
                "IR constant shape differs from its output",
            )
            records[offset, count, identifier if not count else None].append(
                (label, identifier, shape, kind)
            )
        require(
            all(x in allowed for x in doc.iter() if "offset" in x.attrib),
            "External IR data outside constant layers requires a dedicated adapter",
        )
        shared = {}
        for (offset, count, _), rows in records.items():
            labels = [
                label if names[label] == 1 else f"{label}#{i}"
                for label, i, _, _ in rows
            ]
            name = labels[0] if len(labels) == 1 else f"@shared.{offset}.{len(labels)}"
            name_ok(name)
            shape, kind = rows[0][2:]
            locked = ""
            if len(labels) > 1:
                shared[name] = labels
                if any(r[2:] != (shape, kind) for r in rows):
                    locked = "Shared bytes have different shapes or types"
            if kind not in ("F64", "F32", "F16", "BF16"):
                locked = locked or "IR integer, control or packed type"
            self.add(Slot(name, shape, kind, key, offset, count, locked))
        self.info.update(
            version=int(doc.get("version")),
            weights=key,
            shared=shared,
            name=doc.get("name", ""),
            source_layers=len(ids),
        )


def _library():
    os.environ["OPENVINO_TELEMETRY_OPTOUT"] = "1"
    return optional("openvino", "openvino")


def _read(path):
    model = OpenVINO(path).validate()
    core = _library().Core()
    graph = core.read_model(model.path, model.files[model.info["weights"]])
    require(graph.inputs and graph.outputs, "Expected IR inputs and outputs")
    return core, graph


def _ports(graph, layers):
    chosen = {}
    for node in graph.get_ordered_ops():
        tag = node.get_friendly_name()
        if tag in layers:
            require(
                tag not in chosen
                and node.get_output_size() == 1
                and node.get_type_name() not in ("Constant", "Parameter", "Result"),
                "Choose unique 1-output computation names for OpenVINO traces",
            )
            chosen[tag] = node.output(0)
    require(set(layers) == set(chosen), "Unknown OpenVINO trace layer")
    return chosen


def _input_values(graph, items):
    result = {}
    for idx, port in enumerate(graph.inputs):
        arr = []
        for row in items:
            inputs = row["input"]
            if type(inputs) is dict:
                names = [set(inputs) & p.get_names() for p in graph.inputs]
                require(
                    all(len(x) == 1 for x in names)
                    and len(inputs) == len(names)
                    and set.union(*names) == set(inputs),
                    "OpenVINO input names differ",
                )
                inputs = inputs[next(iter(names[idx]))]
            else:
                require(len(graph.inputs) == 1, "Supply named values for every input")
            arr.append(inputs)
        raw = np.asarray(arr)
        dtype = port.get_element_type().to_dtype()
        require(
            raw.dtype.kind in "fiub"
            and dtype.kind in "fiub"
            and port.get_element_type().get_type_name()
            in (
                "boolean",
                "f16",
                "f32",
                "f64",
                "i8",
                "i16",
                "i32",
                "i64",
                "u8",
                "u16",
                "u32",
                "u64",
            ),
            "Unsupported OpenVINO input type",
        )
        data = raw.astype(dtype)
        require(
            np.isfinite(data).all()
            and (dtype.kind == "f" or np.array_equal(raw, data)),
            "Invalid OpenVINO input",
        )
        result[idx] = np.ascontiguousarray(data)
    return result


def _target(graph, output):
    if output is None:
        return 0
    if type(output) is int:
        return as_int(output, "output index", maximum=len(graph.outputs) - 1)
    chosen = [i for i, p in enumerate(graph.outputs) if output in p.get_names()]
    require(
        len(chosen) == 1, "Use a unique OpenVINO output tensor name or zero-based index"
    )
    return chosen[0]


def _compile(core, graph, layers, ports):
    indices = {}
    for tag in layers:
        ref = graph.add_outputs([ports[tag]])[0]
        indices[tag] = graph.outputs.index(ref)
    graph.validate_nodes_and_infer_types()
    net = core.compile_model(
        graph, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": 1}
    )
    require(
        not net.create_infer_request().query_state(),
        "Stateful graphs require an explicit reset-aware runner",
    )
    require(
        len(graph.inputs) == len(net.inputs) and len(graph.outputs) == len(net.outputs),
        "Input or output count changed during compilation",
    )
    return net, indices


def _infer(compiled, feed, target):
    net, indices = compiled
    observed = net.create_infer_request().infer(
        feed, share_inputs=False, share_outputs=False
    )
    return observed[target], {k: observed[i] for k, i in indices.items()}


class OpenVINORuntime:
    """Run a trusted local model on CPU with one new inference request per batch."""

    def __init__(self, *, output=None, task="class", layers=()):
        require(task in ("class", "values"), "Choose class or values")
        require(
            output is None
            or (type(output) is int and output >= 0)
            or (isinstance(output, str) and name_ok(output)),
            "Invalid OpenVINO output selector",
        )
        require(
            type(layers) in (tuple, list)
            and all(name_ok(v) for v in layers)
            and len(layers) == len(set(layers)),
            "Choose distinct OpenVINO layer names",
        )
        self.output = output
        self.task = task
        self.layers = tuple(layers)
        self.identity = digest(
            ["openvino.cpu.f32.v1", self.output, self.task, self.layers]
        )

    def __call__(self, path, request):
        return self.bind(path)(request)

    def bind(self, path):
        from .runners import batches, classify, response

        core, graph = _read(path)
        target = _target(graph, self.output)
        compiled = _compile(core, graph, self.layers, _ports(graph, self.layers))

        def call(request):
            rows = []
            for items in batches(request):
                logits, observed = _infer(compiled, _input_values(graph, items), target)
                trace = []
                for tag in self.layers:
                    data = numeric(observed[tag], np.float64)
                    require(
                        data.ndim and len(data) == len(items),
                        "Expected one observation per example",
                    )
                    trace.append((tag, data))
                rows += classify(items, logits, task=self.task, trace=trace or None)
            return response(request, rows)

        return call


def intervention(path, runner, sample, score):
    """Replace whole activation sites in a cloned graph. Read each site back from the runtime."""
    require(runner.layers, "Choose one or more internal OpenVINO layer names")
    core, graph = _read(path)
    target = _target(graph, runner.output)
    original = _ports(graph, runner.layers)
    require(
        not any(
            p == op.input_value(0)
            for op in graph.get_results()
            for p in original.values()
        ),
        "Do not replace a final graph output",
    )
    feed = _input_values(graph, [dict(input=sample)])
    initial = graph.clone()
    base = _compile(core, initial, runner.layers, _ports(initial, runner.layers))
    _, template = _infer(base, feed, target)
    last = None

    def run(patches):
        nonlocal last
        require(set(patches) <= set(original), "Unknown OpenVINO intervention")
        if not patches:
            pred, traces = _infer(base, feed, target)
        else:
            ordered = tuple(key for key in runner.layers if key in patches)
            supplied = dict(feed)
            for i, k in enumerate(ordered, len(feed)):
                arr = patches[k]
                require(
                    isinstance(arr, np.ndarray)
                    and arr.dtype == template[k].dtype
                    and arr.shape == template[k].shape
                    and np.isfinite(arr).all(),
                    "OpenVINO replacement type or shape mismatch",
                )
                supplied[i] = arr
            if last is None or last[0] != ordered:
                last = None
                copy = graph.clone()
                ports = _ports(copy, runner.layers)
                existing = {p.get_friendly_name() for p in copy.get_ordered_ops()}
                for i, k in enumerate(ordered):
                    port = ports[k]
                    name = f"__nw_transform_{i}"
                    require(name not in existing, "OpenVINO replacement name collision")
                    parameter = _library().opset13.parameter(
                        port.get_partial_shape(), port.get_element_type(), name=name
                    )
                    port.replace(parameter.output(0))
                    copy.add_parameters([parameter])
                    ports[k] = parameter.output(0)
                last = ordered, _compile(core, copy, runner.layers, ports)
            pred, traces = _infer(last[1], supplied, target)
        return score(pred), traces

    return run
