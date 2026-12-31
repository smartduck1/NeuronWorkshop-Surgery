"""Standalone local Workshop inference worker. Only the Python standard library is required.

The included load and infer functions read the example classifier. Replace
those two functions with your native model loader and prediction code. Keep
serve() for the request protocol. Use one process per request, write logs
to standard error and never open the original training file instead of
the exact path supplied in the request.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    """Example reader for the Workshop first-run F32 classifier."""
    layout = json.loads(path.read_bytes())
    require(layout["format"] == "workshop.binary.v1", "Wrong layout")
    spec = layout["tensors"]["classifier"]
    require(
        spec["dtype"] == "F32" and spec["file"] == "weights.bin", "Wrong classifier"
    )
    rows, cols = spec["shape"]
    require(
        type(rows) is int
        and type(cols) is int
        and rows > 1
        and cols > 0
        and rows * cols <= 10_000_000,
        "Invalid dimensions",
    )
    raw = path.with_name("weights.bin").read_bytes()
    n = rows * cols
    require(
        type(spec["offset"]) is int and 0 <= spec["offset"] <= len(raw) - 4 * n,
        "Invalid tensor extent",
    )
    values = struct.unpack_from("<" + str(n) + "f", raw, spec["offset"])
    return [values[i : i + cols] for i in range(0, n, cols)]


def infer(model, batch):
    """Return one record per input in the order given. Reset state between examples."""
    output = []
    for x in batch:
        require(
            type(x) is list
            and len(x) == len(model[0])
            and all(type(v) in (int, float) and math.isfinite(v) for v in x),
            "Expected finite input features",
        )
        logits = [sum(a * b for a, b in zip(row, x, strict=True)) for row in model]
        y = max(range(len(logits)), key=logits.__getitem__)
        output.append(
            {
                "answer": y,
                "stop": "stop",
                "tokens": [y],
                "trace": [{"layer": "classifier", "values": logits}],
            }
        )
    return output


def respond(message, loader, predict):
    """Validate the envelope, call the model in actual batches, then restore case IDs."""
    require(set(message) == {"model", "request", "request_id"}, "Bad worker envelope")
    r = message["request"]
    require(
        r["protocol"] == "workshop.inputs.v1" and r["context"] in ("isolated", "fresh"),
        "Unsupported worker protocol or state",
    )
    require(
        type(message["request_id"]) is str and len(message["request_id"]) == 64,
        "Invalid request ID",
    )
    items = r["items"]
    n = r["batch_size"]
    require(
        type(items) is list and items and type(n) is int and 0 < n <= len(items),
        "Invalid batch",
    )
    require(
        all(set(row) == {"id", "input"} and type(row["id"]) is str for row in items),
        "Unexpected item",
    )
    require(len(set(row["id"] for row in items)) == len(items), "Repeated input ID")
    model = loader(Path(message["model"]))
    rows = []
    for i in range(0, len(items), n):
        batch = items[i : i + n]
        out = predict(model, [row["input"] for row in batch])
        for item, data in zip(batch, out, strict=True):
            require(
                type(data) is dict
                and "id" not in data
                and "answer" in data
                and "stop" in data,
                "Supply an answer and stop reason for each input",
            )
            rows.append(dict(data, id=item["id"]))
    return dict(
        protocol="workshop.responses.v1", request=message["request_id"], rows=rows
    )


def serve(loader, predict):
    """Read a single UTF-8 request from standard input and return a single JSON response."""
    request = json.loads(sys.stdin.buffer.read())
    output = respond(request, loader, predict)
    sys.stdout.buffer.write(
        json.dumps(output, ensure_ascii=False, allow_nan=False).encode("utf8")
    )


if __name__ == "__main__":
    serve(load, infer)
