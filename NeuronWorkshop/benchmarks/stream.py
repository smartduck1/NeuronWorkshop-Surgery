"""One new step after an identical long prefix. CPU only.

Compare Computation.forward (retains detector outputs, recomputes binding)
with Computation.chunk (retains sufficient statistics). Both evaluate only
the new arithmetic cell and use the same neural feature detector. This
isolates the circuit. No decoder or KV cache is timed or counted here.
"""

from pathlib import Path
import argparse
import json
import platform
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from neuronkit.expression import Computation
from neuronkit.prototypes import compile_bank

ALPHABET = "0123456789+-*() |]!?"


def _data(size, rows, seed):
    g = torch.Generator().manual_seed(seed)
    prototype = torch.linalg.qr(torch.randn(24, 24, generator=g)).Q[: len(ALPHABET)]
    source, _ = compile_bank(prototype, [[i] for i in range(18)])
    circuit = Computation(source, max_steps=size + 1)
    ids = torch.randint(18, len(ALPHABET), (rows, size + 1), generator=g)
    refs = []
    for i, x in enumerate(ids):
        a, b, c = torch.randint(1, 1000, (3,), generator=g).tolist()
        sign = "+" if i % 2 else "-"
        q = f"({a}{sign}{b})*{c}|"
        x[-len(q) :] = torch.tensor([ALPHABET.index(t) for t in q])
        value = (a + b if sign == "+" else a - b) * c
        refs.append("0123456789-".index(str(value)[0]))
    return prototype[ids], circuit, torch.tensor(refs)


def _fields(a):
    b = a.binding
    return (
        b.operands,
        b.operators,
        b.position,
        b.aperture,
        a.intermediate.columns,
        a.intermediate.negative,
        a.intermediate.carries,
        a.factor,
        a.final.columns,
        a.final.negative,
        a.final.carries,
        a.features,
    )


def _measure(fn):
    start = time.perf_counter_ns()
    item = fn()
    return item, (time.perf_counter_ns() - start) * 1.0e-6


@torch.no_grad()
def run(size, rows, seed, repeats, warmup):
    if not 24 <= size <= 262144 or rows < 1 or rows * size > 524288 or repeats < 1 or warmup < 0:
        raise ValueError("check prefix size, row count and repeats")
    x, circuit, reference = _data(size, rows, seed)
    # The same observed prefix is available to both methods, at no
    # charge to either. Time initial setup separately, including detection.
    from neuronkit.scan import Trace

    prefix, last = x[:, :size], x[:, size:]
    history, raw_ms = _measure(lambda: circuit.detector(prefix))

    def initialize():
        record = Trace("study")
        circuit.bind._bind(circuit.detector(prefix), record)
        return record.finish()

    memory, compact_ms = _measure(initialize)
    memory.validate(batch=rows, binding="study")
    full_size = history.numel() * history.element_size()
    items = {
        "replay": lambda: circuit(last, history),
        "stream": lambda: circuit.chunk(last, binding="study", previous=memory),
    }
    order = list(items)
    samples = []
    for _ in range(repeats + warmup):
        current = {}
        predictions = {}
        for k in order:
            (a, state), current[k] = _measure(items[k])
            if k == "stream":
                state.validate(batch=rows, binding="study")
                assert state.length == size + 1 and state.size == memory.size
            predictions[k] = _fields(a)
            if (
                not torch.equal(a.features[:, 0].argmax(-1), reference)
                or not (a.features[:, 0].sum(-1) == 1).all()
            ):
                raise ValueError("wrong first feature")
        for a, b in zip(predictions["stream"], predictions["replay"], strict=True):
            if not torch.equal(a, b):
                raise ValueError("state mismatch")
        order.reverse()
        samples.append(current)
    ms = samples[warmup:]
    median = {k: statistics.median(r[k] for r in ms) for k in items}
    return dict(
        prefix=size,
        rows=rows,
        warmup=warmup,
        seed=seed,
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        equal=True,
        first=samples[0],
        samples_ms=ms,
        median_ms=median,
        ratio=median["replay"] / median["stream"],
        conservative=min(r["replay"] for r in ms) / max(r["stream"] for r in ms),
        initial_ms=dict(replay=raw_ms, stream=compact_ms),
        cached_tensor_bytes=dict(replay=full_size, stream=memory.size),
        storage_ratio=full_size / memory.size,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    for name, value in dict(
        prefix=32768, rows=4, seed=150529, repeats=7, warmup=2, threads=2
    ).items():
        p.add_argument("--" + name, type=int, default=value)
    a = p.parse_args()
    if a.output.exists() or a.threads < 1:
        raise ValueError("need new output path and positive threads")
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    result = run(a.prefix, a.rows, a.seed, a.repeats, a.warmup)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(
        result["cached_tensor_bytes"], result["median_ms"], result["storage_ratio"], result["ratio"]
    )


if __name__ == "__main__":
    main()
