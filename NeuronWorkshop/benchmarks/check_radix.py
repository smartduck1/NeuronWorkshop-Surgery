"""Exhaustively verify two bounded neural stages without enumerating all triples.

For width=3, stage A visits the million ordered operand pairs for each
of the three primitive arithmetic operations. Stage B visits every
possible signed intermediate times every factor, including zero.
The independent reference uses integer arithmetic, outside the circuit.
This is conditional on exact discrete input columns, control selection,
and the specified implementation. Test the host and readout separately.
"""

from pathlib import Path
import sys, time, json, hashlib, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from neuronkit.radix import Radix, Cell, Places


def _digits(v, d):
    powers = torch.tensor([10**i for i in range(d)], device=v.device)
    return (v[..., None].abs() // powers % 10).float()


def _assert_cell(state, expected):
    sign = expected[..., None] < 0
    digits = _digits(expected, state.columns.size(-1))
    return (
        (
            (state.columns != digits).any(-1)
            | (state.negative != sign).any(-1)
            | (state.carries[..., -1] != 0)
            | ~torch.isfinite(state.carries).all(-1)
        )
        .long()
        .sum()
    )


def _ranges(lo, hi, n, batch):
    # Pairs in one unambiguous row-major order. No partial sampling.
    count = n * (hi - lo + 1)
    for i in range(0, count, batch):
        u = torch.arange(i, min(i + batch, count), dtype=torch.long)
        yield lo + u // n, u % n


@torch.inference_mode()
def check_network(width, batch, *, places=False):
    if (
        type(width) is not int
        or not 1 <= width <= 3
        or type(batch) is not int
        or not 1 <= batch <= 65536
    ):
        raise ValueError("use width 1 through 3 and batch 1 through 65536")
    n = 10**width
    start = time.perf_counter()
    net = Radix(width)
    failures = 0
    totals = {}
    lo = 1 - n
    hi = 2 * (n - 1)
    for kind in (0, 1, 2):
        count = 0
        for a, b in _ranges(0, n - 1, n, batch):
            x = torch.stack([a, b, torch.zeros_like(a)], 1)
            op = torch.eye(4)[kind : kind + 1].expand(len(a), -1)
            state, factor = net.stage(_digits(x, width), op)
            expected = (a + b, a - b, a)[kind]
            failures += int(_assert_cell(state, expected))
            failures += int(
                (factor != _digits(b if kind == 2 else torch.ones_like(b), width)).any(-1).sum()
            )
            count += len(a)
        totals[["sum", "difference", "first_factor"][kind]] = count
    # The fourth control enters only the independent affine factor path.
    # Check each factor for both possible first operations.
    c = torch.arange(n)
    for k in (0, 1):
        op = torch.zeros(n, 4)
        op[:, k] = op[:, 3] = 1.0
        x = torch.stack([c, c, c], 1)
        state, factor = net.stage(_digits(x, width), op)
        failures += int((factor != _digits(c, width)).any(-1).sum())
        failures += int(_assert_cell(state, c + c if k == 0 else c - c))
    totals["scale"] = n * 2
    midpoint = time.perf_counter()
    counts = 0
    for mid, b in _ranges(lo, hi, n, batch):
        state = Cell(_digits(mid, width + 1), (mid[:, None] < 0).float(), None)
        last = net.finish(state, _digits(b, width))
        failures += int(_assert_cell(last, mid * b))
        counts += len(mid)
    totals["products"] = counts
    finish = time.perf_counter()
    if places:
        read = Places(2 * width + 1)
        count = 0
        for j in range(2 * width + 4):
            for a, _ in _ranges(lo * (n - 1), hi * (n - 1), 1, batch):
                c = Cell(_digits(a, 2 * width + 1), (a[:, None] < 0).float(), None)
                prediction = read(c, torch.full_like(c.negative, j))
                lengths = torch.ones_like(a)
                for power in range(1, 2 * width + 1):
                    lengths += (a.abs() >= 10**power).long()
                idx = j - (a < 0).long()
                power = (lengths - idx - 1).clamp(0, 2 * width)
                token = (a.abs() // (10**power)) % 10
                token[idx == lengths] = 11
                token[idx > lengths] = 12
                token[idx < 0] = 10
                target = torch.nn.functional.one_hot(token, num_classes=13)[:, :12]
                failures += int((target != prediction).any(-1).sum())
                count += len(a)
        totals["places"] = count
    end = time.perf_counter()
    if failures:
        raise AssertionError("%d failed checks" % failures)
    return dict(
        implementation=hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "neuronkit/radix.py").read_bytes()
        ).hexdigest(),
        torch=torch.__version__,
        width=width,
        batch=batch,
        threads=torch.get_num_threads(),
        base=10,
        checks=totals,
        failures=failures,
        possible_sequences=2 * n**3 + 3 * n**2,
        timings=[midpoint - start, finish - midpoint, end - finish],
        seconds=end - start,
        scope="exact columns in CPU float32, bounded integer reference. No host, intent, glyph or generation test",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--places", action="store_true")
    args = p.parse_args()
    data = check_network(args.width, args.batch, places=args.places)
    with args.report.open("x", encoding="utf8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
    print(json.dumps(data, allow_nan=False))
