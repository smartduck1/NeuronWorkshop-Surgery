"""Apply a recorded static adapter directly to numerical weights, one output tile at a time.

Only data and literal operations enter a recipe. No framework import, dynamic adapter,
entry point or Python object is needed at inference. These formulas describe inference
on the given parent, with stochastic adapter training features disabled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .common import keys, name_ok, number, require


def _dimensions(parts, key):
    require(key in parts, "Missing " + key + " factor")
    dims = tuple(parts[key])
    require(
        all(type(x) is int and x > 0 for x in dims), "Invalid " + key + " dimensions"
    )
    return dims


def _factors(parts, prefix):
    """Infer a full, paired or tensor-decomposed factor, enforcing rank geometry."""
    if prefix in parts:
        s = _dimensions(parts, prefix)
        require(len(s) in (2, 4), "Use a matrix or a convolution kernel")
        return s, {prefix}
    a, b = prefix + "_a", prefix + "_b"
    left = _dimensions(parts, a)
    right = _dimensions(parts, b)
    require(len(left) == len(right) == 2, "Expect matrix factors")
    t = prefix + "_t"
    if t in parts:
        shape = _dimensions(parts, t)
        require(
            len(shape) == 4 and shape[:2] == (left[0], right[0]),
            "Incorrect spatial factor dimensions",
        )
        return (left[1], right[1], *shape[2:]), {a, b, t}
    require(left[1] == right[0], "Inner factor dimensions differ")
    return (left[0], right[1]), {a, b}


def validate(shape, rule, parts, *, transpose=False):
    """Validate by shape alone, including every incoming named factor."""
    shape = tuple(shape)
    require(
        type(transpose) is bool and (not transpose or len(shape) == 2),
        "Only matrices can transpose",
    )
    require(
        shape and all(type(x) is int and x > 0 for x in shape),
        "Expected a nonempty weight",
    )
    expected = shape[::-1] if transpose else shape

    def fit(formed):
        require(
            expected == formed
            or (len(expected) > 2 and formed == (expected[0], math.prod(expected[1:]))),
            f"Adapter produces {formed}, expected {expected}",
        )

    if rule in ("gain_input", "gain_output"):
        axis = int(rule == "gain_input")
        require(axis < len(expected), "No input axis on a vector")
        dims = _dimensions(parts, "gain")
        require(
            math.prod(dims) == expected[axis] and sum(k > 1 for k in dims) <= 1,
            "Incompatible gain vector",
        )
        need = {"gain"}
    elif rule in ("replace", "shift"):
        require(
            _dimensions(parts, "value") == expected, "Replacement or bias shape differs"
        )
        need = {"value"}
    elif rule in ("low_rank", "dora"):
        a, b = (_dimensions(parts, k) for k in ("A", "B"))
        require(
            len(a) == len(b) and len(a) in (2, 3, 4, 5) and a[0] == b[1],
            "LoRA rank or order differs",
        )
        require(all(x == 1 for x in b[2:]), "Output factor must be pointwise")
        require(
            expected == (b[0], *a[1:]), "Incompatible kernel, grouping or orientation"
        )
        need = {"A", "B"}
        if rule == "dora":
            magnitude = _dimensions(parts, "magnitude")
            require(
                math.prod(magnitude) == b[0] and sum(k > 1 for k in magnitude) <= 1,
                "DoRA magnitude must have one value per logical output",
            )
            need.add("magnitude")
    elif rule in ("loha", "lokr"):
        a, left = _factors(parts, "first")
        b, right = _factors(parts, "second")
        need = left | right
        if rule == "loha":
            require(a == b, "Hadamard factors reconstruct different shapes")
            fit(a)
        else:
            require(len(a) == 2, "The left Kronecker factor must be a matrix")
            fit((a[0] * b[0], a[1] * b[1], *b[2:]))
    else:
        raise ValueError("Unknown static adapter operation")
    require(set(parts) == need, "Unexpected or conflicting adapter parameters")
    return True


def _part(arrays, key, rows):
    if key in arrays:
        return arrays[key][rows]
    a = arrays[key + "_a"]
    b = arrays[key + "_b"]
    if key + "_t" in arrays:
        return np.einsum(
            "abhw,ao,bi->oihw", arrays[key + "_t"], a[:, rows], b, optimize=True
        )
    return a[rows] @ b


@dataclass(frozen=True)
class Kernel:
    """A single weight transformation. Apply the same compiler for direct and streamed edits."""

    shape: tuple
    rule: str
    params: dict
    scale: float
    strength: float
    transpose: bool

    def _direction(self, rows):
        p = self.params
        if self.rule in ("low_rank", "dora"):
            a, b = p["A"], p["B"]
            if self.transpose:
                return a[:, rows].T @ b.T
            y = b[rows].reshape(-1, a.shape[0]) @ a.reshape(a.shape[0], -1)
            return y.reshape((y.shape[0], *a.shape[1:]))
        if self.rule == "loha":
            return _part(p, "first", rows) * _part(p, "second", rows)
        # Extract only the output rows intersecting this tile from a Kronecker product.
        block = _factors({k: a.shape for k, a in p.items()}, "second")[0][0]
        ids = np.arange(rows.start, rows.stop)
        outer = ids // block
        inner = ids % block
        left = _part(p, "first", outer)
        right = _part(p, "second", inner)
        k = left.reshape(left.shape + (1,) * (right.ndim - 1))
        return (k * right[:, None, ...]).reshape(len(ids), -1)

    def apply(self, work, first=0):
        """Merge on the selected parent in the recipe's accumulator precision."""
        rows = slice(first, first + len(work))
        require(
            work.shape[1:] == self.shape[1:]
            and 0 <= first < rows.stop <= self.shape[0],
            "Invalid adapter tile",
        )
        p = self.params
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            if self.rule in ("replace", "shift"):
                value = p["value"].T if self.transpose else p["value"]
                candidate = (
                    value[rows]
                    if self.rule == "replace"
                    else work + value[rows] * self.scale
                )
            elif self.rule in ("gain_input", "gain_output"):
                axis = int(self.rule == "gain_input") ^ int(self.transpose)
                arr = p["gain"].reshape(-1)
                gain = arr[rows] if axis == 0 else arr
                dims = [1] * work.ndim
                dims[axis] = gain.size
                candidate = work * gain.reshape(dims)
            else:
                if self.transpose and self.rule in ("loha", "lokr"):
                    require(
                        work.shape == self.shape,
                        "Transposed product needs the entire tensor",
                    )
                    direction = self._direction(slice(0, self.shape[1])).T
                else:
                    direction = self._direction(rows)
                candidate = work + direction.reshape(work.shape) * self.scale
                if self.rule == "dora":
                    mag = p["magnitude"].reshape(-1)
                    if self.transpose:
                        require(
                            work.shape == self.shape,
                            "Transposed DoRA needs all logical inputs",
                        )
                        flat = candidate.T
                    else:
                        mag = mag[rows]
                        flat = candidate.reshape(len(work), -1)
                    # A scale-normalized norm avoids overflow on finite large coordinates.
                    peak = np.max(np.abs(flat), axis=1)
                    require((peak > 0).all(), "Undefined DoRA direction at zero length")
                    length = peak * np.sqrt(((flat / peak[:, None]) ** 2).sum(axis=1))
                    gain = mag / length
                    reshaped = (
                        gain
                        if self.transpose
                        else gain.reshape((-1,) + (1,) * (work.ndim - 1))
                    )
                    candidate = candidate * reshaped
            if self.strength == 1:
                work[...] = candidate
            else:
                work += (candidate - work) * self.strength
        require(np.isfinite(work).all(), "Nonfinite adapter merge")


def compile_kernel(shape, dtype, op, inputs):
    """Load pinned factor arrays and validate every field before applying a static weight edit."""
    keys(
        op,
        ["op", "target", "rule", "params"],
        ["strength", "scale", "transpose", "label"],
    )
    require(
        op["op"] == "fold" and type(op["params"]) is dict,
        "Expected a static adapter edit",
    )
    name_ok(op["target"])
    arrays = {name_ok(k): inputs.read(v, dtype) for k, v in op["params"].items()}
    validate(
        shape,
        op["rule"],
        {k: v.shape for k, v in arrays.items()},
        transpose=op.get("transpose", False),
    )
    require(
        "scale" not in op or op["rule"] not in ("replace", "gain_input", "gain_output"),
        "For replacements and gains use strength",
    )
    return Kernel(
        tuple(shape),
        op["rule"],
        arrays,
        number(op.get("scale", 1)),
        number(op.get("strength", 1)),
        op.get("transpose", False),
    )
