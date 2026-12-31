"""Read a narrow, declarative subset of state-dict metadata.

Only data literals, tensor descriptors and ordered string maps are accepted.
No pickle.load, imports from a file, callbacks or reconstruction functions.
Unsupported objects fail closed. PyTorch files still need the explicit trust
flag because native or legacy consumers may execute code when loading them.
"""

from __future__ import annotations

import math
import pickletools
import re
from dataclasses import dataclass

import numpy as np

from .common import WorkshopError, as_int, name_ok, require, shape_ok
from .model import KINDS


@dataclass(frozen=True)
class _Symbol:
    name: str


@dataclass(frozen=True)
class _Storage:
    key: str
    kind: str
    size: int


@dataclass(frozen=True)
class Description:
    storage: _Storage
    kind: str
    offset: int
    shape: tuple
    strides: tuple

    @property
    def size(self):
        return math.prod(self.shape) * np.dtype(KINDS[self.kind]).itemsize

    @property
    def contiguous(self):
        step = np.dtype(KINDS[self.kind]).itemsize
        for n, stride in reversed(list(zip(self.shape, self.strides, strict=True))):
            if n > 1 and stride != step:
                return False
            step *= n
        return True


_TYPED = dict(
    FloatStorage="F32",
    DoubleStorage="F64",
    HalfStorage="F16",
    BFloat16Storage="BF16",
    LongStorage="I64",
    IntStorage="I32",
    ShortStorage="I16",
    CharStorage="I8",
    ByteStorage="U8",
    BoolStorage="BOOL",
    ComplexFloatStorage="C64",
    ComplexDoubleStorage="C128",
)
_DATA = dict(
    float32="F32",
    float64="F64",
    float16="F16",
    bfloat16="BF16",
    int64="I64",
    int32="I32",
    int16="I16",
    int8="I8",
    uint8="U8",
    uint16="U16",
    uint32="U32",
    uint64="U64",
    bool="BOOL",
    float8_e4m3fn="F8_E4M3",
    float8_e5m2="F8_E5M2",
    float8_e8m0fnu="F8_E8M0",
    complex64="C64",
    complex128="C128",
)
_GLOBALS = {"torch " + s for s in (*_TYPED, *_DATA)} | {
    "collections OrderedDict",
    "torch.storage UntypedStorage",
    "torch UntypedStorage",
    "torch._utils _rebuild_tensor",
    "torch._utils _rebuild_tensor_v2",
    "torch._utils _rebuild_tensor_v3",
    "torch._utils _rebuild_parameter",
    "torch._utils _rebuild_parameter_with_state",
}


def _global(name):
    require(name in _GLOBALS, "Unsupported state dictionary type")
    return _Symbol(name)


def _storage(persistent):
    require(
        type(persistent) is tuple and len(persistent) == 5,
        "Invalid tensor storage record",
    )
    tag, cls, key, device, count = persistent
    require(
        tag == "storage"
        and type(cls) is _Symbol
        and re.fullmatch(r"[0-9]{1,20}", name_ok(key)),
        "Expected a numeric PyTorch storage key",
    )
    name_ok(device, "device")
    if cls.name in ("torch.storage UntypedStorage", "torch UntypedStorage"):
        return _Storage(key, "", as_int(count, "storage length"))
    kind = _TYPED.get(cls.name.removeprefix("torch "))
    require(kind is not None, "Unknown PyTorch storage")
    return _Storage(
        key, kind, as_int(count, "storage length") * np.dtype(KINDS[kind]).itemsize
    )


def _describe(cls, args):
    require(type(cls) is _Symbol and type(args) is tuple, "Invalid tensor descriptor")
    if cls.name == "collections OrderedDict":
        require(not args, "Expected an empty state dictionary constructor")
        return {}
    if cls.name in (
        "torch._utils _rebuild_parameter",
        "torch._utils _rebuild_parameter_with_state",
    ):
        require(
            len(args) in (3, 4)
            and type(args[0]) is Description
            and type(args[1]) is bool
            and not args[2]
            and (len(args) == 3 or not args[3]),
            "Use a plain parameter without hooks",
        )
        return args[0]
    versions = {
        "torch._utils _rebuild_tensor": 4,
        "torch._utils _rebuild_tensor_v2": 6,
        "torch._utils _rebuild_tensor_v3": 7,
    }
    n = versions.get(cls.name)
    require(
        n and len(args) in (n, n + 1) and (len(args) == n or not args[-1]),
        "Unsupported PyTorch descriptor or view flags",
    )
    storage, start, shape, strides = args[:4]
    require(type(storage) is _Storage, "Invalid storage reference")
    if n >= 6:
        require(
            type(args[4]) is bool and not args[5], "Use dense tensors without hooks"
        )
    if n == 7:
        require(type(args[6]) is _Symbol, "Expected a tensor dtype")
        kind = _DATA.get(args[6].name.removeprefix("torch "))
    else:
        kind = storage.kind
    require(
        kind and (not storage.kind or kind == storage.kind), "Mismatched tensor type"
    )
    width = np.dtype(KINDS[kind]).itemsize
    left = as_int(start, "offset") * width
    dims = tuple(shape_ok(shape))
    require(
        type(strides) is tuple and len(dims) == len(strides),
        "Unexpected tensor stride count",
    )
    steps = tuple(as_int(s, "stride", 0, 2**63 - 1) * width for s in strides)
    extent = (
        0
        if not math.prod(dims)
        else width + sum((d - 1) * s for d, s in zip(dims, steps, strict=True))
    )
    require(
        left + extent <= storage.size and math.prod(dims) * width <= 2**63 - 1,
        "Tensor outside its source record",
    )
    return Description(storage, kind, left, dims, steps)


def _put(target, key, value):
    require(
        type(target) is dict
        and type(key) is str
        and len(key) <= 4096
        and key not in target,
        "Invalid state dictionary key",
    )
    target[key] = value


def _read(data):
    stack = []
    marks = []
    memo = {}

    def pop(n):
        require(
            n >= 0 and len(stack) - n >= (marks[-1] if marks else 0),
            "Malformed tensor stack",
        )
        if n == 0:
            return ()
        selected = tuple(stack[-n:])
        del stack[-n:]
        return selected

    def group():
        require(marks, "Missing metadata group")
        return pop(len(stack) - marks.pop())

    for i, (op, value, pos) in enumerate(pickletools.genops(data)):
        name = op.name
        require(
            i < 8_000_000
            and len(stack) < 1_000_000
            and len(marks) < 128
            and len(memo) < 3_000_000,
            "State metadata exceeds limits",
        )
        if name == "PROTO":
            require(
                pos == 0 and 2 <= value <= 5,
                "Use a state dict with protocol 2 through 5",
            )
        elif name == "FRAME":
            require(0 <= value <= len(data) - pos - 9, "Invalid frame size")
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "EMPTY_DICT":
            stack.append({})
        elif name == "EMPTY_TUPLE":
            stack.append(())
        elif name in (
            "BINUNICODE",
            "SHORT_BINUNICODE",
            "BINUNICODE8",
            "BININT",
            "BININT1",
            "BININT2",
            "LONG1",
            "LONG4",
            "BINFLOAT",
        ):
            require(type(value) in (str, int, float), "Unexpected metadata value")
            stack.append(value)
        elif name in ("NEWTRUE", "NEWFALSE"):
            stack.append(name == "NEWTRUE")
        elif name == "NONE":
            stack.append(None)
        elif name == "GLOBAL":
            stack.append(_global(value))
        elif name == "STACK_GLOBAL":
            a, b = pop(2)
            require(
                type(a) is str and type(b) is str and len(a) + len(b) < 128,
                "Bad descriptor symbol",
            )
            stack.append(_global(a + " " + b))
        elif name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            key = len(memo) if name == "MEMOIZE" else value
            require(
                stack and key not in memo and key < 3_000_000, "Invalid memo reference"
            )
            memo[key] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET"):
            require(value in memo, "Unknown metadata reference")
            stack.append(memo[value])
        elif name == "TUPLE":
            stack.append(group())
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            stack.append(pop(int(name[-1])))
        elif name == "BINPERSID":
            stack.append(_storage(pop(1)[0]))
        elif name == "REDUCE":
            stack.append(_describe(*pop(2)))
        elif name in ("SETITEM", "SETITEMS"):
            pairs = pop(2) if name == "SETITEM" else group()
            require(stack and len(pairs) % 2 == 0, "Bad key/value list")
            for k in range(0, len(pairs), 2):
                _put(stack[-1], pairs[k], pairs[k + 1])
        elif name == "BUILD":
            state = pop(1)[0]
            require(
                stack
                and type(stack[-1]) is dict
                and type(state) is dict
                and state.keys() <= {"_metadata"},
                "Unexpected object metadata",
            )
        elif name == "STOP":
            require(
                pos == len(data) - 1 and len(stack) == 1 and not marks,
                "Invalid state-dict boundary",
            )
            result = stack[0]
            require(
                type(result) is dict
                and result
                and all(type(v) is Description for v in result.values()),
                "Expected a flat tensor state dictionary",
            )
            return result
        else:
            raise WorkshopError(f"Unsupported state dictionary record {name}")
    raise WorkshopError("Incomplete PyTorch metadata")


def state_index(data):
    """Interpret only plain local dense tensor entries and immutable storage geometry."""
    require(
        type(data) is bytes and 1 <= len(data) <= 64 << 20,
        "State dictionary metadata exceeds 64 MiB",
    )
    try:
        return _read(data)
    except WorkshopError:
        raise
    except (
        ValueError,
        TypeError,
        IndexError,
        KeyError,
        OverflowError,
        UnicodeError,
    ) as exc:
        raise WorkshopError("Invalid tensor metadata in PyTorch archive") from exc
