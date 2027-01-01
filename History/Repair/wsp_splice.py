"""Rebuild a reversible counterfactual from two parent checkpoints and a small manifest."""

import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

from wsp_deck import write
from wsp_history import History, publish
from wsp_verdict import read, require

LABEL = "q4_c7_blend_v1_40_rec_15"
BASE = "Qwen4-35B-A3B-Loop.safetensors"
RULES = {
    "core": r"core_lora\.pass_1\.\d+\.(?:attn|mlp)_[ab]\.weight",
    "gate": r"mixers\.\d+\.gate\.weight",
    "coda": r"(?:coda_lora\.universal\.\d+\.(?:attn|mlp)_[ab]\.weight|meta\.cd_omega)",
    "dormant": r"core_lora\.pass_2\.\d+\.(?:attn|mlp)_[ab]\.weight",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    d = dict(pairs)
    require(len(pairs) == len(d), "duplicate tensor or metadata field")
    return d


class Parent:
    def __init__(self, data):
        import numpy as np

        self.data = data
        self.sha = digest(data)
        require(len(data) > 8, "missing header")
        n = struct.unpack_from("<Q", data)[0]
        require(0 < n <= min(len(data) - 8, 32_000_000), "invalid header length")
        header = json.loads(data[8 : 8 + n], object_pairs_hook=unique)
        self.meta = header.pop("__metadata__", {})
        self.spec = {}
        self.span = {}
        for name, desc in header.items():
            l, r = desc["data_offsets"]
            typ = desc["dtype"]
            shape = desc["shape"]
            require(
                isinstance(name, str)
                and name
                and typ in ("BF16", "F32", "F16")
                and isinstance(shape, list)
                and all(type(x) is int and x > 0 for x in shape),
                "unsupported tensor",
            )
            require(
                type(l) is type(r) is int
                and 0 <= l < r <= len(data) - 8 - n
                and r - l == math.prod(shape) * (4 if typ == "F32" else 2),
                "bad tensor extent",
            )
            self.spec[name] = (typ, shape)
            self.span[name] = (8 + n + l, 8 + n + r)
        pos = 8 + n
        for l, r in sorted(self.span.values()):
            require(l == pos, "tensor overlap or gap")
            pos = r
        require(pos == len(data) and self.span, "trailing bytes or empty checkpoint")
        for name in self.span:
            t = self.spec[name][0]
            v = np.frombuffer(
                self.tensor(name), dtype={"BF16": "<u2", "F16": "<f2", "F32": "<f4"}[t]
            )
            if t == "BF16":
                finite = ((v & 0x7F80) != 0x7F80).all()
            else:
                finite = np.isfinite(v).all()
            require(finite, "nonfinite " + name)

    def tensor(self, name):
        l, r = self.span[name]
        return memoryview(self.data)[l:r]


class Compiler:
    """Whole-tensor substitution only. Shape, dtype, unselected bytes and parent digests are invariant."""

    def __init__(self, base, donor, rules):
        self.a = Parent(base)
        self.b = Parent(donor)
        require(self.a.spec == self.b.spec, "different layouts")
        for field in ("format", "r_mix", "r_lora", "core_layers", "coda_layers"):
            require(
                self.a.meta.get(field) == self.b.meta.get(field), "architecture mismatch " + field
            )
        self.diff = {}
        for name in sorted(self.a.spec):
            x, y = self.a.tensor(name), self.b.tensor(name)
            h1, h2 = digest(x), digest(y)
            if h1 == h2:
                continue
            groups = [k for k, v in rules.items() if re.fullmatch(v, name)]
            require(len(groups) == 1, "ambiguous or uncovered changed tensor " + name)
            self.diff[name] = dict(group=groups[0], bytes=len(x), base=h1, donor=h2)
        self.groups = Counter(x["group"] for x in self.diff.values())
        require(
            self.groups and set(self.groups) == set(rules), "no changes for a requested group"
        )

    def build(self, groups):
        require(
            len(groups) == len(set(groups)) and set(groups) <= set(self.groups),
            "unknown or repeated group",
        )
        if not groups:
            return self.a.data
        if set(groups) == set(self.groups):
            return self.b.data
        out = bytearray(self.a.data)
        for name, row in self.diff.items():
            if row["group"] in groups:
                l, r = self.a.span[name]
                out[l:r] = self.b.tensor(name)
        return bytes(out)

    def recipe(self, groups):
        raw = self.build(groups)
        return dict(
            version=1,
            base=self.a.sha,
            donor=self.b.sha,
            groups=sorted(groups),
            changes={k: v for k, v in self.diff.items() if v["group"] in groups},
            sha256=digest(raw),
        )

    def restore(self, rec, path):
        groups = rec["groups"]
        require(rec == self.recipe(groups), "recipe mismatch")
        raw = self.build(groups)
        publish(path, raw)
        from wsp_deck import sha

        require(sha(path) == rec["sha256"], "materialization failed")

    def audit(self):
        return dict(
            base=self.a.sha,
            donor=self.b.sha,
            total=len(self.a.spec),
            changed=len(self.diff),
            counts=dict(self.groups),
            tensors=self.diff,
            bytes={
                k: sum(v["bytes"] for v in self.diff.values() if v["group"] == k)
                for k in self.groups
            },
        )


def qwen(pool, models, deck):
    base = (models / "Qwen4-35B-A3B" / BASE).read_bytes()
    donor = History(pool / "qpool").model(LABEL)
    ref = read(deck / "reference.json")
    require(
        digest(base) == ref["q0"]["weights"][BASE]
        and digest(donor) == ref["q3"]["weights"][LABEL + ".safetensors"],
        "unregistered parents",
    )
    return Compiler(base, donor, RULES)


def cube():
    items = {
        str(n): [g for i, g in enumerate(("core", "gate", "coda")) if n & (1 << i)]
        for n in range(8)
    }
    items["full"] = items["7"] + ["dormant"]
    items["null"] = ["dormant"]
    return items


def prepare(compiler, folder):
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "audit.json", compiler.audit())
    for mask, groups in cube().items():
        write(folder / (mask + ".json"), compiler.recipe(groups))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--deck", type=Path, default=Path("deck"))
    p.add_argument("--restore", choices=list(cube()))
    p.add_argument("--dest", type=Path)
    a = p.parse_args()
    compiler = qwen(a.pool, a.models, a.deck)
    if a.restore:
        if not a.dest:
            p.error("--dest is required for restore")
        compiler.restore(read(a.folder / (a.restore + ".json")), a.dest)
    else:
        prepare(compiler, a.folder)
    print(compiler.groups)
