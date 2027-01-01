"""Byte-checked BF16 Qwen coda updates with fresh per-question state, logging and input probes."""

import struct, os, re, hashlib
from pathlib import Path
import numpy as np
from native_q4_base import Bench, check, sha, save, read, bits
from wsp_splice import qwen
from wsp_coda import build

selection = "m32_a34_m34_m37_m38"
indices = (9, 12, 13, 19, 21)
base_key = "ef599dfecfae62d0e6ae46735bd7d743c52ecddff71c1eae11ccc86b83ca0f23"
donor_key = "ddaa575227fb35469b4463fb7fb782f8f53b8a3b1412950a713bba28f58d238d"


def asbf(a):
    v = np.ascontiguousarray(a, dtype="<f4").view("<u4")
    res = ((v + 0x7FFF + ((v >> 16) & 1)) >> 16).astype("<u2")
    check(np.isfinite(asfloat(res)).all(), "invalid BF16")
    return res


def asfloat(v):
    return (v.astype("<u4") << 16).view("<f4")


def rounded(v):
    return asfloat(asbf(v))


def name(k, ab):
    return f"coda_lora.universal.{28 + k // 2}.{'mlp' if k % 2 else 'attn'}_{ab}.weight"


def hashbytes(x):
    return hashlib.sha256(x).hexdigest()


def payload(ops):
    check(tuple(sorted(ops)) == indices, "operator layout")
    parts = [struct.pack("<i", len(ops))]
    for k in indices:
        parts.append(struct.pack("<i", k))
        a, b = ops[k]
        check(a.shape == (128, 2048) and b.shape == (2048, 128), "operator shape")
        parts += [asbf(z).tobytes() for z in (a, b)]
    return b"".join(parts)


def packed(ops):
    data = payload(ops)
    return (hashbytes(data), data)


class Weights:
    def __init__(self):
        c = qwen(
            Path(os.environ["CHAIN_POOL"]),
            Path(os.environ["CHAIN_AI"]) / "Strata-models",
            Path(os.environ["CHAIN_REPAIR"]) / "deck",
        )
        self.span = c.b.span
        self.trunk = c.b.data
        raw, m = build(c, selection)
        check(
            hashbytes(self.trunk) == base_key and m["sha256"] == donor_key,
            "wrong endpoint revision",
        )
        self.old = self.get(self.trunk)
        self.new = self.get(raw)
        check(
            self.patch(self.old) == self.trunk and self.patch(self.new) == raw,
            "factor ordering or unsupported edit",
        )

    def get(self, data):
        def part(k, ab):
            i, j = self.span[name(k, ab)]
            return asfloat(np.frombuffer(data, "<u2", (j - i) // 2, i)).reshape(
                (128, 2048) if ab == "a" else (2048, 128)
            )

        return {k: (part(k, "a"), part(k, "b")) for k in indices}

    def patch(self, ops):
        output = bytearray(self.trunk)
        for k in indices:
            for ab, v in zip("ab", ops[k]):
                i, j = self.span[name(k, ab)]
                value = asbf(v).tobytes()
                check(len(value) == j - i, "storage size")
                output[i:j] = value
        return bytes(output)

    def persist(self, ops, p):
        raw = self.patch(ops)
        with p.open("xb") as f:
            f.write(raw)
        check(self.load(p) == packed(ops), "materialization")
        return sha(p)

    def load(self, p):
        check(p.stat().st_size == len(self.trunk), "wrong checkpoint size")
        raw = p.read_bytes()
        ops = self.get(raw)
        check(self.patch(ops) == raw, "edits outside active blocks")
        return packed(ops)


def matrices(path, r):
    data = {k: [] for k in indices}
    head = struct.Struct("<iiii")
    with path.open("rb") as f:
        for slot in range(len(r["ids"])):
            for k in indices:
                i, batch, n, d = head.unpack(f.read(16))
                check(
                    i == k
                    and batch == slot + 1
                    and n == (len(r["prompt_ids"]) if slot == 0 else 1)
                    and d == 2048,
                    f"input order {i} {batch} {n} {d} vs {k} {slot + 1} {len(r['prompt_ids'])}",
                )
                x = np.frombuffer(f.read(n * d * 4), "<f4").reshape(n, d)
                check(np.isfinite(x).all(), "nonfinite hidden")
                data[k].append(x)
        check(not f.read(1), "extra inputs")
    return {k: np.vstack(v) for k, v in data.items()}


class QSession(Bench):
    def __init__(self, path):
        self.weights = Weights()
        self.labels = []
        self.current = None
        super().__init__(path)
        check(read(self.path / "config.json")["loop"] == base_key, "active base")
        save(
            self.path / "surgery.json",
            dict(
                script=sha(Path(__file__)),
                selection=selection,
                base=base_key,
                donor=donor_key,
            ),
        )

    def run(self, item, spec, tag, *, collect=False, **kw):
        fp, data = spec
        if self.current != fp:
            check(hashbytes(data) == fp, "stale payload")
            (self.path / "edit.bin").write_bytes(data)
        self.current = fp
        self.collect = int(collect)
        (self.path / "edit.cfg").write_text(f"{fp} {self.collect}", encoding="ascii")
        if collect:
            (self.path / "inputs.bin").write_bytes(b"")
        row, snap = super().run(item, bits(selection), tag, **kw)
        self.labels.append((fp, str(self.collect)))
        return row, matrices(self.path / "inputs.bin", row) if collect else snap

    def __exit__(self, typ, val, tb):
        if not typ:
            log = (self.path / "engine.log").read_text(errors="replace")
            if re.findall(r"\[SURGERY\] (\w+) ([01])", log) != self.labels:
                super().__exit__(True, None, None)
                raise ValueError("missing profile")
        super().__exit__(typ, val, tb)
