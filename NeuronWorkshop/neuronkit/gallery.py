"""An offline audit of predicted pictures and the answers they support.

Only supply frames you can keep locally in a report. All embedded images
are recoverable. The writer deduplicates identical rendered RGB data.
Compare raw tensors for numerical measurements before clipping for display.
"""

from __future__ import annotations
import base64
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

import torch
from .object_store import require
from .systems import finite


def _text(s):
    return type(s) is str and 0 < len(s) <= 4096 and s.strip()


def _block(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _png(image):
    c, h, w = image.shape
    frame = image.detach().float().cpu().clamp(0.0, 1.0).mul_(255).round_().to(torch.uint8)
    if c == 1:
        frame = frame.expand(3, h, w)
    raw = frame.permute(1, 2, 0).contiguous().numpy().tobytes()
    scan = b"".join(b"\0" + raw[i : i + 3 * w] for i in range(0, len(raw), 3 * w))
    header = struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _block(b"IHDR", header)
        + _block(b"IDAT", zlib.compress(scan, 4))
        + _block(b"IEND", b"")
    )


def _array(x):
    return (
        isinstance(x, torch.Tensor)
        and x.is_floating_point()
        and x.ndim == 3
        and x.size(0) in (1, 3)
        and min(x.shape) > 0
        and max(x.shape) <= 4096
        and finite(x)
    )


def _labels(values):
    return isinstance(values, (tuple, list)) and len(values) == 2 and all(_text(v) for v in values)


def _pack(s):
    return (
        json.dumps(s, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


class Gallery:
    """Paired answers on the same visual context, recorded after inference.

    The first branch is always the intact condition. Add each group in
    one consistent order. The public export refuses to overwrite a file.
    """

    def __init__(self, title, note, methods, *, max_bytes=128 * 1024**2):
        require(
            _text(title)
            and _text(note)
            and isinstance(methods, dict)
            and methods
            and all(_text(k) and _text(v) for k, v in methods.items())
            and type(max_bytes) is int
            and max_bytes > 0,
            "invalid offline gallery",
        )
        self.title = title
        self.note = note
        self.methods = dict(methods)
        self.limit = max_bytes
        self.content = {}
        self.cases = []
        self.groups = {}
        self.used = 0

    @torch.no_grad()
    def add(self, group, instruction, questions, source, goal, expected, variants, *, independent):
        """Each variant is (predicted_frame, [column,row], stable, optional signed margins).

        independent indicates which answer needs information beyond the
        instruction. Verify this by balancing identical questions separately.
        Mark stable False if later text changed the latent before the answer.
        """
        require(
            _text(group)
            and _text(instruction)
            and _labels(questions)
            and _labels(expected)
            and _array(source)
            and _array(goal)
            and source.shape == goal.shape
            and type(independent) is int
            and independent in (0, 1)
            and isinstance(variants, dict)
            and variants
            and set(variants) <= set(self.methods)
            and next(iter(self.methods)) in variants,
            "incomplete or inconsistent gallery case",
        )
        order = [k for k in self.methods if k in variants]
        require(
            group not in self.groups or self.groups[group] == order,
            "different conditions inside a group",
        )
        pending = {}

        def image(x):
            png = _png(x)
            ident = hashlib.sha256(png).hexdigest()
            if ident not in self.content and ident not in pending:
                pending[ident] = base64.b64encode(png).decode("ascii")
            return ident

        trials = []
        for k in order:
            entry = variants[k]
            require(
                isinstance(entry, (tuple, list)) and len(entry) == 4,
                "need frame, two predictions, stability and margins",
            )
            value, words, stable, gap = entry
            require(
                _array(value)
                and value.shape == source.shape
                and _labels(words)
                and type(stable) is bool
                and (
                    gap is None
                    or (
                        isinstance(gap, (tuple, list))
                        and len(gap) == 2
                        and all(type(v) in (int, float) and math.isfinite(v) for v in gap)
                    )
                ),
                "invalid comparison branch",
            )
            rms = float(
                (goal.detach().cpu().double() - value.detach().cpu().double())
                .square()
                .mean()
                .sqrt()
            )
            require(math.isfinite(rms), "nonfinite display error")
            trials.append(
                [k, image(value), list(words), stable, rms, None if gap is None else list(gap)]
            )
        row = dict(
            group=group,
            i=len(self.cases),
            prompt=instruction,
            questions=list(questions),
            original=image(source),
            target=image(goal),
            expected=list(expected),
            independent=independent,
            trials=trials,
        )
        amount = len(_pack(row)) + sum(70 + len(p) for p in pending.values())
        require(self.used + amount <= self.limit, "gallery exceeds budget")
        self.used += amount
        self.content.update(pending)
        self.cases.append(row)
        self.groups[group] = order

    def save(self, path):
        require(self.cases, "empty gallery")
        values = dict(
            title=self.title,
            note=self.note,
            methods=list(self.methods.items()),
            scenes=self.cases,
            images=self.content,
        )
        template = Path(__file__).with_name("sight.html").read_text(encoding="utf8")
        key = "@@SCENES@@"
        require(template.count(key) == 1, "missing offline template")
        data = template.replace(key, _pack(values)).encode("utf8")
        require(len(data) <= self.limit, "rendered gallery exceeds budget")
        with Path(path).open("xb") as f:
            f.write(data)
        return dict(
            scenes=len(self.cases),
            images=len(self.content),
            groups=len(self.groups),
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
        )
