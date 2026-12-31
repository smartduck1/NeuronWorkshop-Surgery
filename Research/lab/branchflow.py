"""Causal row streaming for a single batch-one, bias-free FP32 projection.

The caller supplies its actual hidden activations. Hints only change read timing.
The core requires NumPy and ordinary seekable local files. Single-threaded.
"""

from __future__ import annotations

import os
from collections import Counter, OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


def matrix(a):
    x = np.asarray(a)
    if x.dtype != np.float32 or x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty FP32 matrix")
    return x


def vector(a, width):
    x = np.asarray(a)
    if x.dtype != np.float32 or x.shape != (width,) or not np.isfinite(x).all():
        raise ValueError("Expected one finite FP32 vector of the configured width")
    return x


def order_for(samples, group=2):
    """Greedy co-occurrence packing. Use only calibration examples here."""
    a = (matrix(samples) != 0).astype(np.float32)
    width = a.shape[1]
    if (
        type(group) is not int
        or not 1 <= group <= width
        or width % group
        or width > 65535
    ):
        raise ValueError("Need complete pages and up to 65535 rows")
    if group == 1:
        return np.arange(width, dtype=np.uint16)
    if width > 8192:
        raise ValueError(
            "Use a tiled planner above 8192 channels. This planner is quadratic."
        )
    overlap = a.T @ a
    used = np.zeros(width, bool)
    result = []
    for anchor in np.argsort(-overlap.diagonal(), kind="stable"):
        if used[anchor]:
            continue
        used[anchor] = True
        result.append(anchor)
        seen = a[:, anchor].copy()
        for _ in range(group - 1):
            # Maximize rows sharing this page on steps where it is already needed.
            scores = overlap[anchor].copy() if group == 2 else seen @ a
            scores[used] = -1
            other = int(scores.argmax())
            used[other] = True
            result.append(other)
            if group > 2:
                np.maximum(seen, a[:, other], out=seen)
    return np.array(result, dtype=np.uint16)


def inverse(order):
    x = np.asarray(order)
    if (
        x.ndim != 1
        or not 0 < x.size <= 65535
        or x.dtype.kind not in "iu"
        or not np.array_equal(np.sort(x), np.arange(x.size))
    ):
        raise ValueError("Order must be a permutation of the row IDs")
    result = np.argsort(x).astype(np.uint16)
    result.flags.writeable = False
    return result


def strongest(x, k):
    ids = np.flatnonzero(x)
    return ids[np.argsort(-np.abs(x[ids]), kind="stable")[:k]]


@dataclass(frozen=True)
class Links:
    """Compact shortlist per upstream channel, with empirical frequencies."""

    ids: np.ndarray
    probabilities: np.ndarray
    prior: np.ndarray
    top: int

    @property
    def nbytes(self):
        return self.ids.nbytes + self.probabilities.nbytes + self.prior.nbytes

    @classmethod
    def fit(cls, earlier, later, order, group=2, top=16, fanout=24):
        a, b = matrix(earlier), matrix(later)
        inverse(order)
        if (
            a.shape[0] != b.shape[0]
            or len(order) != b.shape[1]
            or group < 1
            or b.shape[1] % group
            or min(top, fanout) < 1
        ):
            raise ValueError("Need aligned activations and complete pages")
        # No weights or per-example traces are retained in the lookup table.
        wanted = (b[:, order] != 0).reshape(len(b), -1, group).any(2)
        prior = wanted.mean(0, dtype=np.float32)
        n = a.shape[1]
        width = min(fanout, len(prior))
        ids = np.zeros((n, width), dtype=np.uint16)
        prob = np.zeros((n, width), dtype=np.uint8)
        support = [[] for _ in range(n)]
        for j, row in enumerate(a):
            for i in strongest(row, top):
                support[i].append(j)
        for i, steps in enumerate(support):
            if len(steps) < 2:
                continue
            rates = (wanted[steps].sum(0) + 2 * prior) / (len(steps) + 2)
            lift = rates - prior
            candidates = np.argsort(-lift, kind="stable")[:width]
            ids[i] = candidates
            prob[i] = np.rint(255 * np.maximum(0, lift[candidates])).astype(np.uint8)
        return cls(ids, prob, prior, top)

    def propose(self, x, mode, resident, budget):
        active = strongest(vector(x, len(self.ids)), self.top)
        if mode == "off" or not budget:
            return []
        if mode == "cold":
            score = -self.prior
        elif mode == "prior":
            score = self.prior.copy()
        elif mode in ("map", "selective"):
            votes = np.bincount(
                self.ids[active].ravel(),
                weights=self.probabilities[active].ravel(),
                minlength=len(self.prior),
            )
            score = self.prior + votes / (255 * max(1, len(active)))
        else:
            raise ValueError(mode)
        if resident:
            score[list(resident)] = -np.inf
        ranked = np.argsort(-score, kind="stable")[:budget]
        floor = 0.5 if mode == "selective" else -np.inf
        return [int(p) for p in ranked if score[p] > floor]


@dataclass(frozen=True)
class Pack:
    path: Path
    positions: np.ndarray
    columns: int
    group: int
    digest: str

    @property
    def page_bytes(self):
        return self.columns * self.group * 4

    @property
    def pages(self):
        return len(self.positions) // self.group

    def fingerprint(self):
        tag = f"branchflow-1/{self.columns}/{self.group}/{len(self.positions)}/"
        return sha256(tag.encode() + self.positions.astype("<u2", copy=False).tobytes())

    @classmethod
    def write(cls, path, rows, order, group=2):
        weights = matrix(rows)
        pos = inverse(order)
        if (
            len(pos) != len(weights)
            or type(group) is not int
            or group < 1
            or len(pos) % group
        ):
            raise ValueError("Pack requires full pages and a matching row order")
        pack = cls(Path(path), pos, weights.shape[1], group, "")
        h = pack.fingerprint()
        with pack.path.open("xb") as f:
            for start in range(0, len(pos), 64):
                raw = (
                    weights[order[start : start + 64]]
                    .astype("<f4", copy=False)
                    .tobytes()
                )
                h.update(raw)
                f.write(raw)
        return cls(pack.path, pos, weights.shape[1], group, h.hexdigest())


class Stream:
    """LRU or predictive retention, plus an isolated one-call lookahead buffer."""

    def __init__(self, pack, keep, ahead=0, prior=None, page_hashes=None):
        if type(keep) is not int or type(ahead) is not int or min(keep, ahead) < 0:
            raise ValueError("Nonnegative page counts required")
        self.pack, self.keep, self.ahead = pack, keep, ahead
        self.prior = self.recent = None
        if prior is not None:
            self.prior = vector(prior, pack.pages).copy()
            if np.any((self.prior < 0) | (self.prior > 1)):
                raise ValueError("Expected a probability per page")
            self.recent = np.zeros_like(self.prior)
        self.file = pack.path.open("rb", buffering=0)
        try:
            self.stamp = self._stamp()
            self.page_hashes = page_hashes
            if self.stamp[0] != pack.page_bytes * pack.pages:
                raise ValueError("Pack or its row index failed verification")
            if page_hashes is None:
                h = pack.fingerprint()
                for chunk in iter(lambda: self.file.read(65536), b""):
                    h.update(chunk)
                if h.hexdigest() != pack.digest or self._stamp() != self.stamp:
                    raise ValueError("Pack or its row index failed verification")
            elif type(page_hashes) is not bytes or len(page_hashes) != 32 * pack.pages:
                raise ValueError("Expected trusted SHA-256 digests for every page")
        except BaseException:
            self.file.close()
            raise
        self.counters = Counter()
        self.hot = OrderedDict()
        self.early = {}
        self.peak_pages = self.peak_gather = 0

    def _stamp(self):
        s = os.fstat(self.file.fileno())
        return s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _discard(self):
        self.counters["unused"] += len(self.early)
        self.early.clear()

    def reset(self):
        self._discard()
        self.hot.clear()
        if self.recent is not None:
            self.recent.fill(0)

    def _survivors(self, groups):
        # Choose between already resident and just requested pages. No extra reads.
        if self.prior is None:
            return None
        self.recent *= 0.75
        self.recent[list(groups)] += 0.25
        score = self.prior + self.recent
        options = np.array(list(dict.fromkeys([*self.hot, *groups])), dtype=np.intp)
        best = np.argsort(-score[options], kind="stable")[: self.keep]
        return set(options[best].tolist())

    def _read(self, page, reason):
        size = self.pack.page_bytes
        self.file.seek(page * size)
        blob = self.file.read(size)
        if len(blob) != size:
            raise OSError("Short page read")
        if (
            self.page_hashes is not None
            and sha256(blob).digest() != self.page_hashes[page * 32 : page * 32 + 32]
        ):
            raise ValueError("Page digest mismatch")
        self.counters[reason] += 1
        return np.frombuffer(blob, dtype="<f4").reshape(self.pack.group, -1)

    def _peak(self):
        self.peak_pages = max(self.peak_pages, len(self.hot) + len(self.early))

    def prefetch(self, hints):
        self._discard()
        for page in hints:
            if len(self.early) >= self.ahead:
                break
            if (
                not isinstance(page, (int, np.integer))
                or not 0 <= int(page) < self.pack.pages
            ):
                continue
            page = int(page)
            if page not in self.hot and page not in self.early:
                self.early[page] = self._read(page, "early")
        self._peak()

    def gather(self, hidden):
        """Return the original IDs and their FP32 rows, in canonical order."""
        if self._stamp() != self.stamp:
            raise ValueError("Weight file changed. Rebuild from the verified revision.")
        x = vector(hidden, len(self.pack.positions))
        ids = np.flatnonzero(x)
        rows = np.empty((len(ids), self.pack.columns), np.float32)
        self.peak_gather = max(self.peak_gather, rows.nbytes)
        groups = {}
        for j, physical in enumerate(self.pack.positions[ids].tolist()):
            page, offset = divmod(physical, self.pack.group)
            groups.setdefault(page, []).append((j, offset))
        self.counters.update(calls=1, active=len(ids), needed=len(groups))
        # Copy hits before misses so that a full cache cannot evict a needed hit.
        hits = [p for p in groups if p in self.hot]
        misses = [p for p in groups if p not in self.hot]
        self.counters["hits"] += len(hits)
        retain = self._survivors(groups)
        for p in hits + misses:
            admit = self.keep and (retain is None or p in retain)
            if p in self.hot:
                block = self.hot[p]
                self.hot.move_to_end(p)
            else:
                if admit and len(self.hot) == self.keep:
                    if retain is None:
                        self.hot.popitem(last=False)
                    else:
                        del self.hot[next(old for old in self.hot if old not in retain)]
                if p in self.early:
                    block = self.early.pop(p)
                    self.counters["useful"] += 1
                else:
                    block = self._read(p, "late")
                if admit:
                    self.hot[p] = block
                self._peak()
            for j, offset in groups[p]:
                rows[j] = block[offset]
            del block
        self._discard()
        return ids, rows
