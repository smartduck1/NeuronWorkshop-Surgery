"""One-token diagnostic for deliberately specified finite label families.

Report exact-token, accepted-spelling and competing-class margins together.
The last ignores the rest of the vocabulary and must never be reported as
the free answer. Case folding and trimming are suitable only for tasks
where the reviewer has checked those equivalences. General text needs a
different assessment. Expose alternate IDs and check ties against argmax.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .object_store import require


@dataclass(frozen=True)
class Family:
    ids: torch.Tensor

    @classmethod
    def words(cls, targets, surfaces, *, max_items=2**20):
        """Group validated one-token strings by stripped casefolded surface."""
        require(
            type(max_items) is int
            and max_items > 1
            and isinstance(surfaces, (tuple, list))
            and 2 <= len(surfaces) <= max_items
            and all(type(s) is str for s in surfaces)
            and isinstance(targets, (tuple, list))
            and len(targets) >= 2
            and all(type(i) is int and 0 <= i < len(surfaces) for i in targets),
            "need explicit category indices and decoded token strings",
        )
        keys = [surfaces[q].strip().casefold() for q in targets]
        require(all(keys) and len(set(keys)) == len(keys), "ambiguous or empty targets")
        lookup = dict.fromkeys(keys)
        for k in keys:
            lookup[k] = []
        for i, s in enumerate(surfaces):
            k = s.strip().casefold()
            if k in lookup:
                lookup[k].append(i)
        width = max(map(len, lookup.values()))
        require(width * len(keys) <= max_items, "excessive padded category map")
        codes = [lookup[k] + [-1] * (width - len(lookup[k])) for k in keys]
        return cls(torch.tensor(codes, dtype=torch.long))

    def validate(self, classes):
        table = self.ids
        require(
            isinstance(table, torch.Tensor)
            and table.dtype == torch.long
            and table.layout == torch.strided
            and table.device.type == "cpu"
            and table.ndim == 2
            and len(table) > 1
            and table.size(1) > 0
            and type(classes) is int
            and classes >= len(table)
            and bool((table[:, 0] >= 0).all())
            and bool(((table >= -1) & (table < classes)).all())
            and bool(
                (
                    (table[:, 1:] == -1) | ((table[:, 1:] > table[:, :-1]) & (table[:, :-1] >= 0))
                ).all()
            ),
            "use sorted distinct labels, padding on right with -1",
        )
        seen = table[table >= 0]
        require(seen.unique().numel() == len(seen), "a token belongs to multiple classes")
        return table

    @torch.no_grad()
    def measure(self, logits, required, *, max_bytes=512 * 1024**2):
        """Give the correct *exact* token per row. Return device-local evidence.

        Calculate the strongest spelling, strongest token outside the
        accepted family, and strongest token of a different listed family.
        Return their IDs to permit independent reconstruction. No in-place
        change is made to scores. Use the raw IDs for gradient contrasts.
        """
        require(
            isinstance(logits, torch.Tensor)
            and logits.is_floating_point()
            and logits.layout == torch.strided
            and not logits.is_meta
            and logits.ndim == 2
            and logits.numel() > 0
            and isinstance(required, torch.Tensor)
            and required.layout == torch.strided
            and required.dtype == torch.long
            and required.device == logits.device
            and required.shape == (len(logits),)
            and isinstance(self.ids, torch.Tensor),
            "expected dense logits and aligned exact token targets",
        )
        n, v = logits.shape
        size = self.ids.numel()
        require(
            type(max_bytes) is int and max_bytes >= n * (32 * v + 128 * size + 1024) + size * 96,
            "excessive family measurement",
        )
        table = self.validate(v).to(logits.device)
        mask = table >= 0
        require(
            bool(torch.isfinite(logits).all()) and bool((required >= 0).all()),
            "nonfinite logits or invalid label",
        )
        match = (required[:, None, None] == table).any(2)
        require(bool(match.any(1).all()), "unlisted reference label")
        idx = match.long().argmax(1)
        allowed = table[idx]
        row = torch.arange(n, device=logits.device)
        values = logits[:, table.clamp_min(0)].masked_fill(~mask, -torch.inf)
        member = allowed[row, values[row, idx].argmax(1)]
        values[row, idx] = -torch.inf
        high = values.amax((1, 2))
        different = torch.where(values == high[:, None, None], table, v).amin((1, 2))
        raw = logits.clone()
        winner = raw.argmax(1)
        raw[row, required] = -torch.inf
        rival = raw.argmax(1)
        eligible = allowed >= 0
        raw[row[:, None].expand_as(allowed)[eligible], allowed[eligible]] = -torch.inf
        outside = raw.argmax(1)
        good = logits[row, member].double()
        ordered = (winner[:, None] == allowed).any(1)
        exact = logits[row, required].double() - logits[row, rival].double()
        accepted = good - logits[row, outside].double()
        competing = good - logits[row, different].double()
        require(
            bool(
                torch.isfinite(exact).all()
                & torch.isfinite(accepted).all()
                & torch.isfinite(competing).all()
            ),
            "nonfinite margin",
        )
        return dict(
            winner=winner,
            exact=exact,
            token_ok=winner == required,
            accepted=accepted,
            member=member,
            family_ok=ordered,
            competing=competing,
            different=different,
            rival=rival,
            outside=outside,
            family=idx,
        )
