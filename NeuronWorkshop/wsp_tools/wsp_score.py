"""Review independent JSON Lines of matched outputs or compare two live model artifacts."""
from __future__ import annotations
from pathlib import Path
from workshop_core.common import loads,require
from workshop_lab.frontier.score import grade,paired
from .wsp_native_ab import compare

__all__=["grade","paired","from_jsonl","compare"]


def from_jsonl(path):
    """Read one object per line with id, before, after and accept or number."""
    with Path(path).open("rb")as f:
        records=[loads(line)for line in f if line.strip()]
    require(records,"Missing paired observations")
    return paired(records)
