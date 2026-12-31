"""Deduplicate SafeTensors using exact header and tensor byte ranges."""
from __future__ import annotations
from workshop_core.common import loads

def fragments(raw):
    from safetensors import deserialize
    deserialize(raw)
    first = 8 + int.from_bytes(raw[:8], 'little')
    header = loads(raw[8:first])
    yield raw[:first]
    cursor = 0
    for i, j in sorted((v['data_offsets'] for k, v in header.items() if k != '__metadata__')):
        if i != cursor or j < i:
            raise ValueError('noncontiguous tensor')
        if j > i:
            yield raw[first + i:first + j]
        cursor = j
    if cursor + first != len(raw):
        raise ValueError('extra bytes')

__all__ = ['fragments']
