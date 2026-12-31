"""Read a catalog of model packs, checking portable names, shared file identity and content receipts."""
from __future__ import annotations
import re
from pathlib import PurePosixPath

def inventory(catalog):
    from workshop_core.common import relative,name_ok
    rows = {}
    names=set()
    for p in catalog['packs']:
        key=name_ok(p['id'])
        if key in names or not p['files']:raise ValueError('Repeated or empty pack')
        names.add(key)
        for f in p['files']:
            path = relative(f['path'])
            k = PurePosixPath(path)
            if not k.parts or k.is_absolute() or '..' in k.parts or (str(k) != path) or ('\\' in path) or (':' in path) or ('\x00' in path):
                raise ValueError('Unsafe file path')
            if not re.fullmatch('[a-f0-9]{64}', f['sha256']) or type(f['size']) is not int or f['size'] < 1:
                raise ValueError('Invalid receipt ' + path)
            if any((path.casefold().startswith(old.casefold() + '/') or old.casefold().startswith(path.casefold() + '/') for old in rows)):
                raise ValueError('File and directory overlap ' + path)
            if any((other != path and other.casefold() == path.casefold() for other in rows)):
                raise ValueError('Case collision ' + path)
            if path in rows and rows[path] != f:
                raise ValueError('Conflicting shared weight ' + path)
            rows[path] = f
    if not rows:
        raise ValueError('No packs')
    return rows

__all__ = ['inventory']
