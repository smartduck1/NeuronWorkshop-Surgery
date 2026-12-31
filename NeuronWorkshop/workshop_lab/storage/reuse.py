"""Plan content-based reuse, without uploading files."""
from __future__ import annotations
import re
from collections import defaultdict
from workshop_lab.storage.wire import checked

def group(items):
    found = defaultdict(list)
    for name, r in sorted(items.items()):
        checked(name)
        if not re.fullmatch('[0-9a-f]{64}', r.get('sha256') or '') or type(r['size']) is not int or r['size'] < 0:
            raise ValueError('Missing or invalid digest metadata for ' + name)
        found[r['size'], r['sha256']].append(name)
    return found

def plan(items, requested):
    known = group(items)
    paths=set(items)|set(requested)
    by_fold={p.casefold()for p in paths}
    if len(paths)!=len(by_fold)or any('/'.join(p.split('/')[:i])in by_fold for p in by_fold for i in range(1,len(p.split('/')))):
        raise ValueError('Output names collide across filesystems')
    duplicates = [v.copy() for v in known.values() if len(v) > 1]
    upload = {}
    reuse = {}
    group(requested)
    for name, r in sorted(requested.items()):
        checked(name)
        if name in items and (items[name]['size'], items[name]['sha256']) != (r['size'], r['sha256']):
            raise ValueError('Refuse overwrite ' + name)
        idx = (r['size'], r['sha256'])
        if idx in known:
            reuse[name] = name if name in items else known[idx][0]
        else:
            known[idx].append(name)
            upload[name] = r
    return dict(objects=len(items), bytes=sum((r['size'] for r in items.values())), duplicates=duplicates, reuse=reuse, upload=upload, added_bytes=sum((r['size'] for r in upload.values())))

__all__ = ['group', 'plan']
