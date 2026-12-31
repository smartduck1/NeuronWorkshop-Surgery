"""Select alternate transport objects. No local or remote model names are replaced."""
from __future__ import annotations
from workshop_lab.storage.distribution import inventory
from workshop_lab.storage.wire import delta

def plan(catalog, records, minimum=10, threshold=50000):
    rows = inventory(catalog)
    if type(minimum)not in (int,float)or not 0 <= minimum <= 100 or type(threshold)is not int or threshold < 1:
        raise ValueError('Invalid limits')
    if set((k[6:] for k in records if k.startswith('packs/'))) != set(rows):
        raise ValueError('Catalog differs')
    chosen = {}
    for name, spec in rows.items():
        r = records['packs/' + name]
        if (r['size'], r['sha256']) != (spec['size'], spec['sha256']):
            raise ValueError('Model mismatch ' + name)
        if r['wire'] * 100 <= (100 - minimum) * r['size'] and r['size'] - r['wire'] >= threshold:
            chosen[name] = dict(size=r['wire'], sha256=r['wire_sha256'], original=r['sha256'])

    def size(keys):
        unique = sorted(set(keys))
        return dict(files=len(unique), compressed=sum((k in chosen for k in unique)), before=sum((rows[k]['size'] for k in unique)), after=sum((chosen.get(k, rows[k])['size'] for k in unique)))
    groups = {g['id']: size((f['path'] for f in g['files'])) for g in catalog['packs']}
    return (chosen, dict(experiment=delta(records), installed=size(rows), packs=groups, listed=sum((sum((f['size'] for f in p['files'])) for p in catalog['packs'])), selected=size(chosen), default=size((f['path'] for p in catalog['packs'] if p.get('default', p.get('required')) for f in p['files'])), embedded=delta({k: r for k, r in records.items() if k.startswith('assets/')}), minimum_percent=minimum, minimum_savings=threshold))

__all__ = ['plan']
