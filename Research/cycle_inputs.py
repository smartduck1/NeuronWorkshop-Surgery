"""Further titles from disjoint reserves. Store no evaluation answers."""

from deep_data import arguments, key, roster
from joint_capture import run
from pair_inputs import panels
from pair_transfer import eligible


def fresh(f, download=False):
    r = roster(f)["reference"]
    pub = eligible(f, download, count=4096)
    new = {
        "extra": r[80000:86144],
        "select": r[88000:90048],
        "untouched": r[92000:96096],
        "press": pub[2048:],
    }
    seen = {key(t) for rows in panels(f).values() for _, t in rows} | {
        key(t) for _, t in pub[:2048]
    }
    for rows in new.values():
        keys = {key(t) for _, t in rows}
        if keys & seen or len(keys) != len(rows) or not rows:
            raise ValueError("Duplicate or empty challenge")
        seen.update(keys)
    return new


if __name__ == "__main__":
    a = arguments(__doc__)
    run(a, fresh(a.folder, a.download))
