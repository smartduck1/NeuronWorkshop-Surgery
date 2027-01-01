"""Layer- and sublayer-level reversible repairs for the two registered Qwen4 loop parents."""

import argparse
import hashlib
import re
from pathlib import Path

from wsp_history import publish
from wsp_splice import qwen
from wsp_verdict import read, require

GROUPS = "amo"
LAYERS = range(28, 40)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def parts(spec):
    if spec in ("orig", "base", "full"):
        return {}
    plan = {}
    for token in spec.split("_"):
        m = re.fullmatch(r"(a?m?o?)(\d\d)(?:to(\d\d))?", token)
        require(m and m[1], "unknown edit " + token)
        start = int(m[2])
        end = int(m[3] or m[2])
        require(start in LAYERS and end in LAYERS and start <= end, "outside coda")
        for i in range(start, end + 1):
            old = plan.setdefault(i, set())
            require(old.isdisjoint(m[1]), "overlapping instruction")
            old.update(m[1])
    return plan


def build(c, spec):
    plan = parts(spec)
    source = c.a if spec in ("orig", "base") else c.b
    raw = bytearray(source.data)
    changes = []
    for i, letters in sorted(plan.items()):
        for kind in sorted(letters):
            if kind == "o":
                targets = [("meta.cd_omega", 2 * (i - 28), 2)]
            else:
                prefix = "attn" if kind == "a" else "mlp"
                targets = [
                    (f"coda_lora.universal.{i}.{prefix}_{ab}.weight", 0, None) for ab in "ab"
                ]
            for name, offset, length in targets:
                require(
                    c.diff[name]["group"] == "coda" and c.a.spec[name][0] == "BF16",
                    "wrong type or group",
                )
                if kind == "o":
                    require(c.a.spec[name][1] == [12], "omega layout changed")
                l, r = source.span[name]
                end = l + offset + length if length else r
                start = l + offset
                new = c.a.tensor(name)[offset : offset + length if length else None]
                require(len(new) == end - start and end <= r, "tensor split")
                before = sha(raw[start:end])
                after = sha(new)
                raw[start:end] = new
                changes.append(
                    dict(
                        layer=i,
                        field=kind,
                        name=name,
                        offset=offset,
                        length=end - start,
                        before=before,
                        after=after,
                    )
                )
    blob = bytes(raw)
    return blob, dict(
        name=spec,
        base=c.a.sha,
        donor=c.b.sha,
        parent=source.sha,
        sha256=sha(blob),
        changes=changes,
        route="V1" if spec == "orig" else "V2",
        bytes_touched=sum(x["length"] for x in changes),
    )


def restore(c, rec, dest):
    data, expected = build(c, rec["name"])
    require(expected == rec, "recipe drift")
    publish(dest, data)
    require(sha(dest.read_bytes()) == expected["sha256"], "write error")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipe", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument(
        "--pool", type=Path, default=Path.home() / "AI/wsp_tools/lab187_cross"
    )
    ap.add_argument("--models", type=Path, default=Path.home() / "AI/Strata-models")
    ap.add_argument("--deck", type=Path, default=Path("deck"))
    a = ap.parse_args()
    c = qwen(a.pool, a.models, a.deck)
    restore(c, read(a.recipe), a.dest)
    print(a.dest)
