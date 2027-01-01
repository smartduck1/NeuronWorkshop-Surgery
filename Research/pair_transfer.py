"""Independent publisher test. A data custodian filters the four matching tags and strips labels."""

import json
import random

from deep_data import arguments, getfile, key, rows
from joint_capture import run

URL = "https://huggingface.co/datasets/heegyu/news-category-dataset/resolve/304a05a55bc6abc0446d8fae0d0771716b6a271a/data.json"
SHA = "2cfc51fa4a82a96ecbe251fa383737aa1dea2e0a517f61dece633fcc25a4a065"
TAGS = ("WORLD NEWS", "SPORTS", "BUSINESS", "TECH")


def eligible(folder, download=False, count=2048):
    path = folder / "public-news-v3.jsonl"
    getfile(path, URL, SHA, download)
    seen = {key(t) for split in ("train", "test") for _, t, _ in rows(folder, split)}
    items = []
    with path.open(encoding="utf8") as handle:
        for i, line in enumerate(handle):
            obj = json.loads(line)
            if obj["category"] not in TAGS:
                continue
            t = obj["headline"].strip()
            norm = key(t)
            if len(norm) < 12 or norm in seen:
                continue
            seen.add(norm)
            items.append((i, t))
    random.Random(119309).shuffle(items)
    if len(items) < count:
        raise ValueError("Not enough eligible articles")
    return items[:count]


def labels(folder, items):
    ids = {i for i, _ in items}
    with (folder / "public-news-v3.jsonl").open(encoding="utf8") as handle:
        table = {
            i: TAGS.index(json.loads(line)["category"])
            for i, line in enumerate(handle)
            if i in ids
        }
    return [table[i] for i, _ in items]


if __name__ == "__main__":
    a = arguments(__doc__)
    run(a, {"publisher": eligible(a.folder, a.download)})
