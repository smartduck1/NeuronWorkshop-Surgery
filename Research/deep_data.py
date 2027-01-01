"""Pinned models and deterministic headline splits. This module does not return test labels by default."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlopen

import torch
from stream.fetch_example import fetch as fetch_t5
from stream.fetch_example import verify as verify_t5
from study import file_hash, read, store
from transformers import AutoTokenizer, T5ForConditionalGeneration

AG = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv/"
HASH = {
    "train": "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e",
    "test": "521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699",
}
REV = "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
FLAN = {
    "config.json": "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940",
    "model.safetensors": "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8",
    "special_tokens_map.json": "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f",
    "spiece.model": "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86",
    "tokenizer.json": "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a",
    "tokenizer_config.json": "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d",
}
SPLIT = {"base": 512, "update": 1280, "risk": 1280, "blind": 1024, "reserve": 1024}
NAMES = ["world", "sports", "business", "technology"]
BATCH = 32


SPLIT["future"] = 2048


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("folder", type=Path)
    p.add_argument("--t5", type=Path)
    p.add_argument("--flan", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    a.folder = a.folder.resolve()
    a.folder.mkdir(parents=True, exist_ok=True)
    a.t5 = a.t5 or a.folder / "t5"
    a.flan = a.flan or a.folder / "flan"
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    return a


def getfile(path, url, digest, download):
    if not path.exists() and download:
        import tempfile

        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            p = Path(tmp) / "asset"
            with urlopen(url, timeout=180) as f, p.open("xb") as out:
                for b in iter(lambda: f.read(2**20), b""):
                    out.write(b)
            if file_hash(p) != digest:
                raise ValueError("Wrong data digest")
            p.rename(path)
    if not path.is_file() or file_hash(path) != digest:
        raise ValueError(f"Missing or incorrect pinned file {path}")


def prepare(a):
    if a.download:
        fetch_t5(a.t5)
    verify_t5(a.t5)
    for name, h in FLAN.items():
        getfile(
            a.flan / name,
            f"https://huggingface.co/google/flan-t5-base/resolve/{REV}/{name}",
            h,
            a.download,
        )
    for name, h in HASH.items():
        getfile(a.folder / (name + ".csv"), AG + name + ".csv", h, a.download)


def model(path):
    if (path / "model.safetensors").stat().st_size == 242043056:
        verify_t5(path)
    else:
        for k, h in FLAN.items():
            getfile(path / k, "", h, False)
    tok = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    m = T5ForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        use_safetensors=True,
        attn_implementation="eager",
        trust_remote_code=False,
    ).eval()
    m.requires_grad_(False)
    ids = [tok(name, add_special_tokens=False).input_ids for name in NAMES]
    if any(len(t) != 1 for t in ids):
        raise ValueError(str(ids))
    return tok, m, torch.tensor([i[0] for i in ids])


def key(s):
    return re.sub("[^a-z0-9]", "", s.lower())


def rows(folder, split):
    path = folder / (split + ".csv")
    getfile(path, "", HASH[split], False)
    with path.open(encoding="utf8", newline="") as f:
        for i, r in enumerate(csv.reader(f)):
            yield i, r[1].strip(), r[0]


def roster(folder):
    # Shuffle and de-duplicate using only the headline, never the answer.
    seen = set()
    parts = {}
    for split in ("train", "test"):
        a = [(i, t) for i, t, _ in rows(folder, split)]
        random.Random(41003 if split == "train" else 73121).shuffle(a)
        usable = []
        for i, title in a:
            k = key(title)
            if len(k) < 12 or k in seen:
                continue
            seen.add(k)
            usable.append((i, title))
        for part in (
            ("base", "update", "risk")
            if split == "train"
            else ("blind", "reserve", "future")
        ):
            parts[part] = usable[: SPLIT[part]]
            usable = usable[SPLIT[part] :]
        if split == "train":
            parts["reference"] = usable
        else:
            # Also exclude the separate continuation challenge, even though it used descriptions.
            used = {i for k in ("blind", "reserve", "future") for i, _ in parts[k]}
            pool = [i for i in range(7600) if i not in used]
            random.Random(50471).shuffle(pool)
            omit = set(pool[:1100])
            remaining = [(i, t) for i, t in usable if i not in omit]
            parts["search"] = remaining[:1536]
            parts["replication"] = remaining[1536:]
    return parts


def digest_items(items):
    return hashlib.sha256(
        json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def train_y(folder, items):
    data = {i: int(y) - 1 for i, _, y in rows(folder, "train")}
    return torch.tensor([data[i] for i, _ in items])


def text_for(items):
    return [
        "Topic: world, sports, business or technology? Headline: " + t for _, t in items
    ]


def batches(tok, texts, size=BATCH):
    for i in range(0, len(texts), size):
        b = tok(
            texts[i : i + size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=48,
        )
        yield (
            b.input_ids,
            b.attention_mask,
            torch.zeros(len(b.input_ids), 1, dtype=torch.long),
        )


def real(model, ids, mask, prefix, columns):
    return model(
        input_ids=ids, attention_mask=mask, decoder_input_ids=prefix, use_cache=False
    ).logits[:, -1, columns]


def witness(a):
    prepare(a)
    parts = roster(a.folder)
    tok, m, labels = model(a.flan)
    print("FLAN label IDs", labels.tolist(), flush=True)
    for part in ("risk", "blind", "reserve", "future"):
        items = parts[part]
        save = a.folder / f"external/{part}.json"
        if save.exists():
            if read(save)["items"] != digest_items(items):
                raise ValueError("Wrong document list")
            continue
        z = []
        for j, b in enumerate(batches(tok, text_for(items))):
            z.append(real(m, *b, labels))
            if j % 10 == 0:
                print("Unlabelled FLAN evidence", part, j * BATCH, flush=True)
        store(
            save,
            {
                "items": digest_items(items),
                "scores": torch.cat(z).tolist(),
                "revision": REV,
            },
        )


if __name__ == "__main__":
    witness(arguments(__doc__))
