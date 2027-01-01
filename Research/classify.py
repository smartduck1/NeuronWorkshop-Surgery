"""Offline four-way topic inference from an independently baked T5 directory."""

import argparse
from pathlib import Path

import torch
from study import file_hash, read
from transformers import AutoTokenizer, T5ForConditionalGeneration
from verdict import check


@torch.no_grad()
def predict(folder, titles):
    meta = read(folder / "experiment.json")
    for k, h in meta["files"].items():
        path = (folder / k).resolve()
        check(
            path.is_relative_to(folder.resolve()) and file_hash(path) == h,
            "Model identity mismatch",
        )
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    net = T5ForConditionalGeneration.from_pretrained(
        folder,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()
    text = [meta["prompt"].replace("{title}", h) for h in titles]
    b = tok(text, padding=True, truncation=True, max_length=48, return_tensors="pt")
    z = net(
        input_ids=b.input_ids,
        attention_mask=b.attention_mask,
        decoder_input_ids=torch.zeros(len(text), 1, dtype=torch.long),
        use_cache=False,
    ).logits[:, 0, meta["token_ids"]]
    return [meta["classes"][i] for i in z.argmax(1).tolist()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("titles", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(3)
    for z in predict(args.folder, args.titles):
        print(z)
