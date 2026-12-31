"""Standalone test of two T5 directories. No Workshop imports or sidecar reads.

Run in a separate Transformers environment on a copy of the original directory
and a copy of only the exported model subfolder.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROMPTS = [
    "Translate English to French: Welcome to the library.",
    "The first bus leaves at 9 and the next one at 11. When is the second bus?",
    "Classify the sentiment of the sentence as positive or negative: The cake tasted wonderful.",
    "If a toy is below a chair and the book is above it, what is below the chair?",
    "Pick the odd one out: grape, pear, umbrella, peach.",
    "Use the past tense of 'write' in a sentence.",
    "What word means the opposite of narrow?",
    "Name a number between eleven and thirteen.",
    "Translate to Spanish: I like tea.",
    "Say whether this is true or false: 11 is an even number.",
    "What metal is the main ingredient of steel?",
    "Read this and answer the question. Mina wore a scarf because she was cold. Who felt cold?",
]


def checked(ok, reason):
    if not ok:
        raise RuntimeError(reason)


@torch.inference_mode()
def inspect(folder):
    options = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(str(folder), **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(folder), use_safetensors=True, **options
    )
    model.eval()
    state = model.state_dict()
    with safe_open(
        str(folder / "model.safetensors"), framework="pt", device="cpu"
    ) as f:
        count = len(f.keys())
        for k in f.keys():
            saved = f.get_tensor(k)
            checked(
                k in state
                and state[k].dtype == saved.dtype
                and torch.equal(state[k], saved),
                "Native loader changed " + k,
            )
    checked(
        state["lm_head.weight"].data_ptr() != state["shared.weight"].data_ptr(),
        "Input embedding and output head were incorrectly tied",
    )
    rows = []
    for w in (1, 4):
        for start in range(0, len(PROMPTS), w):
            x = tok(PROMPTS[start : start + w], padding=True, return_tensors="pt")
            y = model.generate(
                **x,
                max_new_tokens=10,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_scores=True,
            )
            # Include the entire next-token vector at every step, not only the selected ID.
            data = hashlib.sha256()
            for scores in y.scores:
                checked(
                    torch.isfinite(scores).all().item(), "Nonfinite next-token score"
                )
                data.update(scores.contiguous().cpu().numpy().tobytes())
            rows.append(
                (w, start, x.input_ids.tolist(), y.sequences.tolist(), data.hexdigest())
            )
    return dict(
        checked_tensors=count,
        parameters=sum(v.numel() for v in model.parameters()),
        tokenizer=type(tok).__name__,
        observations=2 * len(PROMPTS),
        outputs=rows,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("original", type=Path)
    ap.add_argument("baked", type=Path)
    ap.add_argument("record", type=Path)
    args = ap.parse_args()
    a = inspect(args.original)
    gc.collect()
    b = inspect(args.baked)
    checked(a == b, "Standalone output or score drift")
    checked(
        not any(
            k in sys.modules
            for k in ("workshop_core", "neuronkit", "wsp_tools", "workshop_lab")
        ),
        "Unexpected Workshop dependency",
    )
    row = dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        prompts=len(PROMPTS),
        batches=[1, 4],
        same_inputs_tokens_and_scores=True,
        untied_head=True,
        workshop_imported=False,
        generation_sha256=hashlib.sha256(
            json.dumps(a.pop("outputs")).encode()
        ).hexdigest(),
        **a,
    )
    with args.record.open("x", encoding="utf8") as file:
        print(json.dumps(row, indent=2), file=file)
    print(row)
