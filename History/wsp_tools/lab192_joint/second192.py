"""Blind readback of paired WAVs with a second speech recognizer. No expected phrases reach decoding."""

from common192 import *
import torch
from transformers import (
    WhisperForConditionalGeneration,
    WhisperFeatureExtractor,
    AutoTokenizer,
)
from scipy.signal import resample_poly
from scipy.io import wavfile
import numpy as np


@torch.inference_mode()
def transcribe(out, folders):
    need(not out.exists(), "choose a fresh transcript destination")
    model_dir = next(
        (
            HOME / ".cache/huggingface/hub/models--openai--whisper-large-v3/snapshots"
        ).glob("*/model.safetensors")
    ).parent
    processor = WhisperFeatureExtractor.from_pretrained(
        str(model_dir), local_files_only=True
    )
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    m = (
        WhisperForConditionalGeneration.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.float16
        )
        .eval()
        .cuda()
    )
    result = {}
    files = [f for folder in folders for f in sorted(folder.glob("*.wav"))]
    for i in range(0, len(files), 6):
        batch = files[i : i + 6]
        waves = []
        for p in batch:
            sr, x = wavfile.read(str(p))
            need(sr == 44100 and x.dtype == np.int16, "unexpected audio")
            waves.append(resample_poly(x.astype("float32") / 32768.0, 160, 441))
        signals = processor(
            waves, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        pred = m.generate(
            input_features=signals.input_features.half().cuda(),
            attention_mask=signals.attention_mask.cuda(),
            language="en",
            task="transcribe",
            do_sample=False,
            max_new_tokens=96,
        )
        for p, y in zip(batch, tok.batch_decode(pred, skip_special_tokens=True)):
            result[p.parent.name + "/" + p.name] = y.strip()
        print(len(result), "/", len(files), flush=True)
    write(out, result)


if __name__ == "__main__":
    transcribe(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]])
