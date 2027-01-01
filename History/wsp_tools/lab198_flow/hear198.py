from base198 import *
from load198 import *
from ears196 import mono, spectrogram
from tokenizers import Tokenizer
import time


def source():
    return next(
        (
            Path.home()
            / ".cache/huggingface/hub/models--openai--whisper-large-v3/snapshots"
        ).glob("*/model.safetensors")
    ).parent


def filterbank():
    from transformers.audio_utils import mel_filter_bank

    return torch.from_numpy(
        mel_filter_bank(
            num_frequency_bins=201,
            num_mel_filters=128,
            min_frequency=0.0,
            max_frequency=8000.0,
            sampling_rate=16000,
            norm="slaney",
            mel_scale="slaney",
        ).T.copy()
    ).float()


def load_ear(config, data):
    cfg = WhisperConfig(**config)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        ear = WhisperForConditionalGeneration(cfg)
    missing, extra = ear.load_state_dict(data, strict=False, assign=True)
    need(
        not extra and set(missing) <= set(["proj_out.weight"]), "speech layers missing"
    )
    ear.tie_weights()
    return ear.half().cuda().requires_grad_(False).eval()


@torch.inference_mode()
def hear(ear, tok, mel, wave):
    need(wave.ndim == 1 and 1600 <= len(wave) <= 480000, "audio span")
    freq = spectrogram(F.pad(wave[None], (0, 480000 - len(wave))), mel).half()
    h = ear.model.encoder(freq)
    ids = [
        tok.token_to_id(s)
        for s in [
            "<|startoftranscript|>",
            "<|en|>",
            "<|transcribe|>",
            "<|notimestamps|>",
        ]
    ]
    past = None
    result = []
    scores = []
    for i in range(78):
        out = ear(
            encoder_outputs=h,
            decoder_input_ids=torch.tensor([ids], device=h.last_hidden_state.device),
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        prob = out.logits[0, -1].float().softmax(0)
        nxt = int(prob.argmax())
        if nxt >= tok.token_to_id("<|endoftext|>"):
            break
        result.append(nxt)
        scores.append(float(prob[nxt]))
        ids = [nxt]
    return tok.decode(result).strip(), scores


def probe(dest):
    root = source()
    ear = load_ear(read(root / "config.json"), load_file(root / "model.safetensors"))
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    mel = filterbank().cuda()
    result = []
    for name in [
        FLOW / "duplex/interrupt.wav",
        FLOW / "duplex/turn2.wav",
        *sorted(
            (FLOW.parent.parent / "outputs/DorySense-196/media").glob("voice?.wav")
        ),
    ]:
        w = torch.tensor(mono(name), device="cuda")
        start = time.monotonic()
        text, conf = hear(ear, tokenizer, mel, w)
        log(name.name, text, time.monotonic() - start)
        result.append(dict(file=name.name, text=text, scores=conf))
    write(dest, result)


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
