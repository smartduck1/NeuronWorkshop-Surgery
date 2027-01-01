"""Dory text-state conditioning for a donated music decoder, sampled synthesis and inverse likelihood scoring."""

from base194 import *
from live194 import STYLES, music_states, torch, np, F, load_file, save_file
from scipy.io import wavfile
from transformers import (
    MusicgenForConditionalGeneration,
    MusicgenForCausalLM,
    MusicgenDecoderConfig,
    EncodecModel,
    EncodecConfig,
)
from tokenizers import Tokenizer

GEN = LAB / "musicgen"
EXPECTED = "1bdc99d43eb6c775967df24b65b0a9f847c0907e95664698d93b5a1c35f5090d"
PROMPTS = [
    "slow electric blues band with expressive guitar solos and warm bass",
    "classical music, beautiful orchestral strings and grand piano, concert hall",
    "country music with acoustic guitar, banjo and a country rhythm section",
    "funky disco dance music with groovy bass, strings and four on the floor drums",
    "hip hop instrumental beat with deep sub bass, punchy kick drums and a sampled piano loop",
    "instrumental jazz trio, swinging upright bass, brushed drums and expressive jazz piano",
    "heavy metal music, distorted electric guitar riff, aggressive fast double kick drums",
    "upbeat catchy pop instrumental, bright synths and modern pop drums",
    "reggae band with offbeat guitar chords, deep dub bass and a relaxed island groove",
    "classic rock band playing electric guitars, driving bass and live rock drums",
]


def donor():
    need(sha(GEN / "model.safetensors") == EXPECTED, "donor mismatch")
    m = (
        MusicgenForConditionalGeneration.from_pretrained(
            str(GEN),
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .eval()
        .requires_grad_(False)
    )
    return m


@torch.no_grad()
def fit(dst):
    need(not dst.exists(), "new branch")
    mg = donor()
    tok = Tokenizer.from_file(str(GEN / "tokenizer.json"))
    ids = [tok.encode(t).ids for t in PROMPTS]
    n = max(map(len, ids))
    x = torch.tensor([a + [0] * (n - len(a)) for a in ids], device="cuda")
    enc = mg.text_encoder.cuda()
    y = enc(input_ids=x, attention_mask=(x != 0).long()).last_hidden_state
    y = mg.enc_to_dec_proj.cuda()(y) * (x != 0)[:, :, None]
    h = load_file(LAB / "style.safetensors", device="cuda")["music"]
    u, s, v = torch.linalg.svd(h.double(), full_matrices=False)
    # Two small shared matrices map live host states directly to cross-attention keys and values through the donor projections.
    a = (v.T / s).float()
    b = (u.T @ y.flatten(1).double()).float()
    need(float(((h @ a) @ b - y.flatten(1)).abs().max()) < 0.01, "conditioning fit")
    result = {"map.in": a.contiguous().cpu(), "map.out": b.contiguous().cpu()}
    for k, v in mg.state_dict().items():
        if k.startswith("decoder."):
            result[k] = v.detach().half().cpu().contiguous()
        if k.startswith("audio_encoder."):
            result[k] = v.detach().cpu().contiguous()
    save_file(
        result,
        dst,
        metadata={
            "donor": EXPECTED,
            "training": json.dumps(PROMPTS),
            "version": "194",
            "license": "CC-BY-NC-4.0",
        },
    )
    log("fitted", len(result), n, tuple(y.shape))


def load_parts(config, bank):
    cfg = MusicgenDecoderConfig(**config["decoder"])
    cfg._attn_implementation = "eager"
    ac = EncodecConfig(**config["audio_encoder"])
    dec = MusicgenForCausalLM(cfg).half()
    codec = EncodecModel(ac)
    for mod, prefix in [(dec, "decoder."), (codec, "audio_encoder.")]:
        mod.load_state_dict(
            {k[len(prefix) :]: v for k, v in bank.items() if k.startswith(prefix)}
        )
        mod.cuda().eval().requires_grad_(False)
    return dec, codec, bank["map.in"].cuda(), bank["map.out"].cuda()


def conditions(parts, h):
    return ((h.float() @ parts[2]) @ parts[3]).reshape(len(h), -1, 1024).half()


def waveform(codec, codes):
    return codec.decode(codes[None], [None]).audio_values[:, 0].float()


def compress(codec, audio):
    return codec.encode(audio[:, None].float(), bandwidth=2.2).audio_codes[0]


def soundfile(p, y):
    y = y.float().detach().cpu().numpy()
    need(np.isfinite(y).all() and np.std(y) > 1e-5, "bad audio")
    y = y / max(np.abs(y).max() / 0.91, 1.0e-4)
    with Path(p).open("xb") as f:
        wavfile.write(f, 32000, np.round(y * 32767).astype("<i2"))


@torch.no_grad()
def sample(parts, h, frames, seed, cfg=3.0):
    dec, codec, *_ = parts
    n = len(h)
    z = conditions(parts, h)
    context = torch.cat([z, torch.zeros_like(z)], 0)
    ids = torch.full((n, 4, frames + 4), 2048, device="cuda", dtype=torch.long)
    cache = None
    random = torch.Generator(device="cuda").manual_seed(seed)
    for i in range(frames + 3):
        x = ids[:, :, i].reshape(-1, 1).repeat(2, 1)
        out = dec(
            input_ids=x, encoder_hidden_states=context, use_cache=True, cache=cache
        )
        cache = out.cache
        cond, uncond = out.logits[:, -1].float().chunk(2)
        vals, ix = torch.topk(uncond + cfg * (cond - uncond), 200)
        choice = ix.gather(
            -1, torch.multinomial(vals.softmax(1), 1, generator=random)
        ).reshape(n, 4)
        for j in range(4):
            if 0 <= i - j < frames:
                ids[:, j, i + 1] = choice[:, j]
    music = torch.stack([ids[:, i, i + 1 : i + 1 + frames] for i in range(4)], 1)
    return waveform(codec, music), music


@torch.no_grad()
def listen(parts, h, codes):
    # Rebuild the codebook delay schedule. Score only observed symbols under every style.
    z = conditions(parts, h)
    n = len(z)
    T = codes.shape[-1]
    score = []
    for b in codes:
        src = torch.full((4, T + 4), 2048, device="cuda", dtype=torch.long)
        for k in range(4):
            src[k, k + 1 : k + 1 + T] = b[k]
        per = []
        for ctx in z.split(5):
            x = src[:, :-1].repeat(len(ctx), 1)
            out = parts[0](
                input_ids=x, encoder_hidden_states=ctx, use_cache=False
            ).logits
            out = out.view(len(ctx), 4, T + 3, -1)
            logits = torch.stack([out[:, k, k : k + T] for k in range(4)], 1)
            prob = (
                logits.float()
                .log_softmax(-1)
                .gather(-1, b[None, :, :, None].expand(len(ctx), -1, -1, 1))
                .squeeze(-1)
            )
            per.append(prob.mean((1, 2)))
        score.append(torch.cat(per))
    result = torch.stack(score)
    need(torch.isfinite(result).all(), "bad likelihood")
    return result


def quick(path):
    parts = load_parts(read(GEN / "config.json"), load_file(path))
    h = load_file("style.safetensors", device="cuda")["music"]
    t = tick()
    y, codes = sample(parts, h[[1, 5, 3]], 175, 194)
    log("sample", tick() - t, tuple(y.shape))
    for j, k in enumerate(["classical", "jazz", "disco"]):
        soundfile(path.with_name(k + ".wav"), y[j])
    log("recognition", listen(parts, h, compress(parts[1], y)).argmax(-1))


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not path.exists():
        fit(path)
    quick(path)
