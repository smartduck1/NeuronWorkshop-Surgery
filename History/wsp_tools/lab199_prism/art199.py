from load199 import *
from paint193 import save_image

BRIEFS = [
    "A serene mountain lake at sunset in warm orange, sun on the left.",
    "Imagine a distant ringed planet in cold cyan hovering on the right.",
    "Dream of a violet spiral of luminous ribbons, with a glow in the middle.",
    "A peaceful lake at dawn with icy blue peaks and light on the right.",
    "Picture an amber planet with golden rings on the left.",
    "Paint a pink vortex above a reflected mountain lake.",
    "A cold teal spiral flowing on the left.",
    "A violet planet floating in the middle of a purple sky.",
    "A bright orange swirl toward the right.",
]


@torch.inference_mode()
def compose(m):
    prompt = "<|im_start|>system\nWrite one short original visual description in English. Only the sentence.<|im_end|>\n<|im_start|>user\nInvent a place from a dream. Choose a mountain lake, a ringed planet or a spiral of light. Pick its colors and describe where the light is. Surprise me in twenty words.<|im_end|>\n<|im_start|>assistant\n<think></think>"
    ids = torch.tensor(
        [m.tokenizer.encode(prompt, add_special_tokens=False).ids], device="cuda"
    )
    y = m.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=True,
        max_new_tokens=52,
        do_sample=True,
        top_p=0.9,
        temperature=0.75,
        pad_token_id=11,
        eos_token_id=[2, 11],
    )
    return m.tokenizer.decode(
        y[0, len(ids[0]) :].tolist(), skip_special_tokens=True
    ).strip()


@torch.inference_mode()
def run(m, out):
    out.mkdir()
    records = []
    torch.manual_seed(774031)
    for i in range(len(BRIEFS) + 2):
        q = BRIEFS[i] if i < len(BRIEFS) else compose(m)
        rgb, info = m.dream(q, 774031 + i)
        name = f"frame{i:02}.png"
        save_image(rgb, out / name)
        if i == 1:
            again, _ = m.dream(q, 774031 + i)
            alt, _ = m.dream(q, 781231 + i)
            info["repeat_max"] = float((again - rgb).abs().max())
            info["seed_mae"] = float((alt - rgb).abs().mean())
            save_image(alt, out / "alternative.png")
        info.update(
            file=name,
            author="research brief" if i < len(BRIEFS) else "Dory",
            sha=sha(out / name),
        )
        log(name, q, [round(v, 2) for v in info["code"]])
        records.append(info)
    write(out / "paintings.json", records)
