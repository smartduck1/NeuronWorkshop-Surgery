"""Dory with a speech forward path sharing the existing feed-forward weights. One checkpoint, no runtime donor graphs."""

from common192 import *
from render192 import attach, formatted, char_ids, render, save_audio, torch, np
from melded import (
    physical,
    width,
    quiet,
    DoryForCausalLM,
    DoryConfig,
    DoryRotaryEmbedding,
    Tokenizer,
)
from safetensors import safe_open
import time, argparse, re


class DoryVoice(DoryForCausalLM):
    @torch.inference_mode()
    def speak(self, text, **options):
        options.setdefault("mode", "fitted")
        return render(self, self.tokenizer, self.plan, self.weights(), text, **options)

    def weights(self):
        return {k: self.get_buffer(v) for k, v in self.registry.items()}

    @torch.inference_mode()
    def respond(self, question, max_tokens=56):
        need(0 < len(question) < 1000 and 1 <= max_tokens <= 100, "prompt length")
        prompt = (
            "<|im_start|>user\n"
            + question
            + " Use one short English sentence with plain punctuation. Spell out numbers.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        ids = torch.tensor(
            [self.tokenizer.encode(prompt, add_special_tokens=False).ids],
            device=self.model.embed_tokens.weight.device,
        )
        output = self.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=11,
            eos_token_id=[2, 11],
            use_cache=True,
        )[0, len(ids[0]) :].tolist()
        need(output and output[-1] in (2, 11), "incomplete answer")
        return self.tokenizer.decode(output[:-1]).strip()

    def speak_answer(self, question, **options):
        answer = self.respond(question)
        text = answer.translate(
            str.maketrans({"’": "'", "–": "-", "—": "-", "“": '"', "”": '"'})
        )
        wave, stats = self.speak(text, **options)
        stats.update(prompt=question, answer=answer)
        return wave, stats


def load_joint(folder):
    folder = Path(folder).resolve()
    exp = read(folder / "experiment.json")
    need(
        exp["format"] == "joint192"
        and exp["extra"] == 1024
        and exp["last_width"] == 20,
        "incorrect experiment",
    )
    src = folder / "model.safetensors"
    need(
        exp["model"] == sha(src)
        and all(
            Path(k).name == k and sha(folder / k) == v
            for k, v in exp["dependencies"].items()
        ),
        "checkpoint integrity",
    )
    cfg = DoryConfig.from_pretrained(str(folder), local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = DoryVoice(cfg)
    model.model.rotary_emb = DoryRotaryEmbedding(cfg, device="cuda")
    pending = dict(model.named_parameters())
    speech = {}
    with safe_open(src, framework="pt") as f:
        meta = f.metadata()
        need(
            meta["parent"] == exp["base"] and meta["version"] == "192",
            "version mismatch",
        )
        plan = json.loads(meta["graph"])
        for raw in f.keys():
            z = f.get_tensor(raw)
            if raw.startswith("speech."):
                speech[raw] = z
                continue
            key = physical(raw)
            shape = list(pending.pop(key).shape)
            for j, n in [(0, 1024), (35, 20)]:
                if key.startswith(f"model.layers.{j}.mlp."):
                    shape[int(key.endswith("down_proj.weight"))] += n
            need(
                list(z.shape) == shape and z.dtype == torch.bfloat16,
                "invalid host entry",
            )
            mod, name = key.rsplit(".", 1)
            setattr(
                model.get_submodule(mod),
                name,
                torch.nn.Parameter(
                    z.to("cuda", dtype=torch.float16), requires_grad=False
                ),
            )
    need(not pending and len(speech) == exp["speech_keys"], "incomplete weights")
    for i, b, extra in [(0, 4, 1024), (35, 2, 20)]:
        mlp = model.model.layers[i].mlp
        width(mlp, 7168 + extra)
        quiet(mlp, b)
    model.plan = plan
    model.registry = {}
    attach(plan, speech, "cuda")
    for j, (k, w) in enumerate(speech.items()):
        name = "synthesis_" + str(j)
        model.register_buffer(name, w, persistent=True)
        model.registry[k] = name
    model.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    model.digest = exp["model"]
    model.eval()
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--ask")
    p.add_argument("--voice", type=int, choices=range(10), default=0)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--seed", type=int, default=192)
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args()
    need(not a.out.exists(), "new output directory required")
    m = load_joint(a.folder)
    start = time.monotonic()
    kwargs = dict(steps=a.steps, seed=a.seed, speed=a.speed, voice=a.voice)
    y, row = m.speak(a.text, **kwargs) if a.text else m.speak_answer(a.ask, **kwargs)
    row.update(seconds=time.monotonic() - start, model=m.digest, file="output.wav")
    a.out.mkdir(parents=True)
    save_audio(a.out / "output.wav", y)
    write(a.out / "panel.json", [row])
    print(row["text"], row["duration"], row["operations"])


if __name__ == "__main__":
    main()
