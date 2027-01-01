"""Standalone public-data scaling trial. Requires a CUDA GPU and Hugging Face model downloads."""

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

MODELS = {
    "large": "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
    "xl": "7d6315df2c2fb742f0f5b556879d730926ca9001",
    "xxl": "ae7c9136adc7555eeccc78cdd960dfd60fb346ce",
}
# The first eight requests per topic are fit, the last eight are evaluation.
TOPICS = [
    "play a song|skip this track|pause the album|next tune|resume the music|put on some jazz|show the playlist|shuffle my songs|let me hear a waltz|repeat the chorus|put on Beethoven|choose a different band|let the record spin|queue up a symphony|start my favorite ballad|stop the melody",
    "forecast for today|will it rain|check the temperature outside|how windy is it|any chance of snow|what is the weather like|tell me the humidity|what is the forecast for Friday|when will the fog lift|do I need an umbrella|will the storm pass|how warm will tomorrow be|can I expect sunshine|is there frost overnight|are the skies clear|when will the clouds go away",
    "find a route to the station|navigate home|show driving directions to town|which road goes to the park|plot a route|guide me to school|show a map|fastest path to the airport|how do I get to my hotel|where should I turn for the beach|avoid toll roads on my trip|take me to the river|plan a detour around traffic|send me the way to the gallery|which exit gets me downtown|how far is the next fuel stop",
    "set an alarm for eight|wake me at six|cancel my alarm|start a five minute timer|set a countdown|add another alarm|stop the timer|remind me in a minute|give me a wake up call|start a stopwatch|snooze for ten minutes|sound a buzzer in an hour|let me sleep until noon|how much time is left on the clock|ring at seven tomorrow|restart the countdown",
    "add milk to the shopping list|buy some bread|what is in my cart|order more rice|add apples to my basket|empty the basket|purchase a new towel|order soap|put carrots on my grocery list|how much does this cost|proceed to checkout|place an order for batteries|remove pears from the cart|restock my cereal|can I get this at the store|choose a cheaper brand",
    "turn on the lights|make the bedroom brighter|switch off the lamp|dim the room|change the light color|turn the bulbs blue|turn off the kitchen lights|brighten the desk lamp|illuminate the stairs|darken the hallway|set the chandelier to low|make the porch glow|reduce the brightness in here|let there be light|set the ceiling fixture to yellow|switch on the nightlight",
    "translate hello to French|say this in German|convert this phrase to English|what does hola mean|translate the sentence|give me the Spanish translation|how do you say thanks in Dutch|translate into Japanese|what is the Italian word for chair|render my text in Portuguese|say goodbye in Polish|express this in another language|give the meaning in English|how would this sound in Greek|write that in Chinese|turn this paragraph into Korean",
    "tell me a joke|make me laugh|say something funny|tell a silly story|give me a pun|another joke please|tell me a knock knock joke|share a funny anecdote|give me a one liner|try some comedy|have you heard any good gags|cheer me up with humor|tell a funny tale|give me your best punchline|make me giggle|entertain us with a witty remark",
]
FIT = ["Return the routing digit. Request: ", "Which numeric channel handles this? "]
TEST = [
    "Return the routing digit. Request: ",
    "Give me the department number for: ",
    "Classify the user's intent using a one-digit ID. ",
]
MAPS = ["12345678", "83746152", "56481723", "37258416"]


def dataset(train):
    seg = slice(0, 8) if train else slice(8, 16)
    return [
        (p + t, i)
        for p in (FIT if train else TEST)
        for i, topic in enumerate(TOPICS)
        for t in topic.split("|")[seg]
    ]


def solve(x, y, lam):
    a = x.double()
    gram = a @ a.T + lam * torch.eye(len(x), device=a.device)
    return (a.T @ torch.linalg.solve(gram, y.double())).float()


@torch.inference_mode()
def evaluate(model, tok, chunk=16):
    dev = next(model.parameters()).device
    ids = [tok.encode(str(i), add_special_tokens=False) for i in range(1, 9)]
    if any(len(i) != 1 for i in ids):
        raise ValueError("Vocabulary mismatch")
    idx = torch.tensor([k[0] for k in ids] + [model.config.eos_token_id], device=dev)

    def encode(rows):
        batch = tok([r[0] for r in rows], padding=True, return_tensors="pt").to(dev)
        hidden = model.encoder(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        return (
            hidden,
            batch.attention_mask,
            F.normalize((hidden.float() * mask).sum(1) / mask.sum(1), dim=1),
        )

    train = dataset(True)
    labels = torch.tensor([i for p, i in train], device=dev)
    xs = []
    es = []

    def tap(module, args):
        xs.append(args[0].float().clone())

    hook = model.lm_head.register_forward_pre_hook(tap)
    try:
        for start in range(0, len(train), chunk):
            rows = train[start : start + chunk]
            h, m, e = encode(rows)
            es.append(e)
            code = idx[labels[start : start + chunk]]
            inp = torch.stack([torch.full_like(code, model.config.decoder_start_token_id), code], 1)
            model(
                encoder_outputs=BaseModelOutput(last_hidden_state=h),
                attention_mask=m,
                decoder_input_ids=inp,
                use_cache=False,
            )
    finally:
        hook.remove()
    emb = torch.cat(es)
    center = emb.mean(0)
    cls = solve(emb - center, F.one_hot(labels, 8).float() - 1 / 8, 0.1)
    cls /= ((emb - center) @ cls).norm(dim=1).median().clamp_min(1e-6)
    phase = solve(torch.cat(xs).flatten(0, 1), torch.eye(2, device=dev).repeat(len(train), 1), 0.01)
    test = dataset(False)
    choices = ["base"] + MAPS
    answers = {k: [] for k in choices}
    readout = []
    for start in range(0, len(test), chunk):
        rows = test[start : start + chunk]
        h, m, e = encode(rows)
        z = (e - center) @ cls
        readout += z.argmax(1).tolist()
        for mapping in choices:
            hook = None
            if mapping != "base":
                # Permute only eight output rows. The latent directions are fixed.
                order = torch.tensor([mapping.index(str(i)) for i in range(1, 9)], device=dev)
                a = (18.0 + 24.0 * z[:, order])[:, :, None] * phase[:, 0][None, None, :]
                w = torch.cat([a, 18.0 * phase[:, 1][None, None, :].expand(len(rows), 1, -1)], 1)

                def edit(mod, args, out):
                    diff = torch.bmm(args[0].float(), w.transpose(1, 2))
                    return out.index_add(-1, idx, diff.to(out.dtype))

                hook = model.lm_head.register_forward_hook(edit)
            try:
                gen = model.generate(
                    encoder_outputs=BaseModelOutput(last_hidden_state=h),
                    attention_mask=m,
                    max_new_tokens=6,
                    num_beams=1,
                    do_sample=False,
                )
                texts = tok.batch_decode(gen, skip_special_tokens=True)
                answers[mapping].extend(
                    t.strip()
                    if tok.eos_token_id in seq.tolist() and t.strip() in list("12345678")
                    else "-"
                    for t, seq in zip(texts, gen)
                )
            finally:
                if hook is not None:
                    hook.remove()
    summary = {}
    for mapping in MAPS:
        expected = [mapping[j] for q, j in test]
        hit = [int(a == b) for a, b in zip(answers[mapping], expected)]
        summary[mapping] = dict(
            correct=sum(hit),
            base=sum(a == b for a, b in zip(answers["base"], expected)),
            by_prompt=[sum(hit[i : i + 64]) for i in range(0, len(hit), 64)],
            predictions="".join(answers[mapping]),
        )
    return dict(
        n=len(test),
        fit=len(train),
        hidden=cls.shape[0],
        num_parameters=sum(v.numel() for v in model.parameters()),
        readout=sum(a == j for a, (q, j) in zip(readout, test)),
        base_output="".join(answers["base"]),
        programs=summary,
        parameters=cls.numel() + center.numel() + phase.numel(),
    )


def run(scale):
    name = "google/flan-t5-" + scale
    rev = MODELS[scale]
    print("WSP_LOAD", scale, flush=True)
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = (
        AutoModelForSeq2SeqLM.from_pretrained(
            name,
            revision=rev,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        .eval()
        .cuda()
    )
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    result = evaluate(model, tok)
    result.update(
        scale=scale,
        revision=rev,
        load_s=round(t - start, 2),
        eval_s=round(time.monotonic() - t, 2),
        peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        gpu=torch.cuda.get_device_name(0),
    )
    body = json.dumps(result, separators=(",", ":"))
    segments = [body[k : k + 310] for k in range(0, len(body), 310)]
    for j, chunk in enumerate(segments):
        print(f"WSP_CHUNK {scale} {j} {len(segments)} {chunk}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scales", nargs="+", choices=list(MODELS))
    args = p.parse_args()
    torch.set_num_threads(6)
    for scale in args.scales:
        try:
            run(scale)
        except Exception as exc:
            print(
                "WSP_FAILURE", scale, type(exc).__name__, str(exc).splitlines()[0][:140], flush=True
            )
        gc.collect()
        torch.cuda.empty_cache()
    print("WSP_FINISHED", flush=True)
