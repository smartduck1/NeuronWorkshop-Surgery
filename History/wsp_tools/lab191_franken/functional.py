"""Generate complete functions twice per challenge. Run only the bounded Live Surgery interpreter."""

from melded import *
from pilot import TOOLS
from code_checks import tasks, evaluate
import sys


@torch.inference_mode()
def grade(model, tok):
    qs = list(tasks(seed=191337).values())
    seq = [(item, trial) for trial in (0, 1) for item in qs]
    texts = [
        "<|im_start|>user\n"
        + ("Solve this precisely. " if trial else "")
        + item["prompt"]
        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        for item, trial in seq
    ]
    xs = [tok.encode(t, add_special_tokens=False).ids for t in texts]
    n = max(map(len, xs))
    inp = torch.tensor([[11] * (n - len(x)) + x for x in xs], device="cuda")
    mask = torch.tensor([[0] * (n - len(x)) + [1] * len(x) for x in xs], device="cuda")
    output = model.generate(
        input_ids=inp,
        attention_mask=mask,
        max_new_tokens=192,
        do_sample=False,
        pad_token_id=11,
        eos_token_id=[2, 11],
        use_cache=True,
    )
    rows = []
    for (item, trial), x in zip(seq, output[:, n:].tolist()):
        stop = next((i for i, v in enumerate(x) if v in (2, 11)), None)
        ans = tok.decode(x[:stop], skip_special_tokens=False)
        trace = []
        score = evaluate(
            item, ans, "stop" if stop is not None else "length", trace=trace
        )
        rows.append(
            dict(id=item["id"], trial=trial, answer=ans, score=score, trace=trace)
        )
    return rows


def main(folder, path):
    require(not path.exists(), "choose a fresh report")
    m, t = load(folder)
    result = dict(
        checkpoint=json.loads((folder / "experiment.json").read_bytes())["model"]
    )
    for key in ("combined", "base"):
        if key == "base":
            unextend(m, -1)
            unextend(m)
        data = grade(m, t)
        result[key] = data
        print(
            key,
            "pass",
            sum(r["score"]["ok"] is True for r in data),
            "unscored",
            sum(r["score"]["ok"] is None for r in data),
            flush=True,
        )
    result["equal"] = sum(
        a["answer"] == b["answer"] for a, b in zip(result["base"], result["combined"])
    )
    print("identical replies", result["equal"])
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:]))
