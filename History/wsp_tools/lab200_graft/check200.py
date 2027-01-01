"""Retention tests on text, teacher-forced arithmetic and complete generated code."""

from splice200 import *
import random


def unrelated(tok):
    rng = random.Random(20093)
    snippets = [
        "class Entry:\n    def __init__(self, tree):\n        self.tree = tree\n",
        "Describe a star moving at nearly the speed of light. Include the frame of reference.",
        "Given empty arrays, return a stable permutation of the indices.",
        "Choose the odd one out. Which two items share an edge in the projected drawing?",
        "이 시간에 열린 약국을 찾고 있습니다. この列車は新宿駅に止まりますか？",
        "Necesito comprar un billete para la próxima semana. هل يمكنك مساعدتي في العثور على المحطة؟",
        "Find the words that bind the two clauses, then translate the letter into French.",
        "fn shared(x: &mut [u64]) { x.rotate_left(1); } // Test this function.",
        "There are four shelves with five boxes per shelf. We remove two boxes.",
        "How is the tide changing at dawn? A heavy wind passes over the reef.",
        "Answer in one word. Look to the left or right and tell me which photograph shows the vehicle.",
        "Can you play the sound back more slowly? I want to recognize the melody.",
        "?! /< )(* 0x4FFFFFFF ### ... @user abcΔβ⚙ çà et là.\n\n",
    ]
    return text_batches(
        tok,
        [
            rng.choice(snippets)
            + " "
            + str(rng.randrange(-10000, 10000))
            + " "
            + rng.choice(snippets)
            for _ in range(160)
        ],
    )


@torch.no_grad()
def maths(m, tok):
    rng = random.Random(23774)
    rows = []
    for i in range(96):
        a, b = rng.randrange(1, 60), rng.randrange(1, 15)
        sym, n = [("+", a + b), ("-", a - b), ("*", a * b)][i % 3]
        q = f"How much is {a} {sym} {b}? Respond with just the number."
        prefix = (
            "<|im_start|>user\n"
            + q
            + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        x, y = [tok.encode(z, add_special_tokens=False).ids for z in (prefix, str(n))]
        rows.append((q, x, y))
    n = max(len(x) + len(y) for _, x, y in rows)
    z = torch.tensor([(x + y + [11] * n)[:n] for _, x, y in rows], device="cuda")
    out = []
    for j, vals in enumerate(z.split(16)):
        h = m.model(input_ids=vals, use_cache=False).last_hidden_state
        seq = rows[j * 16 : (j + 1) * 16]
        zq = torch.cat(
            [v[len(x) - 1 : len(x) + len(y) - 1] for v, (_, x, y) in zip(h, seq)]
        )
        ps = m.lm_head(zq).argmax(1).cpu().split([len(y) for _, _, y in seq])
        for (q, _, y), p in zip(seq, ps):
            out.append(
                dict(q=q, tokens=y, prediction=p.tolist(), correct=p.tolist() == y)
            )
    return out


def guard(m, tok, path, with_code=True):
    xs = unrelated(tok)
    g = capture(m, xs, [], True, 6, True)
    mth = maths(m, tok)
    out = dict(words=g["ids"].tolist(), math=mth)
    log(path.name, "arithmetic prefix", sum(x["correct"] for x in mth), "of", len(mth))
    if with_code:
        from functional import grade

        out["functions"] = grade(m, tok)
        log("code", sum(r["score"]["ok"] is True for r in out["functions"]))
    write(path, out)
    return out


def compare(a, b):
    w, z = [torch.tensor(q["words"]) for q in (a, b)]
    scores = dict(top1_changes=int(w.ne(z).sum()), positions=len(w))

    def metrics(before, after):
        return dict(
            total=len(before),
            parent=sum(before),
            candidate=sum(after),
            gained=sum(y and not x for x, y in zip(before, after, strict=True)),
            lost=sum(x and not y for x, y in zip(before, after, strict=True)),
        )

    scores["math_prefix"] = metrics(
        *[[r["correct"] for r in q["math"]] for q in (a, b)]
    )
    if "functions" in a:
        scores["code"] = metrics(
            *[[r["score"]["ok"] is True for r in q["functions"]] for q in (a, b)]
        )
        scores["code"]["identical"] = sum(
            r["answer"] == s["answer"]
            for r, s in zip(a["functions"], b["functions"], strict=True)
        )
    return scores


def test(checkpoint, out):
    out.mkdir()
    m, tok = load_host(PARENT200)
    before = guard(m, tok, out / "before.json")
    edit = patch(checkpoint)
    journal = operate(m, edit)
    after = guard(m, tok, out / "after.json")
    restore(m, journal)
    metrics = compare(before, after)
    log(metrics)
    write(out / "retention.json", metrics)


if __name__ == "__main__":
    test(*map(Path, sys.argv[1:]))
