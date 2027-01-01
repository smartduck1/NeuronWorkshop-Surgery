"""Minimum-norm rewrite. Use whole question subspaces, preserve all winning future-color directions, freeze prior loss directions. No labels or question table at inference."""

from rescue197 import *


def final_questions():
    return [
        [
            "Which hue do you see in front of you now?",
            "Which side color faces the camera before anything moves?",
            "Name the color in front at the outset.",
            "Before this rotation starts, which color is nearest you?",
            "What is the original front-facing color?",
        ],
        [
            "Which face color ends up pointing at the camera?",
            "When it finishes moving, which hue will you see in front?",
            "After the indicated turn what color is facing us?",
            "Which colored side is nearest you at the finish?",
            "What front color do you expect after this move?",
        ],
        [
            "Which sound category is represented?",
            "Is this recorded speech, sound or music?",
            "How would you classify this audio clip?",
        ],
        [
            "Say the command that you hear.",
            "What did the speaker instruct you to do?",
            "Identify the word spoken in the recording.",
        ],
    ]


def minimum(d, a, b):
    x = torch.cat([a, b]).double()
    rhs = torch.cat(
        [
            torch.zeros(len(a), len(d), device=x.device, dtype=x.dtype),
            b.double() @ d.double().T,
        ]
    )
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    keep = s > s.max() * 1.0e-8
    update = ((rhs.T @ u[:, keep] / s[keep]) @ v[keep]).to(d.dtype)
    err = float((x @ update.double().T - rhs).abs().max())
    need(err < 2e-5, "infeasible protection")
    return update, err


@torch.no_grad()
def run(m, out):
    out.mkdir()
    root = WORLD / "rescue"
    old = read(root / "lock.json")
    path = root / "edit.safetensors"
    need(sha(path) == old["digest"] and old["parent"] == m.digest, "wrong branch")
    delta = load_file(path, device="cuda")["delta"]
    observed = read(root / "independent.json")
    keep = set(old["retained"]) | {
        z["question"] for z in observed if z["wins"] and not z["losses"]
    }
    freeze = (set(old["protected"]) | {z["question"] for z in observed}) - keep
    final = final_questions()
    need(
        not set(sum(final, [])).intersection(
            keep | freeze | set(sum(read(SITE / "guarded/lock.json")["training"], []))
        ),
        "repeated question",
    )

    def matrix(texts):
        return torch.cat(
            [F.normalize(question(m, q)[0][:, -1].float()) * 32 for q in sorted(texts)]
        )

    change, err = minimum(delta, matrix(freeze), matrix(keep))
    save_file({"delta": change.contiguous().cpu()}, out / "edit.safetensors")
    write(
        out / "lock.json",
        dict(
            parent=m.digest,
            parameter=PARAM,
            edit=sha(out / "edit.safetensors"),
            relative=float(change.norm() / m.get_parameter(PARAM).norm()),
            rank=int(torch.linalg.matrix_rank(change)),
            error=err,
            keep=sorted(keep),
            freeze=sorted(freeze),
            final=final,
            script=sha(__file__),
            rule="research only if any previously correct trial fails",
        ),
    )
    assess(m, change, out)
    # Disjoint post-lock question panel over the same inputs for a direct comparison of language effects.
    xs, answers = panel(m, "independent")
    results = []
    for j, group in enumerate(final):
        for q in group:
            before = utter(m, q, xs[j])
            with temporary(m, PARAM, change):
                after = utter(m, q, xs[j])
            gold = answers[j]
            a = [x == g for x, g in zip(before, gold)]
            b = [x == g for x, g in zip(after, gold)]
            results.append(
                dict(
                    prompt=q,
                    task=j,
                    n=len(a),
                    before=sum(a),
                    after=sum(b),
                    lost=[i for i in range(len(a)) if a[i] and not b[i]],
                    gained=[i for i in range(len(a)) if b[i] and not a[i]],
                    before_words=before,
                    after_words=after,
                    truth=gold,
                )
            )
    recovered = sum(
        sum(z["edited"][i] == z["truth"][i] for i in o["losses"])
        for z, o in zip(read(out / "independent.json"), observed, strict=True)
    )
    write(
        out / "novel.json",
        dict(
            results=results,
            recovered=recovered,
            eligible=read(out / "metrics.json")["eligible"]
            and all(not z["lost"] for z in results),
        ),
    )
    log(
        "restored",
        recovered,
        "new",
        sum(z["before"] for z in results),
        sum(z["after"] for z in results),
        sum(len(z["lost"]) for z in results),
    )


if __name__ == "__main__":
    run(load_sense(), Path(sys.argv[1]))
