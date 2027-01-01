"""Try a second, larger beam on every miss. Never use the actual depth in planning."""

from check_games197 import *


@torch.no_grad()
def deeper(block, bank, dest):
    rows = read(WORLD / "scores/cube.json")["rows"]
    g = Game("cube")
    detail = []
    summary = {}
    data = cases(g)
    for key in ["beam", "simple", "random"]:
        kept = 0
        won = 0
        nodes = 0
        optimal = 0
        for idx, r in enumerate(rows):
            need(
                r["board"] == data["held"][idx].tolist()
                and r["depth"] == int(data["depth"][idx]),
                "case mismatch",
            )
            if r["depth"] <= g.train:
                continue
            first = r["results"][key]
            seq = first["path"]
            nodes += first["expanded"]
            n = 0
            if seq is None:
                rng = np.random.default_rng(919776 + idx)
                fn = {
                    "beam": lambda x: (
                        bank["cube"](block, torch.tensor(x, device="cuda"))
                        .cpu()
                        .numpy()
                    ),
                    "simple": g.heuristic,
                    "random": lambda x: rng.random(len(x)),
                }[key]
                seq, n = solve(g, data["held"][idx], fn, 64)
                nodes += n
                won += seq is not None
            else:
                kept += 1
            if seq is not None:
                need(
                    replay(g, data["held"][idx], seq)[-1] == g.goal.tolist()
                    and len(seq) >= r["depth"],
                    "invalid",
                )
                optimal += len(seq) == r["depth"]
            detail.append(
                dict(
                    method=key,
                    index=idx,
                    path=seq,
                    retried=first["path"] is None,
                    extra=n,
                )
            )
        summary[key] = dict(
            first=kept, additional=won, solved=kept + won, optimal=optimal, nodes=nodes
        )
    log(summary)
    write(
        dest,
        dict(
            first_width=12,
            next_width=64,
            summary=summary,
            details=detail,
            source=sha(WORLD / "scores/cube.json"),
        ),
    )


if __name__ == "__main__":
    deeper(layer196(), models(), Path(sys.argv[1]))
