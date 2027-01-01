"""Learn a cost-to-go from near-goal states. Search is blind to depths and scramble histories."""

from base197 import *
from links196 import *
from games197 import Game, step_independent

KINDS = ["cube", "slide", "lights"]


class Planner(nn.Module):
    def __init__(self, game):
        super().__init__()
        self.colors = game.labels
        self.lift = nn.Sequential(
            nn.Linear(len(game.goal) * game.labels, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 2560),
        )
        self.cost = nn.Linear(2560, 1)

    def forward(self, shared, x):
        features = F.one_hot(x.long(), self.colors).float().flatten(1)
        h = Inner.cross(shared, self.lift(features))
        return self.cost(h)[:, 0]


def cases(g):
    file = WORLD / "games" / (g.name + ".npz")
    need(sha(file) == read(file.with_suffix(".json"))["digest"], "changed puzzle set")
    return np.load(file)


def learn(folder, steps):
    folder.mkdir()
    torch.manual_seed(21071)
    shared = layer196()
    write(
        folder / "protocol.json",
        dict(
            parent=read(SENSE / "experiment.json")["model"],
            seed=21071,
            code=sha(__file__),
            steps=steps,
            selection="fixed final update",
            games={k: sha(WORLD / "games" / (k + ".npz")) for k in KINDS},
        ),
    )
    bank = {}
    for label in KINDS:
        g = Game(label)
        d = cases(g)
        x = torch.tensor(d["x"], device="cuda")
        y = torch.tensor(d["y"], device="cuda", dtype=torch.float)
        net = Planner(g).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0014)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, steps, eta_min=0.00006
        )
        weights = (
            (y.bincount() if not y.is_floating_point() else y.long().bincount())
            .float()
            .pow(-0.52)[y.long()]
        )
        batches = torch.multinomial(weights, 96 * steps, replacement=True).view(
            steps, 96
        )
        start = tick()
        for i in range(steps):
            ix = batches[i]
            pred = net(shared, x[ix])
            loss = F.smooth_l1_loss(pred, y[ix], beta=0.6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            if (i + 1) % 500 == 0:
                log(label, i + 1, float(loss.detach()), tick() - start)
        bank.update({label + "." + k: v.cpu() for k, v in net.state_dict().items()})
    save_file(bank, folder / "weights.safetensors")
    write(
        folder / "lock.json",
        dict(
            weights=sha(folder / "weights.safetensors"),
            parent=read(SENSE / "experiment.json")["model"],
        ),
    )


def replay(g, x, path):
    s = x.tolist()
    states = [s]
    for move in path:
        s = step_independent(g.name, s, move)
        states.append(s)
    return states


@torch.no_grad()
def solve(g, x, score, width):
    pool = x[None]
    paths = [[]]
    visited = {x.tobytes()}
    nodes = 0
    if np.array_equal(x, g.goal):
        return [], 0
    for step in range(g.budget):
        children, legal = g.next(pool)
        candidates = []
        moves = []
        for i, j in zip(*np.where(legal)):
            dest = children[i, j]
            key = dest.tobytes()
            if key in visited:
                continue
            visited.add(key)
            nodes += 1
            seq = paths[i] + [g.moves[j]]
            if key == g.goal.tobytes():
                return seq, nodes
            candidates.append(dest)
            moves.append(seq)
        if not moves:
            break
        many = np.stack(candidates)
        values = score(many)
        order = values.argsort(kind="stable")[:width]
        paths = [moves[j] for j in order]
        pool = many[order]
    return None, nodes


def evaluate(block, models, out):
    out.mkdir()
    for name in KINDS:
        net = models[name]
        game = Game(name)
        data = cases(game)
        rows = []

        def score(x):
            return net(block, torch.tensor(x, device="cuda")).cpu().numpy()

        for index, (state, optimal) in enumerate(zip(data["held"], data["depth"])):
            result = {}
            rng = np.random.default_rng(919776 + index)
            for condition, fn, k in [
                ("single", score, 1),
                ("beam", score, 12),
                ("simple", game.heuristic, 12),
                ("random", lambda x: rng.random(len(x)), 12),
            ]:
                path, n = solve(game, state, fn, k)
                if path is not None:
                    checked = replay(game, state, path)
                    need(
                        checked[-1] == game.goal.tolist() and len(path) >= optimal,
                        "invalid solution",
                    )
                result[condition] = dict(path=path, expanded=n)
            rows.append(
                dict(
                    index=index,
                    depth=int(optimal),
                    board=state.tolist(),
                    results=result,
                )
            )
        overview = []
        for scope in ["near", "far"]:
            group = [r for r in rows if (r["depth"] <= game.train) == (scope == "near")]
            rec = dict(scope=scope, n=len(group))
            for key in ["single", "beam", "simple", "random"]:
                paths = [q["results"][key]["path"] for q in group]
                rec[key] = dict(
                    solved=sum(p is not None for p in paths),
                    optimal=sum(
                        p is not None and len(p) == q["depth"]
                        for p, q in zip(paths, group)
                    ),
                    nodes=sum(q["results"][key]["expanded"] for q in group),
                )
            overview.append(rec)
            log(
                name,
                scope,
                rec["n"],
                [(k, rec[k]["solved"]) for k in ["single", "beam", "simple", "random"]],
            )
        write(out / (name + ".json"), dict(summary=overview, rows=rows))


if __name__ == "__main__":
    learn(Path(sys.argv[1]), int(sys.argv[2]))
