"""Build and train a tiny recurrent network, then interrupt only selected writes."""

from pathlib import Path
import json
import torch
from torch import nn
from .feedback import Edge, intervene, paired_changes


def demo(folder):
    folder = Path(folder)
    folder.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(204)

        class Cell(nn.Module):
            def __init__(self):
                super().__init__()
                self.read = nn.Linear(18 + 12, 26)
                self.write = nn.Linear(26, 18, bias=False)

            def forward(self, x, z):
                return z + 0.5 * self.write(torch.tanh(self.read(torch.cat([x, z], 1))))

        cells = nn.ModuleList([Cell(), Cell(), Cell()])
        head = nn.Linear(18, 5)

        def run(x):
            state = x.new_zeros(len(x), 18)
            for visit in range(2):
                for cell in cells:
                    state = cell(x, state)
            return head(state)

        def batch(n):
            a = torch.randint(5, (n,))
            b = (a + torch.randint(1, 5, (n,))) % 5
            z = (
                torch.nn.functional.one_hot(torch.stack([a, b], 1), 5)
                .float()
                .flatten(1)
            )
            rule = torch.eye(2).repeat(n, 1)
            x = torch.cat(
                [(z + 0.15 * torch.randn_like(z)).repeat_interleave(2, 0), rule], 1
            )
            return x, torch.stack([a, b], 1).flatten()

        opt = torch.optim.AdamW([*cells.parameters(), *head.parameters()], lr=0.014)
        for j in range(140):
            x, y = batch(48)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(run(x), y).backward()
            opt.step()
        cells.eval()
        head.eval()
        x, y = batch(100)
        edges = {
            i: Edge(c.write, 18, torch.eye(8), c.write.weight[:, 18:].detach().T)
            for i, c in enumerate(cells)
        }
        with torch.no_grad():
            base = run(x).argmax(1)
            with intervene(edges, 2) as obs:
                assert torch.equal(run(x).argmax(1), base)
            report = {}
            for name, action, tags in [
                ("early", "cut", [(0, 0)]),
                ("feedback", "cut", [(2, 0)]),
                ("exchange", "swap", [(2, 0)]),
                ("both", "cut", [(i, v) for i in edges for v in range(2)]),
            ]:
                with intervene(edges, 2, action=action, targets=tags) as altered:
                    z = run(x).argmax(1)
                result = paired_changes(base, z, y)
                result["second_entry_change"] = float(
                    (obs[0, 1] - altered[0, 1]).norm(dim=1).mean()
                )
                report[name] = result
                print(
                    name,
                    result["before"],
                    result["after"],
                    "changed",
                    result["changed"],
                )
            if not torch.equal(run(x).argmax(1), base):
                raise ValueError("restoration failed")
        (folder / "feedback.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
