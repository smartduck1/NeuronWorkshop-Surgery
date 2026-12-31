"""Learn a cost-to-go from near-goal states. Search is blind to depths and scramble histories."""
from __future__ import annotations
import torch.nn.functional as F
from workshop_lab.mind.inner195 import Inner
from torch import nn
import numpy as np
import torch
from workshop_lab.world.games197 import step_independent

class Planner(nn.Module):

    def __init__(self, game, *, width=2560):
        super().__init__()
        self.colors = game.labels
        self.lift = nn.Sequential(nn.Linear(len(game.goal) * game.labels, 192), nn.LayerNorm(192), nn.SiLU(), nn.Linear(192, width))
        self.cost = nn.Linear(width, 1)

    def forward(self, shared, x):
        features = F.one_hot(x.long(), self.colors).float().flatten(1)
        h = Inner.cross(shared, self.lift(features))
        return self.cost(h)[:, 0]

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
        return ([], 0)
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
                return (seq, nodes)
            candidates.append(dest)
            moves.append(seq)
        if not moves:
            break
        many = np.stack(candidates)
        values = score(many)
        order = values.argsort(kind='stable')[:width]
        paths = [moves[j] for j in order]
        pool = many[order]
    return (None, nodes)

__all__ = ['Planner', 'replay', 'solve']
