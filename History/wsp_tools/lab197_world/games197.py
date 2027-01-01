"""Reversible puzzle mechanics. Inference receives only the current state and allowed actions."""

from base197 import *
from itertools import product
import numpy as np


def stickers():
    return [(pos, axis) for pos in product([-1, 1], repeat=3) for axis in range(3)]


def cube_actions():
    space = stickers()
    actions = []
    names = []
    for k, face in enumerate("RUF"):
        u, v = (k + 1) % 3, (k + 2) % 3
        dst = []
        for p, axis in space:
            s = list(p)
            if s[k] == 1:
                s[u] = p[v]
                s[v] = -p[u]
                if axis != k:
                    axis = u if axis == v else v
            dst.append(space.index((tuple(s), axis)))
        perm = np.argsort(dst)
        actions.extend([perm, perm[perm], np.argsort(perm)])
        names.extend([face, face + "2", face + "'"])
    return names, np.stack(actions)


class Game:
    def __init__(self, name):
        self.name = name
        if name == "cube":
            self.goal = np.array(
                [k * 2 + (p[k] < 0) for p, k in stickers()], dtype=np.uint8
            )
            self.moves, self.perm = cube_actions()
            self.labels = 6
            self.train = 5
            self.far = 7
            self.budget = 10
        elif name == "slide":
            self.goal = np.array([1, 2, 3, 4, 5, 6, 7, 8, 0], dtype=np.uint8)
            self.moves = ["up", "right", "down", "left"]
            self.labels = 9
            self.train = 17
            self.far = 20
            self.budget = 30
        elif name == "lights":
            self.goal = np.zeros(16, dtype=np.uint8)
            self.moves = [chr(65 + i // 4) + str(1 + i % 4) for i in range(16)]
            self.mask = np.array(
                [
                    [abs(i // 4 - j // 4) + abs(i % 4 - j % 4) <= 1 for j in range(16)]
                    for i in range(16)
                ],
                dtype=np.uint8,
            )
            self.labels = 2
            self.train = 5
            self.far = 7
            self.budget = 10
        else:
            raise ValueError("invalid puzzle")

    def next(self, x):
        if self.name == "cube":
            return x[:, self.perm], np.ones((len(x), 9), bool)
        if self.name == "lights":
            return x[:, None] ^ self.mask[None], np.ones((len(x), 16), bool)
        row = np.arange(len(x))[:, None]
        act = np.arange(4)[None, :]
        ids = (x == 0).argmax(1)[:, None]
        other = ids + np.array([-3, 1, 3, -1])
        legal = (
            (other >= 0)
            & (other < 9)
            & ((abs(other % 3 - ids % 3) + abs(other // 3 - ids // 3)) == 1)
        )
        other = np.where(legal, other, ids)
        out = np.repeat(x[:, None], 4, axis=1)
        out[row, act, ids] = x[row, other]
        out[row, act, other] = 0
        return out, legal

    def heuristic(self, x):
        if self.name == "slide":
            coord = (x.astype("int32") - 1) % 9
            loc = np.arange(9)
            return (
                (abs(loc // 3 - coord // 3) + abs(loc % 3 - coord % 3)) * (x > 0)
            ).sum(-1)
        return (x != self.goal).sum(-1)


def step_independent(name, state, move):
    # Validator uses cross products for physical turns and explicit board operations for the other games.
    s = state.copy()
    if name == "cube":
        k = "RUF".index(move[0])
        normal = np.eye(3, dtype=int)[k]
        space = stickers()
        mapping = {e: i for i, e in enumerate(space)}
        for _ in range({"'": 3, "": 1, "2": 2}[move[1:]]):
            out = s.copy()
            for i, (p, ax) in enumerate(space):
                if p[k] < 0:
                    continue
                at = tuple((np.cross(np.array(p), normal) + normal).tolist())
                a = np.eye(3, dtype=int)[ax]
                target = int(np.abs(np.cross(a, normal) + normal * a[k]).argmax())
                out[mapping[(at, target)]] = s[i]
            s = out
    elif name == "slide":
        y, x = divmod(s.index(0), 3)
        yy, xx = dict(
            up=(y - 1, x), down=(y + 1, x), right=(y, x + 1), left=(y, x - 1)
        )[move]
        need(0 <= yy < 3 and 0 <= xx < 3, "illegal slide")
        i = 3 * yy + xx
        s[y * 3 + x] = s[i]
        s[i] = 0
    else:
        y = ord(move[0]) - 65
        x = int(move[1]) - 1
        for yy, xx in [(y, x), (y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]:
            if 0 <= yy < 4 and 0 <= xx < 4:
                s[yy * 4 + xx] ^= 1
    return s


def table(g):
    visited = {g.goal.tobytes()}
    layers = [g.goal[None]]
    for i in range(g.far):
        unseen = []
        for part in np.array_split(layers[-1], max(1, len(layers[-1]) // 4096)):
            states, ok = g.next(part)
            for state in states[ok]:
                code = state.tobytes()
                if code not in visited:
                    visited.add(code)
                    unseen.append(state)
        need(unseen, "no states available at this depth")
        layers.append(np.stack(unseen))
    return layers


def prepare(dest):
    dest.mkdir()
    for j, name in enumerate(["cube", "slide", "lights"]):
        g = Game(name)
        layers = table(g)
        rng = np.random.default_rng(19671 + j)
        train = []
        labels = []
        test = []
        depth = []
        hold = []
        for d, x in enumerate(layers):
            rng.shuffle(x)
            n = (
                min(32, len(x) // 3)
                if d in [g.train - 1, g.train, g.far - 1, g.far]
                else 0
            )
            if n:
                test.extend(x[:n])
                depth.extend([d] * n)
            if d <= g.train:
                train.extend(x[n:])
                labels.extend([d] * (len(x) - n))
        need(not set(map(bytes, train)).intersection(map(bytes, test)), "leakage")
        file = dest / (name + ".npz")
        with file.open("xb") as f:
            np.savez(f, x=train, y=labels, held=test, depth=depth)
        write(
            dest / (name + ".json"),
            dict(
                counts=list(map(len, layers)),
                train=len(train),
                test=len(test),
                digest=sha(file),
                code=sha(__file__),
            ),
        )
        log(name, list(map(len, layers)), len(train), len(test))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
