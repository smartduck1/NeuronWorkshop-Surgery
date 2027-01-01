"""Routes from the integrated checkpoint. No training corpus or future target access."""

from base197 import *
from load196 import *
from echo197 import Fall, Temporal, revise, to_wave
from live197 import Motion, inputs, small
from plan197 import KINDS, Game, Planner, solve, replay
import numpy as np
from torch import nn
from transfer197 import Future, Transport, context
from revise197 import Revision


class DoryWorld(DorySense):
    @torch.no_grad()
    def imagine_drop(self, observations, method="revision"):
        layer = self.model.layers[19]
        need(
            method in ["future", "transport", "revision"] and hasattr(layer, method),
            "RGB checkpoint required",
        )
        x = torch.as_tensor(observations, device=layer.mlp.up_proj.weight.device)
        need(
            x.ndim == 5 and x.shape[1:] == (11, 72, 128, 3) and x.dtype == torch.uint8,
            "Expected N x 11 x 72 x 128 x 3 RGB uint8",
        )
        h = context(layer.mlp, layer.soundfall, layer.temporal, x)
        if method == "revision":
            a = layer.future(layer.mlp, x, h)
            b = layer.transport(layer.mlp, x, h)
            return layer.revision(x, a, b, h)[0]
        return getattr(layer, method)(layer.mlp, x, h)

    @torch.no_grad()
    def anticipate(self, observations, refine=True, audio=True):
        layer = self.model.layers[19]
        x = torch.as_tensor(observations, device=layer.mlp.up_proj.weight.device)
        need(
            x.ndim == 5
            and x.shape[2:] == (72, 128, 3)
            and x.shape[1] in [6, 9, 11]
            and x.dtype == torch.uint8,
            "Expected N x (6,9,11) x 72 x 128 x 3 RGB uint8",
        )
        pred = layer.soundfall(layer.mlp, x)
        clock = None
        if refine:
            spec, activity, level, logits = revise(pred, layer.temporal(layer.mlp, x))
            clock = logits.softmax(1)
        else:
            spec, activity, level = pred
        return dict(
            spectrum=spec,
            activity=activity,
            level=level,
            peak_distribution=clock,
            wave=to_wave(spec) if audio else None,
        )

    @torch.no_grad()
    def watch(self, frames, mute=False):
        layer = self.model.layers[19]
        x = np.asarray(frames)
        need(
            x.shape == (9, 240, 320, 3) and x.dtype == np.uint8,
            "Expected nine 320 by 240 RGB frames at 15fps",
        )
        data = torch.tensor(
            inputs([small(q) for q in x])[None], device=layer.mlp.up_proj.weight.device
        )
        p = layer.forecast(layer.mlp, data, mute).softmax(1)[0].cpu().numpy()
        windows = self.forecast_control["regions"]
        return dict(
            activity=p.reshape(12, 16), label=windows[int(p[windows].sum(1).argmin())]
        )

    @torch.no_grad()
    def solve_board(self, kind, start, widths=(12, 64)):
        layer = self.model.layers[19]
        game = Game(kind)
        x = np.asarray(start)
        need(
            x.shape == game.goal.shape
            and np.issubdtype(x.dtype, np.integer)
            and (x >= 0).all()
            and (x < game.labels).all(),
            "invalid state",
        )
        if kind != "lights":
            need(np.array_equal(np.sort(x), np.sort(game.goal)), "wrong tile count")
        x = x.astype(np.uint8)

        def score(xs):
            return (
                layer.planning[kind](
                    layer.mlp, torch.tensor(xs, device=layer.mlp.up_proj.weight.device)
                )
                .cpu()
                .numpy()
            )

        nodes = 0
        for width in widths:
            need(
                type(width) is int and 0 < width <= 256,
                "width must be between 1 and 256",
            )
            path, n = solve(game, x, score, width)
            nodes += n
            if path is None:
                continue
            states = replay(game, x, path)
            need(states[-1] == game.goal.tolist(), "invalid replay")
            return dict(path=path, states=states, expanded=nodes, width=width)
        return dict(path=None, states=[start], expanded=nodes, width=None)


def attach_world(model, world, control):
    layer = model.model.layers[19]
    registry = {
        "planning": nn.ModuleDict({k: Planner(Game(k)) for k in KINDS}),
        "soundfall": Fall(),
        "forecast": Motion(),
        "temporal": Temporal(),
    }
    if any(k.startswith("transport.") for k in world):
        registry.update(future=Future(), transport=Transport())
    if any(k.startswith("revision.") for k in world):
        registry["revision"] = Revision()
    for key, mod in registry.items():
        weights = {
            name[len(key) + 1 :]: world.pop(name)
            for name in list(world)
            if name.startswith(key + ".")
        }
        mod.load_state_dict(weights, strict=True)
        setattr(layer, key, mod.cuda())
    need(not world, "unexpected checkpoint entries")
    model.forecast_control = control
