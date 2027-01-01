"""Causal connections, exact prefix reuse and a batched first-order forecast for the two-pass Dory photo graph."""

from capture193 import *
from dataclasses import dataclass
from math import isfinite
import re
from safetensors.torch import load_file, save_file

TERMINAL = "answer"


def index(name):
    if name == TERMINAL:
        return 56
    if re.fullmatch("h[0-5][0-9]", name) and int(name[1:]) < 56:
        return int(name[1:])
    if name in {
        "eye",
        "p5",
        "v5",
        "v11",
        "p11",
        "v17",
        "p17",
        "v21",
        "p21",
        "v23",
        "p23",
    }:
        return -1
    raise ValueError("unknown graph port " + str(name))


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    gain: float

    def __post_init__(self):
        need(
            index(self.source) < index(self.target)
            and isfinite(self.gain)
            and 0 < abs(self.gain) <= 1,
            "a path must be finite, bounded and forward in visit order",
        )

    @property
    def id(self):
        return f"{self.source}>{self.target}@{float(self.gain)}"

    @staticmethod
    def parse(code):
        s, scale = code.split("@")
        a, b = s.split(">")
        return Edge(a, b, float(scale))


def validate(edges, weights):
    need(
        len(edges) <= 12
        and len(set((e.source, e.target) for e in edges)) == len(edges),
        "duplicate edges or over budget",
    )
    need(sum(abs(e.gain) for e in edges) <= 2.5, "combined gain limit")
    for e in edges:
        need(e.source + ".A" in weights, "missing transport for " + e.source)


def project(w, source, x, target="answer"):
    a = F.normalize(x.float() - w[source + ".center"], dim=-1)
    return (a @ w[source + ".A"]) @ w.get(target + ".write", w["write"])


def inject(states, name, w, edges):
    original = states[name]
    delta = None
    for e in edges:
        if e.target != name:
            continue
        z = project(w, e.source, states[e.source], name) * e.gain
        delta = z if delta is None else delta + z
    return original if delta is None else (original.float() + delta).to(original.dtype)


def fit(panel, features, host, out):
    from safetensors import safe_open

    need(not out.exists(), "choose new branch")
    with safe_open(features, framework="pt") as f:
        need(f.metadata()["panel"] == sha(panel), "feature mismatch")
    with safe_open(host, framework="pt") as f:
        need(f.metadata()["features"] == sha(features), "host mismatch")
        parent = f.metadata()["host"]
    f = load_file(features, device="cuda")
    h = load_file(host, device="cuda")
    data = np.load(panel)
    ix = data["split"] == 0
    labels = torch.tensor(data["label"][ix], device="cuda")
    truth = F.one_hot(labels, 10).float() - 0.10
    w = {
        "write": F.normalize(h["vocab"]),
        "ids": h["class_ids"],
        "photo_center": h["photo_center"],
    }
    # All source layers receive the same solver and target. No test-time labels.
    for key, x in {**f, **h}.items():
        if key not in f and not re.fullmatch("h[0-9][0-9]", key):
            continue
        x = x[ix].float()
        center = x.mean(0)
        x = F.normalize(x - center)
        gram = x.T @ x
        gram.diagonal().add_(0.15)
        w[key + ".A"] = torch.cholesky_solve(
            x.T @ truth, torch.linalg.cholesky(gram)
        ).contiguous()
        w[key + ".center"] = center
    need(all(torch.isfinite(z).all() for z in w.values()), "invalid factors")
    save_file(
        w,
        out,
        metadata={
            "host": parent,
            "features": sha(features),
            "panel": sha(panel),
            "version": "193",
        },
    )
    log(
        "fitted using",
        len(labels),
        "images",
        len([k for k in w if k.endswith(".A")]),
        "source ports",
    )


def orient(m, w, states, edges):
    z = states["h55"]
    # A photo readout trained solely on the final host state, always present on the photo path.
    states[TERMINAL] = F.normalize(z.float()) * 0.26 + project(w, "h55", z)
    states[TERMINAL] = inject(states, TERMINAL, w, edges)
    return F.normalize(states[TERMINAL])


def logits(m, w, states, edges):
    z = orient(m, w, states, edges)
    ids = w["ids"]
    return (z @ m.lm_head.weight[ids].float().T) * (
        m.lm_head.logit_scale[ids].float() * m.lm_head.logit_scale_factor
    )


def tokens_all(m, w, states):
    h = F.normalize(states[TERMINAL]).half()
    return torch.cat([m.lm_head(u).argmax(1) for u in h.split(32)])


def apply_at(w, states, edges, k, h):
    name = hname(k)
    states[name] = h[:, -1]
    if all(e.target != name for e in edges):
        return h
    changed = inject(states, name, w, edges)
    update = torch.cat((h[:, :-1], changed[:, None]), 1)
    states[name] = update[:, -1]
    return update


def stamp(m, w):
    return tuple(
        (id(p), p.data_ptr(), p._version) for p in (*m.parameters(), *m.buffers())
    ) + tuple((k, id(v), v.data_ptr(), v._version) for k, v in w.items())


class Replay:
    """Only immutable, deterministic evaluation inputs may be cached. A change of parameters invalidates reuse."""

    def __init__(self, m, w, data, parent=()):
        self.parent = tuple(parent)
        need(
            not torch.is_inference_mode_enabled(),
            "use ordinary eval mode to track tensor versions",
        )
        need(
            not m.training and not any(p.requires_grad for p in m.parameters()),
            "freeze host in eval mode",
        )
        self.m, self.w = m, w
        self.source = {k: v.detach().clone() for k, v in data.items()}
        self.input = media(m, self.source["eye"] - w["photo_center"]).detach()
        self.signature = stamp(m, w)
        self.kw = []
        self.history = []
        self.anchors = []
        self.base, self.z = self.full(self.parent, record=True)
        self._edge_book = self.parent
        self._key = self._cache_key()

    def _cache_key(self):
        def capture(x):
            if torch.is_tensor(x):
                return (id(x), x._version)
            if isinstance(x, (tuple, list)):
                return tuple(capture(a) for a in x)
            if isinstance(x, dict):
                return tuple((k, capture(v)) for k, v in x.items())
            return x

        return capture(
            (
                self.input,
                self.source,
                self.base,
                self.history,
                self.anchors,
                self.kw,
                self.z,
            )
        )

    def check(self):
        need(
            self._edge_book == self.parent
            and self._key == self._cache_key()
            and not self.m.training
            and self.signature == stamp(self.m, self.w),
            "stale activation tape",
        )

    @torch.no_grad()
    def full(self, edges, record=False):
        need(not record or not self.history, "make a new tape to record another parent")
        validate(edges, self.w)
        states = dict(self.source)
        hooks = []
        counter = []

        def hook(j):
            def record_layer(layer, args, kwargs, out):
                i = len(counter)
                need(j == VISITS[i], "visit drift")
                counter.append(j)
                if record:
                    need(
                        kwargs.get("cache") is None
                        and kwargs.get("shared_kv_states") is None,
                        "live KV mutation",
                    )
                    self.kw.append(kwargs.copy())
                    self.history.append(out.detach())
                h = apply_at(self.w, states, edges, i, out)
                if record and i == 7:
                    self.anchors.append(h.detach())
                return h

            return record_layer

        try:
            for j, layer in enumerate(self.m.model.layers):
                hooks.append(layer.register_forward_hook(hook(j), with_kwargs=True))
            self.m.model(inputs_embeds=self.input, use_cache=False)
        finally:
            for hook_handle in hooks:
                hook_handle.remove()
        need(counter == VISITS, "incomplete forward")
        z = logits(self.m, self.w, states, edges)
        need(torch.isfinite(z).all(), "non-finite logits")
        return states, z

    def _suffix(self, start, edges, grad=False):
        # Start from the raw output at the first affected visit. Earlier ports remain the base values.
        states = dict(self.base)
        h = self.history[start]
        if grad:
            h = h.detach().requires_grad_(True)
        trace = {}
        for k in range(start, 56):
            if k > start:
                if k in (8, 28):
                    h = self.m.model.norm(h) + anchor
                h = self.m.model.layers[VISITS[k]](h, **self.kw[k])
            h = apply_at(self.w, states, edges, k, h)
            trace[k] = h
            if k == 7:
                anchor = self.m.model.norm(h)
            elif k == start and k > 7:
                anchor = self.m.model.norm(self.anchors[0])
        z = logits(self.m, self.w, states, edges)
        return states, z, trace

    @torch.no_grad()
    def replay(self, edges):
        self.check()
        validate(edges, self.w)
        k = min([index(e.target) for e in set(self.parent) ^ set(edges)] + [56])
        if k == 56:
            states = dict(self.base)
            z = logits(self.m, self.w, states, edges)
        else:
            states, z, _ = self._suffix(k, edges)
        need(torch.isfinite(z).all(), "non-finite replay")
        return states, z, max(0, 55 - k)

    def calibrate(self, targets, physical=()):
        self.check()
        self.J = {}
        self.X = {}
        self.directions = {}
        self.responses = {}
        slots = sorted(set(index(t) for t in targets if t != TERMINAL))
        physical = set(physical)
        need(
            all(isinstance(j, int) and 1 <= j <= 34 for j in physical),
            "only regular FFN blocks 1 to 34",
        )
        need((slots or physical) and min(slots or [0]) >= 0, "invalid target")
        start = min(slots + [VISITS.index(j) - 1 for j in physical])
        with torch.enable_grad():
            taps = {j: [] for j in physical}
            handles = []
            try:
                for j in physical:
                    handles.append(
                        self.m.model.layers[j].mlp.down_proj.register_forward_hook(
                            lambda mod, args, v, key=j: taps[key].append((args[0], v))
                        )
                    )
                states, z, trace = self._suffix(start, self.parent, True)
            finally:
                for hook in handles:
                    hook.remove()
            self.X = {}
            for j, paths in taps.items():
                need(len(paths) == VISITS.count(j), "physical invocation count")
                for l, (x, v) in enumerate(paths):
                    self.X[j, l] = x.detach()
                    trace[j, l] = v
                    slots.append((j, l))
            trace[56] = states[TERMINAL]
            need(
                torch.max((z - self.z).abs()) <= 0.005, "grad path differs from forward"
            )
            slots.append(56)
            # Per-example Jacobian. No cross-example operations in the graph.
            store = {i: [] for i in slots}
            for j in range(10):
                g = torch.autograd.grad(
                    z[:, j].sum(), [trace[i] for i in slots], retain_graph=j < 9
                )
                for i, v in zip(slots, g):
                    store[i].append(
                        (v if i == 56 or isinstance(i, tuple) else v[:, -1])
                        .detach()
                        .float()
                        .clone()
                    )
            self.J = {i: torch.stack(row, 1) for i, row in store.items()}
            need(
                all(torch.isfinite(g).all() for g in self.J.values()),
                "invalid forecast derivative",
            )
            self.directions = {}
            self.responses = {}
        return float((self.z - z.detach()).abs().max())

    @torch.no_grad()
    def predict(self, programs):
        self.check()
        # Simultaneous first-order score for multiple edges. Cross terms require replay.
        need(getattr(self, "J", {}), "call calibrate first")
        output = []
        risks = []
        for edges in programs:
            validate(edges, self.w)
            z = self.z
            size = 0
            for e, sign in [(e, 1.0) for e in edges if e not in self.parent] + [
                (e, -1.0) for e in self.parent if e not in edges
            ]:
                k = index(e.target)
                src = e.source
                need(k in self.J, "calibrate all changed targets first")
                key = (src, e.target)
                if key not in self.directions:
                    self.directions[key] = project(
                        self.w, src, self.base[src], e.target
                    )
                if (k, src) not in self.responses:
                    d = self.directions[key]
                    jac = self.J[k]
                    ratio = (
                        d.norm(dim=1)
                        / self.base[e.target].float().norm(dim=1).clamp_min(1e-6)
                    ).amax()
                    self.responses[k, src] = (
                        (jac @ d[:, :, None]).squeeze(-1),
                        float(ratio),
                    )
                delta, q = self.responses[k, src]
                z = z + sign * e.gain * delta
                size += abs(e.gain) * q
            output.append(z)
            risks.append(size)
        return torch.stack(output), risks

    @torch.no_grad()
    def predict_weight(self, edit):
        self.check()
        j, r, c = edit.layer, edit.row, edit.column
        _, dw = edit.value(self.m)
        dz = torch.zeros_like(self.z)
        for i in range(VISITS.count(j)):
            need(
                hasattr(self, "X") and (j, i) in self.X,
                "calibrate the edited matrix first",
            )
            dz.add_(
                (self.J[j, i][:, :, :, r] * self.X[j, i][:, None, :, c].float()).sum(2)
                * dw
            )
        return self.z + dz

    @torch.no_grad()
    def surgery(self, edit, edges, verify=True):
        self.check()
        validate(edges, self.w)
        # Resume one visit earlier so the edited matrix is executed at every occurrence.
        start = min(
            [VISITS.index(edit.layer) - 1]
            + [index(e.target) for e in set(self.parent) ^ set(edges)]
        )
        layer = self.m.model.layers[edit.layer].mlp.down_proj
        replacement, _ = edit.value(self.m)
        original = layer.weight
        w = original.detach().clone()
        w[edit.row, edit.column] = replacement
        check = None
        try:
            layer.weight = torch.nn.Parameter(w, requires_grad=False)
            s, z, _ = self._suffix(start, edges)
            need(torch.isfinite(z).all(), "nonfinite edit")
            if verify:
                u, v = self.full(edges)
                check = parity(s, z, u, v)
        finally:
            layer.weight = original
        self.check()
        return s, z, 55 - start, check

    def cascade(self, states):
        path = []
        for k in [hname(i) for i in range(56)] + [TERMINAL]:
            before = self.base[k].float()
            after = states[k].float()
            delta = (after - before).norm(dim=1)
            path.append(
                dict(
                    relative=float((delta / before.norm(dim=1).clamp_min(1e-7)).mean()),
                    port=k,
                    physical=VISITS[index(k)] if k != TERMINAL else None,
                    mean=float(delta.mean()),
                    peak=float(delta.max()),
                    changed=int((delta > 0).sum()),
                )
            )
        return path


def parity(a, b, u, v):
    need(set(a) == set(u), "different trace keys")
    diff = max(float((a[k] - u[k]).abs().max()) for k in u)
    lg = float((v - b).abs().max())
    need(diff == 0 and lg == 0, "recompute mismatch")
    return dict(state_error=diff, logit_error=lg)


@dataclass(frozen=True)
class WeightEdit:
    layer: int
    row: int
    column: int
    delta: float

    def __post_init__(self):
        need(
            all(type(i) is int for i in (self.layer, self.row, self.column))
            and 1 <= self.layer <= 34
            and 0 <= self.row < 2560
            and 0 <= self.column < 7168
            and isfinite(self.delta)
            and 0 < abs(self.delta) <= 0.25,
            "invalid down projection edit",
        )

    def value(self, m):
        old = m.model.layers[self.layer].mlp.down_proj.weight[self.row, self.column]
        new = (old.float() + self.delta).to(old.dtype)
        need(torch.isfinite(new) and old != new, "nonrepresentable change")
        return new, new.float() - old.float()

    @staticmethod
    def parse(code):
        j, r, c, d = code.split(",")
        return WeightEdit(int(j), int(r), int(c), float(d))


if __name__ == "__main__":
    fit(*(Path(a) for a in sys.argv[1:]))
