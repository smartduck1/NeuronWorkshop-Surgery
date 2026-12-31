"""A CPU experiment linking a neural arithmetic circuit to a trained digit counter.

An intentionally small synthetic demonstration. The host predicts the
next decimal digit in a cycle. Two instruction symbols distinguish the
old task from arithmetic. The circuit learns their hidden contrast and
binds discrete features from continuous embeddings. We measure unrestricted
symbol rollouts, disconnect the pathway, swap an intermediate state before
multiplication and restore the unmodified counter. No model downloads.
"""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save, load

from .campaign import file_id
from .conduit import Route, connect, Permission
from .expression import Computation
from .implant_demo import UnitMLP
from .lesson import _save
from .object_store import require, canonical
from .prototypes import compile_bank, Bank
from .readout import fingerprint
from .selective import fit as separate
from .systems import RidgeMap
from .tiles import tiled
from .transmit import Transmission, fit

VOCAB = "0123456789+-*() |]nc!"
OUTPUT = "0123456789-!"
ARM = "n"
COUNT = "c"
COUNT_TARGET = "0123456789"
DEFAULT = ("(37+58)*4", "(73+11)*3")


def _unit(x):
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1.0e-6)


def _pack(lines):
    length = max(map(len, lines))
    ids = torch.tensor([[VOCAB.index(t) for t in line.ljust(length)] for line in lines])
    ends = torch.tensor([len(s) - 1 for s in lines])
    return ids, ends


def _take(x, end):
    return x[torch.arange(len(end)), end]


class Model(nn.Module):
    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def rand(*shape):
            return torch.randn(*shape, generator=g)

        width = 40
        size = width * 2
        direction = torch.linalg.qr(rand(width, width)).Q
        self.register_buffer("embedding", direction[: len(VOCAB)].clone())
        self.register_buffer("tonic", direction[-1].clone())
        self.register_buffer("rate", 0.52 + 0.12 * torch.rand(width, generator=g))
        self.register_buffer("read", torch.zeros(width, len(OUTPUT)))
        self.source = nn.Identity()
        self.context = nn.Identity()
        self.mlp = UnitMLP(
            SimpleNamespace(
                gate=rand(size, width), up=rand(size, width), down=rand(width, size) / width**0.5
            )
        )
        self.eval()

    def states(self, ids):
        x = self.source(F.embedding(ids, self.embedding))
        average = x.cumsum(1) / torch.arange(1, x.size(1) + 1, dtype=x.dtype)[None, :, None]
        # Broad context and local symbol features. Every step is causal.
        return self.context(_unit(x + 0.55 * x[:, :1] + 0.24 * average + 0.65 * self.tonic))

    def represent(self, ids):
        x = self.states(ids)
        return _unit((1.0 - self.rate) * x + self.rate * _unit(self.mlp(x)))

    def forward(self, ids):
        return self.represent(ids) @ self.read


def _tasks(seed, n, used):
    rng = random.Random(seed)
    result = []
    for i in range(n):
        for _ in range(1000):
            a = rng.randrange(1, 1000)
            b = rng.randrange(1, 1000)
            c = rng.randrange(2, 130)
            key = tuple(sorted([a, b]))
            if key not in used:
                break
        else:
            raise ValueError("repeated operands")
        used.add(key)
        kind = i % 5
        if kind == 0:
            x, y = f"{a}+{b}", a + b
        if kind == 1:
            x, y = f"{a}-{b}", a - b
        if kind == 2:
            x, y = f"{a}*{b}", a * b
        if kind == 3:
            x, y = f"({a}+{b})*{c}", (a + b) * c
        if kind == 4:
            x, y = f"({a}-{b})*{c}", (a - b) * c
        result.append((x, str(y) + "!"))
    return result


def _questions(data, task):
    return [task + q + "|" for q, _ in data]


@torch.no_grad()
def _parent(data, seed):
    net = Model(seed)
    # Teach the base only the cycle, under both instruction symbols.
    # A vertical bar resets to zero. A minus leads to termination.
    lines = []
    wanted = []
    for i, q in enumerate(_questions(data, COUNT) + _questions(data, ARM)):
        for letter in "|0123456789-":
            lines.append(q + ("" if letter == "|" else letter))
            wanted.append(
                "0" if letter == "|" else "!" if letter == "-" else str((int(letter) + 1) % 10)
            )
    x, at = _pack(lines)
    old = _take(net.represent(x), at)
    desired = F.one_hot(torch.tensor([OUTPUT.index(y) for y in wanted]), len(OUTPUT)).float()
    net.read.copy_(RidgeMap(old, 0.02).fit(desired).float())
    require(
        torch.equal((old @ net.read).argmax(1), desired.argmax(1)),
        "initial counter did not learn the cycle",
    )
    return net


def _origin(net):
    return fingerprint(*net.state_dict().values())


def _contacts(net, data, task):
    x, at = _pack(_questions(data, task))
    return _take(net.states(x), at)


@dataclass(frozen=True)
class Plan:
    unit: Route
    parts: tuple
    report: dict

    def payload(self):
        result = {str(i): v.detach().contiguous().clone() for i, v in enumerate(self.parts)}
        result.update(
            {k: v.detach().contiguous().clone() for k, v in self.unit.state_dict().items()}
        )
        return result


@torch.no_grad()
def _propose(net, data):
    source, info = compile_bank(net.embedding, [[k] for k in range(18)])
    computer = Computation(source)
    on = _contacts(net, data, ARM)
    off = _contacts(net, data, COUNT)
    groups = torch.arange(len(data)) % 5
    distinction = separate(on, off, groups, ridge=0.05)
    license, guard = distinction.calibrate(buffer=0.15, width=0.4)
    require(
        guard["held"]["whole"] == len(data) and guard["held"]["risk"] == 0,
        "hidden instruction contrast did not transfer",
    )
    unit = Route(computer, binding=_origin(net), controller=license)
    # Fit on activation prefixes. The comparisons are used in calibration
    # only. Free tests below never provide response characters to the host.
    text = []
    labels = []
    for problem, result in data:
        for j, token in enumerate(result):
            text.append(ARM + problem + "|" + result[:j])
            labels.append(OUTPUT.index(token))
    ids, at = _pack(text)
    h = net.states(ids)
    v = _take(h, at)
    signals = unit.sense(net.embedding[ids])
    available, _ = unit.couple(signals, h)
    feature = _take(available, at)
    c = feature.size(1)
    expected = F.one_hot(torch.tensor(labels), c).bool()
    require(torch.equal(feature.bool(), expected), "mismatched training symbols")
    # Cross the full source alphabet with possible predecessor contexts.
    # Exercise valid *wires* even when no natural reference transition of
    # that kind happened in training. These interventions are discarded
    # before evaluation. No test operand or result enters this step.
    exposed = []
    for i, q in enumerate(_questions(data[:8], ARM)):
        for symbol in "|0123456789-":
            exposed.append(q + ("" if symbol == "|" else str((i + 7) * 138)[: i % 5] + symbol))
    intervention, last = _pack(exposed)
    u = _take(net.states(intervention), last)
    v = torch.cat([v, u.repeat_interleave(c, 0)])
    pattern = torch.eye(c).repeat(len(exposed), 1)
    feature = torch.cat([feature, pattern])
    expected = torch.cat([expected, pattern.bool()])
    # A learned common drive enters from host weights. Calculation features
    # modulate its twelve destinations before the original shared norm.
    w = RidgeMap(v, 0.05).fit(torch.ones(len(v))).float()
    gate = w[None, :].repeat(c, 1) * 4.0
    up = w[None, :].repeat(c, 1)
    actual = F.silu(v @ gate.T) * (v @ up.T) * feature
    ref = net.mlp(v)
    power = net.mlp.hidden(v).square().sum(1)
    basis = torch.linalg.qr(net.read).Q
    scan = Transmission(v, ref, power, actual, net.rate, net.read, basis)
    result = fit(
        scan,
        expected,
        margin=0.3,
        steps=160,
        step=0.15,
        clearance=0.08,
        peak=0.2,
        cost=0.003,
        cap=10.0,
    )
    require(result.coefficients is not None, "counter receptor could not carry the code")
    columns = scan.columns(result.coefficients).float()
    parts = gate, up, columns, torch.ones(c), torch.ones(c)
    report = dict(
        population=info,
        instruction=guard,
        transmission=result.report["selected"],
        calibrated=len(labels),
        interventions=len(pattern),
        dim=c,
        words=len(OUTPUT),
        parent=_origin(net),
    )
    return Plan(unit, parts, report)


def _restore(net, data):
    # Restore only the data generated by this run. No pickled models.
    b = Bank.restore({k: data["source.detector." + k] for k in ("directions", "bounds", "mixing")})
    auth = Permission(data["controller.weight"], *data["controller.bounds"].tolist())
    unit = Route(Computation(b), binding=_origin(net), controller=auth)
    unit.load_state_dict({k: v for k, v in data.items() if not k.isdecimal()}, strict=True)
    return Plan(unit, tuple(data[str(i)] for i in range(5)), {})


def _guard(net, data):
    x, at = _pack([q + t for q in _questions(data, COUNT) for t in ("", *"0123456789-")])
    z = net.represent(x)
    steps = torch.arange(z.size(1))[None, :] <= at[:, None]
    return z[steps].contiguous()


@contextmanager
def _signed(net, column):
    """One changed output column for a glyph absent from parent training."""
    j = OUTPUT.index("-")
    old = net.read[:, j].clone()
    try:
        net.read[:, j].copy_(column)
        yield
    finally:
        net.read[:, j].copy_(old)


@contextmanager
def _wired(net, patch, mode):
    require(mode in ("live", "swap", "copy", "cut"), "bad probe mode")
    with ExitStack() as stack:
        stack.enter_context(tiled([net], {0: patch.parts}))
        route = patch.unit
        if mode == "cut":
            stack.enter_context(
                route.transmitted.register_forward_hook(lambda m, a, z: torch.zeros_like(z))
            )
        if mode in ("copy", "swap"):

            def mid(layer, args, out):
                digits, carry = out
                require(len(digits) % 2 == 0, "unpaired rows")
                if mode == "copy":
                    return digits.clone(), carry
                # Counterfactual: only exchange the magnitude of the
                # intermediate between the paired requests, before multiplying.
                return digits.unflatten(0, (-1, 2)).flip(1).flatten(0, 1), carry

            stack.enter_context(route.source.logic.first.register_forward_hook(mid))
        stack.enter_context(connect(net, net.source, net.mlp.activity, route, control=net.context))
        yield


def _roll(net, prompts, limit=10, chunk=32):
    words = []
    for start in range(0, len(prompts), chunk):
        active = prompts[start : start + chunk]
        result = [""] * len(active)
        for _ in range(limit):
            ids, at = _pack([a + b for a, b in zip(active, result, strict=True)])
            # Choose from EVERY symbol. No digit mask, forced suffixes
            # or reference answer lengths. Stop only on the end symbol.
            choices = _take(net(ids), at).argmax(1)
            result = [
                s if s.endswith("!") else s + OUTPUT[j]
                for s, j in zip(result, choices, strict=True)
            ]
            if all(v.endswith("!") for v in result):
                break
        words.extend(result)
    return words


def _accuracy(got, wanted):
    return sum(x == y for x, y in zip(got, wanted, strict=True))


def _joint(net, patch, test):
    old = _questions(test, COUNT)
    new = _questions(test, ARM)
    expected = [y for _, y in test]
    counter = [COUNT_TARGET] * len(test)
    before = _roll(net, old)
    require(before == counter, "parent did not retain the cycle")
    with _wired(net, patch, "cut"):
        muted = _roll(net, new)
    with _wired(net, patch, "live"):
        after = _roll(net, old)
        added = _roll(net, new)
        backward = _roll(net, new[::-1], chunk=7)[::-1]
    count = sum(a == b == v for a, b, v in zip(added, backward, expected, strict=True))
    gains = sum(
        a == b == v and u != v for a, b, u, v in zip(added, backward, muted, expected, strict=True)
    )
    harm = sum(
        (a != v or b != v) and u == v
        for a, b, u, v in zip(added, backward, muted, expected, strict=True)
    )
    stats = dict(
        n=len(test),
        parent=_accuracy(before, counter),
        retained=_accuracy(after, counter),
        disconnected=_accuracy(muted, expected),
        connected=_accuracy(added, expected),
        reverse=_accuracy(backward, expected),
        stable=count,
        recovered=gains,
        lost=harm,
    )
    records = [
        dict(problem=x, reference=y, cut=z, first=u, second=v, original=o, preserved=a)
        for (x, y), z, u, v, o, a in zip(test, muted, added, backward, before, after, strict=True)
    ]
    return stats, records


def _cross(net, patch):
    inputs = [ARM + q + "|" for q in DEFAULT]
    answers = {}
    for mode in ("live", "copy", "swap", "cut"):
        with _wired(net, patch, mode):
            answers[mode] = _roll(net, inputs)
    # These expected outcomes live only in this independent check.
    expected = [str(95 * 4) + "!", str(84 * 3) + "!"]
    changed = [str(84 * 4) + "!", str(95 * 3) + "!"]
    return dict(
        expressions=list(DEFAULT),
        measured=answers,
        original=expected,
        crossed=changed,
        ok=answers["live"] == answers["copy"] == expected and answers["swap"] == changed,
    )


def _validate_expression(example):
    require(
        type(example) is str
        and 1 <= len(example) <= 64
        and all(t in "0123456789+-*() " for t in example),
        "use at most 64 decimal expression characters",
    )
    return example


@torch.no_grad()
def run(folder, *, seed=729005, expression=None, case_seed=776531):
    """Fit a synthetic CPU host, check the old task, perform surgery and restore."""
    from .reach import seed as propose, verify, analyze

    require(type(seed) is int and 0 <= seed < 2**31, "supply a nonnegative 31-bit seed")
    if expression is not None:
        _validate_expression(expression)
    folder = Path(folder)
    folder.mkdir(parents=True)
    used = {(37, 58), (11, 73)}
    train = _tasks(9811, 80, used)
    require(type(case_seed) is int and 0 <= case_seed < 2**31, "invalid case seed")
    test = _tasks(case_seed, 128, used)
    net = _parent(train, seed)
    initial = _origin(net)
    old_ids, _ = _pack(_questions(test, COUNT))
    old = net(old_ids)
    # The base counter was never trained to emit '-'. Check all symbols
    # on the same unit sphere as the output of the original residual.
    audit = [analyze(net.read, i) for i in range(len(OUTPUT))]
    for item in audit:
        verify(net.read, item)
    guard = _guard(net, train)
    blocked = [v.target for v in audit if v.status(0.3) == "outside"]
    # A zero column can still win when its rivals are negative. Log
    # the absolute threshold separately from the host-relative target.
    j = OUTPUT.index("-")
    require(net.read[:, j].count_nonzero() == 0, "sign already present in parent training")
    # Match a strong existing class in this host. No candidate is
    # selected using generated answers or test transitions.
    level = float(net.read[:, torch.arange(len(OUTPUT)) != j].double().norm(dim=0).quantile(0.90))
    update = propose(net.read, j, guard, level, redirect=64)
    require(update.column is not None, "readout intervention did not clear the native guard")
    report = dict(
        task="synthetic digit cycle with a programmed three-digit arithmetic graft",
        seed=seed,
        training=len(train),
        words=OUTPUT,
        parent=initial,
        required=0.3,
        case_seed=case_seed,
        below_threshold=blocked,
        relative=level,
        sign_status=audit[j].status(level),
        reach=[v.record() for v in audit],
        repair=update.report,
    )
    with _signed(net, update.column):
        fit_result = _propose(net, train)
        report["learning"] = fit_result.report
        path = folder / "circuit.safetensors"
        _save(path, save(dict(connected=update.column, **fit_result.payload())))
        report["weights"] = file_id(path)
        # All following checks use the stored tensor copy.
    require(initial == _origin(net), "failed readout rollback")
    values = load(path.read_bytes())
    with _signed(net, values.pop("connected")):
        patch = _restore(net, values)
        require(fit_result.report["parent"] == _origin(net), "wrong signed parent")
        report["test"], cases = _joint(net, patch, test)
        report["control"] = _cross(net, patch)
        if expression is not None:
            text = ARM + expression + "|"
            ids, at = _pack([text])
            stage, _ = patch.unit.source(net.embedding[ids])
            require(
                float(_take(stage.binding.aperture, at)[0, 0]) == 1.0,
                "out of domain, use a+b, a-b, a*b or (a+b)*c or (a-b)*c with unsigned inputs of one to three digits",
            )
            with _wired(net, patch, "live"):
                word = _roll(net, [text])[0]
            report["example"] = dict(
                input=expression, output=word.rstrip("!"), stopped=word.endswith("!")
            )
    require(
        initial == _origin(net) and torch.equal(net(old_ids), old), "parent or output not restored"
    )
    report["restored"] = True
    check = report["test"]
    report["passed"] = bool(
        check["parent"] == check["retained"] == check["stable"] == len(test)
        and report["control"]["ok"]
        and not check["lost"]
    )
    _save(folder / "cases.json", canonical(cases))
    report["cases"] = file_id(folder / "cases.json")
    _save(folder / "report.json", canonical(report))
    print("Synthetic counter retained", check["retained"], "of", len(test))
    print("New arithmetic correct on both schedules", check["stable"], "of", len(test))
    print(
        "Disconnected", check["disconnected"], "lost", check["lost"], "restored", report["restored"]
    )
    if "example" in report:
        print(expression, "->", report["example"]["output"])
    print("Evidence", folder / "report.json")
    return report
