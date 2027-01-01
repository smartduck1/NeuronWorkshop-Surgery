"""Compiled arithmetic inside block 19. Only speech normalization and register formatting run outside the recurrent weights."""

from base198 import *
import torch, re
from torch import nn
from wsp_calc import LoopedWeightALU


class Numeracy(nn.Module):
    def __init__(self):
        super().__init__()
        self.recur = LoopedWeightALU(num_loops=27)
        self.register_buffer(
            "decimal", torch.tensor([10**i for i in range(12)], dtype=torch.long)
        )
        self.register_buffer("digits", torch.arange(10, dtype=torch.float32))
        self.register_buffer("classes", torch.eye(4))

    def forward(self, x):
        # x contains two banks of six digits and an operation channel. No Python arithmetic on the two numbers.
        net = self.recur
        h = x.new_zeros((len(x), net.H), dtype=torch.float32)
        h[:, :12] = x[:, :12]
        h[:, net.OFF_GATE] = h[:, net.OFF_CLK] = 1
        h[:, net.OFF_OP : net.OFF_OP + 4] = self.classes[x[:, 12].long()]
        y = net(h)
        v = y[:, net.OFF_ACC : net.OFF_ACC + 12]
        sign = y[:, net.OFF_SIGN]
        rem = y[:, net.OFF_REM]
        valid = (
            torch.isfinite(y).all(1)
            & (v == v.round()).all(1)
            & (v >= 0).all(1)
            & (v <= 9).all(1)
            & ((sign == 0) | (sign == 1))
            & (rem == rem.round())
        )
        return v, sign, rem, valid

    def read(self, x):
        v, s, r, ok = self(x)
        # Place-value projection for verification. The live token route reads digits straight from the register bank.
        return (v.long() * self.decimal).sum(1) * (1 - 2 * s.long()), r.long(), ok

    def digit_scores(self, x):
        v, s, r, ok = self(x)
        return -(v.unsqueeze(-1) - self.digits).abs(), s, r, ok


SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def word_number(s):
    s = s.strip()
    if re.fullmatch("[0-9]{1,6}", s):
        return int(s)
    w = s.split()
    if len(w) == 1 and s in SMALL:
        return SMALL.index(s)
    if len(w) in [1, 2] and w[0] in TENS[2:] and (len(w) == 1 or w[1] in SMALL[1:10]):
        return TENS.index(w[0]) * 10 + (SMALL.index(w[1]) if len(w) > 1 else 0)
    return None


def parse(text):
    # A complete grammar only. Never interpret numbers embedded in an unrelated sentence.
    s = (
        text.lower()
        .strip()
        .rstrip("?.! ")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
    )
    if "," in s:
        s = re.sub(r"(?<![0-9,])([0-9]{1,3}),([0-9]{3})(?![0-9,])", r"\1\2", s)
        if "," in s:
            return None
    s = re.sub(r"^(?:what is|what's|calculate|compute|how much is)\s+", "", s)
    s = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", s)
    s = re.sub(r"\s*(?:equals|=)\s*$", "", s)
    m = re.fullmatch(
        r"([a-z0-9 ]+?)\s*(\+|-|\*|//|/|%|plus|minus|times|multiplied by|divided by|modulo|mod| x )\s*([a-z0-9 ]+)",
        s,
    )
    if m is None:
        return None
    a, op, b = m.groups()
    a = word_number(a)
    b = word_number(b)
    if a is None or b is None:
        return None
    op = {
        "plus": "+",
        "minus": "-",
        "times": "*",
        " x ": "*",
        "multiplied by": "*",
        "divided by": "/",
        "modulo": "%",
        "mod": "%",
        "//": "/",
    }.get(op, op)
    if op in ("/", "%") and b == 0:
        return None
    return a, op, b


def encode(a, op, b):
    if not (0 <= a <= 999999 and 0 <= b <= 999999) or (op in "/%" and b == 0):
        raise ValueError("operands out of range")
    return [int(v) for v in f"{a:06d}"[::-1] + f"{b:06d}"[::-1]] + [
        "+-*/".index("/" if op == "%" else op)
    ]


def render_digits(net, entry):
    x = torch.tensor([encode(*entry)], device=net.decimal.device)
    scores, sign, rem, ok = net.digit_scores(x)
    need(bool(ok.item()), "invalid arithmetic state")
    v = "".join(str(i) for i in scores[0].argmax(-1).tolist()[::-1]).lstrip("0") or "0"
    if int(sign.item()) and v != "0":
        v = "-" + v
    if entry[1] == "%":
        return str(int(rem.item()))
    if entry[1] == "/" and int(rem.item()):
        v += " remainder " + str(int(rem.item()))
    return v
