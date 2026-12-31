"""Counterfactual arithmetic probes for internal transfers.

Generate pairs where neither original answer equals either predicted
intervention outcome. A signless transfer should preserve the original
sign and multiplier, even when two problem signs disagree. Grade outside
the model. This is an evaluation distribution, not a route selector.
"""

from __future__ import annotations
from dataclasses import dataclass
import random
from .numbers import integer_grade
from .object_store import require

FORMS = (
    "Calculate {}. Reply with just the integer.",
    "Return just the result of {}.",
    "Give just the computed integer for {}.",
    "I only need the final number for {}. Skip the steps.",
)


@dataclass(frozen=True)
class Pair:
    left: int
    right: int
    multiply: int
    add: bool
    form: int

    @property
    def prompt(self):
        sign = "+" if self.add else "-"
        x = f"({self.left} {sign} {self.right}) * {self.multiply}"
        return FORMS[self.form].format(x)

    def intermediate(self):
        return self.left + self.right if self.add else self.left - self.right

    def answer(self, source=None):
        n = self.intermediate()
        mag = abs(n) if source is None else abs(source.intermediate())
        return (mag if n >= 0 else -mag) * self.multiply


def generate(*, seed=906141, pairs=48, same_length=True):
    """Disjoint unordered pairs of inputs. same_length controls EOS pressure.

    Rows are adjacent pairs. Synchronized lengths isolate substitution
    from padding after a partner stops. A second, unconstrained run can
    diagnose differences caused by those unequal lengths.
    """
    require(
        type(seed) is int
        and type(pairs) is int
        and type(same_length) is bool
        and 1 <= pairs <= 4096,
        "invalid panel size or seed",
    )
    seen = set()
    g = random.Random(seed)
    out = []
    for i in range(pairs):
        for _ in range(8192):
            a, b, c, d, p, q = g.sample(range(200, 1000), 6)
            raw = [tuple(sorted(t)) for t in ((a, b), (c, d))]
            if any(t in seen for t in raw):
                continue
            a, b = raw[0]
            c, d = raw[1]
            kind = i % 4
            # Both positive sums, both positive differences, both
            # negative differences, then opposite-signed differences.
            if kind == 1:
                a, b = b, a
            if kind in (1, 3):
                c, d = d, c
            form = (i // 4) % len(FORMS)
            x = Pair(a, b, p, kind == 0, form)
            y = Pair(c, d, q, kind == 0, form)
            values = [x.answer(), y.answer(), x.answer(y), y.answer(x)]
            if len(set(values)) != 4:
                continue
            if same_length and len(set(map(lambda z: len(str(z)), values))) != 1:
                continue
            seen.update(raw)
            out.extend([x, y])
            break
        else:
            raise ValueError("failed to draw distinct counterfactuals")
    return out


def study(rows, live, identity, swapped, cut, blind):
    """Include all responses, separately marking interpretable interventions.

    A clean base requires BOTH original answers right and identity controls
    agreeing on token IDs and proper termination. Break out correct results
    which required the new connection under both disconnection controls.
    """
    arms = dict(live=live, identity=identity, swapped=swapped, cut=cut, blind=blind)
    n = len(rows)
    require(
        n > 0
        and not n % 2
        and all(isinstance(t, Pair) for t in rows)
        and all(len(r) == n for r in arms.values()),
        "unaligned pairs or missing conditions",
    )
    facts = []
    for j, row in enumerate(rows):
        partner = rows[j ^ 1]
        base = row.answer()
        revised = row.answer(partner)
        require(
            len({base, revised, partner.answer(), partner.answer(row)}) == 4,
            "ambiguous transfer predictions",
        )

        def grade(r, y):
            require(
                isinstance(r, dict)
                and type(r.get("ids")) is list
                and all(type(v) is int and v >= 0 for v in r["ids"]),
                "missing identifiers",
            )
            return integer_grade(r["answer"], y, r["stop"])["ok"] is True

        measured = {k: grade(v[j], base) for k, v in arms.items()}
        same = all(live[j][k] == identity[j][k] for k in ("ids", "stop", "answer"))
        facts.append(
            dict(
                index=j,
                requested=base,
                predicted=revised,
                opposite=row.intermediate() * partner.intermediate() < 0,
                synchronized=len(
                    set(len(str(t)) for t in (base, revised, partner.answer(), partner.answer(row)))
                )
                == 1,
                donor_copy=grade(swapped[j], partner.answer()),
                transfer=grade(swapped[j], revised),
                unchanged=same,
                **measured,
            )
        )
    for j, r in enumerate(facts):
        r["eligible"] = all(t["live"] and t["unchanged"] for t in (r, facts[j ^ 1]))
        r["causal"] = r["eligible"] and r["transfer"]
        r["needed"] = r["live"] and not r["cut"] and not r["blind"]
    totals = {k: sum(int(t[k]) for t in facts) for k in facts[0] if type(facts[0][k]) is bool}

    def pairs(k):
        return sum(facts[j][k] and facts[j + 1][k] for j in range(0, n, 2))

    return dict(
        rows=n,
        pairs=n // 2,
        summary=totals,
        live_pairs=pairs("live"),
        eligible_pairs=pairs("eligible"),
        causal_pairs=pairs("causal"),
        opposite_transfers=sum(v["opposite"] and v["causal"] for v in facts),
        detail=facts,
    )
