"""A bounded interpreter for short, pure Python functions. No eval, exec, model imports or arbitrary attributes."""

import ast, math, operator as op, copy, random, re, itertools
from collections import Counter


class Unsupported(Exception):
    pass


class Returned(Exception):
    pass


class Broken(Exception):
    pass


class Continued(Exception):
    pass


binary = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.BitXor: op.xor,
    ast.BitAnd: op.and_,
    ast.BitOr: op.or_,
}
compare = {
    ast.Eq: op.eq,
    ast.NotEq: op.ne,
    ast.Lt: op.lt,
    ast.Gt: op.gt,
    ast.LtE: op.le,
    ast.GtE: op.ge,
    ast.In: lambda x, y: x in y,
    ast.NotIn: lambda x, y: x not in y,
    ast.Is: op.is_,
    ast.IsNot: op.is_not,
}
functions = {
    "sum": sum,
    "len": len,
    "min": min,
    "max": max,
    "range": range,
    "any": any,
    "all": all,
    "list": list,
    "tuple": tuple,
    "set": set,
    "sorted": sorted,
    "zip": zip,
    "enumerate": enumerate,
    "reversed": reversed,
    "abs": abs,
    "next": next,
    "int": int,
    "bool": bool,
    "float": float,
    "round": round,
    "dict": dict,
}
methods = {
    list: {"append", "extend", "count", "index", "pop", "reverse", "sort", "copy"},
    set: {"add", "discard", "remove", "copy"},
    str: {
        "count",
        "find",
        "index",
        "lower",
        "upper",
        "strip",
        "split",
        "join",
        "startswith",
        "endswith",
    },
    dict: {"get", "items", "keys", "values", "setdefault", "copy"},
}

methods[Counter] = {"items", "values", "keys", "get"}


def require(flag, why="unsupported expression"):
    if not flag:
        raise Unsupported(why)


def parse_function(answer, arity, *, counter_alias=False):
    body = answer.strip()
    m = re.fullmatch(r"\x60{3}(?:python3?|py)?\s*\n([\s\S]*?)\n\s*\x60{3}", body, re.I)
    if m:
        body = m[1].strip()
    require(len(body) <= 4096, "source size")
    root = ast.parse(body, mode="exec")
    require(len(list(ast.walk(root))) <= 400, "large syntax tree")
    if counter_alias:
        require(
            len(root.body) == 1 and isinstance(root.body[0], ast.FunctionDef),
            "review import position",
        )
        fn = root.body[0]
        n = fn.body[0]
        require(
            isinstance(n, ast.ImportFrom)
            and n.level == 0
            and n.module == "collections"
            and len(n.names) == 1
            and n.names[0].name == "Counter"
            and n.names[0].asname is None,
            "unrecognized import",
        )
        require(
            not any(
                isinstance(x, ast.Name)
                and x.id == "Counter"
                and not isinstance(x.ctx, ast.Load)
                for x in ast.walk(fn)
            )
        )
        fn.body = fn.body[1:]
    if len(root.body) != 1 or not isinstance(root.body[0], ast.FunctionDef):
        raise Unsupported("review function wrapper")
    f = root.body[0]
    if f.name != "f":
        raise ValueError("wrong function name")
    require(
        not f.decorator_list
        and not (
            f.args.vararg
            or f.args.kwarg
            or f.args.kwonlyargs
            or f.args.defaults
            or f.args.posonlyargs
        ),
        "signature outside subset",
    )
    if len(f.args.args) != arity:
        raise ValueError("wrong argument count")
    names = [a.arg for a in f.args.args]
    require(not set(names) & functions.keys(), "builtin shadowed")
    if len(set(names)) != len(names):
        raise ValueError("duplicate argument")
    for n in ast.walk(f):
        require(
            not isinstance(
                n,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.Lambda,
                    ast.ClassDef,
                    ast.AsyncFunctionDef,
                    ast.Global,
                    ast.Nonlocal,
                    ast.Yield,
                    ast.YieldFrom,
                    ast.Await,
                    ast.NamedExpr,
                    ast.With,
                    ast.Try,
                    ast.Delete,
                    ast.Match,
                ),
            ),
            "unsupported syntax",
        )
        if isinstance(n, ast.FunctionDef):
            require(n is f, "nested function")
        if isinstance(n, ast.Attribute):
            require(
                n.attr in set.union(*methods.values())
                or (
                    isinstance(n.value, ast.Name)
                    and n.value.id == "dict"
                    and n.attr == "fromkeys"
                ),
                "unsupported method",
            )
        if isinstance(n, ast.Name):
            require(not n.id.startswith("_") or n.id == "_", "private name")
    return f


def assessment(item, answer, stop):
    verdict = evaluate(item, answer, stop)
    return dict(**verdict, strict=verdict["ok"] is True, recorded=verdict["ok"] is True)


class Interpreter:
    def __init__(self, budget=None, *, counter_alias=False):
        self.env = {}
        self.budget = [15000] if budget is None else budget
        self.counter_alias = counter_alias

    def tick(self):
        self.budget[0] -= 1
        require(self.budget[0] >= 0, "step limit")

    def bounded(self, v):
        if isinstance(v, (int, bool)):
            require(v.bit_length() <= 128, "integer size")
        elif isinstance(v, float):
            require(math.isinf(v) or abs(v) < 1e36, "numeric size")
        elif type(v) in (list, set, dict, tuple, str, range, Counter):
            require(len(v) <= 256, "sequence size")
        elif v is not None:
            require(
                type(v)
                in (
                    zip,
                    enumerate,
                    type(reversed([1])),
                    type(reversed(range(1))),
                    type({}.items()),
                    type({}.keys()),
                    type({}.values()),
                    type((x for x in ())),
                ),
                "unsupported result",
            )
        return v

    def binary(self, kind, x, y):
        if kind is ast.Pow:
            require(
                type(x) is int
                and type(y) is int
                and 0 <= y <= 10
                and x.bit_length() * max(1, y) <= 128,
                "exponent size",
            )
            return self.bounded(x**y)
        require(kind in binary)
        if kind == ast.Mult:
            for value, times in ((x, y), (y, x)):
                if type(value) in (list, str, tuple):
                    require(
                        type(times) is int and len(value) * abs(times) <= 256,
                        "repeat size",
                    )
        if kind == ast.Mod:
            require(not isinstance(x, str), "formatting")
        return self.bounded(binary[kind](x, y))

    def assign(self, t, v):
        if isinstance(t, ast.Name):
            require(t.id not in functions, "shadowed builtin")
            self.env[t.id] = self.bounded(v)
        elif isinstance(t, (ast.Tuple, ast.List)):
            arr = list(v)
            if len(arr) != len(t.elts):
                raise ValueError("unpacking")
            for n, x in zip(t.elts, arr):
                self.assign(n, x)
        elif isinstance(t, ast.Subscript):
            obj = self.atom(t.value)
            require(
                type(obj) in (list, dict) and not isinstance(t.slice, ast.Slice),
                "container write",
            )
            require(type(v) in (int, bool, str, float, type(None)), "nested write")
            obj[self.atom(t.slice)] = v
            self.bounded(obj)
        else:
            raise Unsupported("assignment")

    def comprehension(self, n):
        require(
            len(n.generators) == 1 and not n.generators[0].is_async,
            "nested comprehension",
        )
        gen = n.generators[0]
        seq = self.atom(gen.iter)
        # Use a child scope so evaluating a generator cannot leak loop names.
        child = Interpreter(self.budget, counter_alias=self.counter_alias)
        child.env = self.env.copy()
        for value in seq:
            self.tick()
            child.assign(gen.target, value)
            if all(child.atom(cond) for cond in gen.ifs):
                yield child.atom(n.elt)

    def atom(self, n):
        self.tick()
        if n is None:
            return None
        if isinstance(n, ast.Constant):
            return self.bounded(n.value)
        if isinstance(n, ast.Name):
            if n.id not in self.env:
                raise Unsupported("unknown name " + n.id[:30])
            return self.env[n.id]
        if isinstance(n, ast.BinOp):
            return self.binary(type(n.op), self.atom(n.left), self.atom(n.right))
        if isinstance(n, ast.UnaryOp):
            fn = {
                ast.USub: op.neg,
                ast.UAdd: op.pos,
                ast.Not: op.not_,
                ast.Invert: op.invert,
            }.get(type(n.op))
            require(fn is not None)
            return self.bounded(fn(self.atom(n.operand)))
        if isinstance(n, ast.BoolOp):
            for v in n.values:
                k = self.atom(v)
                if bool(k) == isinstance(n.op, ast.Or):
                    break
            return k
        if isinstance(n, ast.Compare):
            cur = self.atom(n.left)
            for kind, right in zip(n.ops, n.comparators):
                val = self.atom(right)
                require(type(kind) in compare)
                if isinstance(kind, (ast.Is, ast.IsNot)):
                    require(cur is None or val is None)
                if not compare[type(kind)](cur, val):
                    return False
                cur = val
            return True
        if isinstance(n, ast.IfExp):
            return self.atom(n.body if self.atom(n.test) else n.orelse)
        if isinstance(n, (ast.List, ast.Set, ast.Tuple)):
            return self.bounded(
                {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(n)](
                    self.atom(x) for x in n.elts
                )
            )
        if isinstance(n, ast.Dict):
            return self.bounded(
                {self.atom(k): self.atom(v) for k, v in zip(n.keys, n.values)}
            )
        if isinstance(n, ast.Slice):
            return slice(*[self.atom(z) for z in (n.lower, n.upper, n.step)])
        if isinstance(n, ast.Subscript):
            return self.bounded(self.atom(n.value)[self.atom(n.slice)])
        if isinstance(n, ast.GeneratorExp):
            return self.comprehension(n)
        if isinstance(n, ast.ListComp):
            return self.bounded(list(self.comprehension(n)))
        if isinstance(n, ast.SetComp):
            return self.bounded(set(self.comprehension(n)))
        if isinstance(n, ast.Call):
            if (
                self.counter_alias
                and isinstance(n.func, ast.Name)
                and n.func.id == "Counter"
            ):
                require(
                    len(n.args) == 1 and not n.keywords and "Counter" not in self.env
                )
                seq = self.atom(n.args[0])
                require(
                    type(seq) in (list, str, tuple)
                    and all(type(i) in (int, str) for i in seq)
                )
                return self.bounded(Counter(seq))
            if (
                isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "dict"
                and n.func.attr == "fromkeys"
            ):
                require(not n.keywords and len(n.args) == 1, "dict.fromkeys signature")
                return self.bounded(dict.fromkeys(self.atom(n.args[0])))
            require(
                all(kw.arg in ("reverse", "default", "start") for kw in n.keywords),
                "unknown keyword",
            )
            owner = None
            if isinstance(n.func, ast.Name):
                key = n.func.id
                require(
                    key in functions and key not in self.env, "unsupported function"
                )
                fn = functions[key]
            elif isinstance(n.func, ast.Attribute):
                owner = self.atom(n.func.value)
                key = n.func.attr
                require(key in methods.get(type(owner), ()), "unsupported method")
                fn = getattr(owner, key)
            else:
                raise Unsupported("dynamic call")
            args = [self.atom(x) for x in n.args]
            if key in ("append", "add", "setdefault"):
                require(
                    all(type(y) in (int, float, str, bool, type(None)) for y in args),
                    "nested update",
                )
            if key == "extend":
                require(
                    len(args) == 1
                    and type(args[0]) in (list, tuple, range)
                    and all(isinstance(y, (int, str, float)) for y in args[0]),
                    "unsafe extension",
                )
            if key == "sum" and args:
                require(len(args) == 1, "non-numeric sum")
            kwargs = {kw.arg: self.atom(kw.value) for kw in n.keywords}
            result = fn(*args, **kwargs)
            if owner is not None:
                self.bounded(owner)
            return self.bounded(result)
        raise Unsupported(type(n).__name__)

    def block(self, statements):
        for s in statements:
            self.tick()
            if isinstance(s, ast.Return):
                raise Returned(self.atom(s.value))
            elif isinstance(s, ast.If):
                self.block(s.body if self.atom(s.test) else s.orelse)
            elif isinstance(s, ast.Assign):
                x = self.atom(s.value)
                for t in s.targets:
                    self.assign(t, x)
            elif isinstance(s, ast.AnnAssign):
                self.assign(s.target, self.atom(s.value))
            elif isinstance(s, ast.AugAssign):
                prev = self.atom(s.target)
                if isinstance(prev, list) and isinstance(s.op, ast.Add):
                    values = self.atom(s.value)
                    require(
                        type(values) in (list, tuple, range)
                        and all(type(v) in (int, float, str, bool) for v in values),
                        "list extension",
                    )
                    prev += values
                    self.bounded(prev)
                else:
                    self.assign(
                        s.target, self.binary(type(s.op), prev, self.atom(s.value))
                    )
            elif isinstance(s, ast.Expr):
                self.atom(s.value)
            elif isinstance(s, (ast.For, ast.While)):
                items = (
                    self.atom(s.iter)
                    if isinstance(s, ast.For)
                    else iter(lambda: bool(self.atom(s.test)), False)
                )
                for x in items:
                    self.tick()
                    if isinstance(s, ast.For):
                        self.assign(s.target, x)
                    try:
                        self.block(s.body)
                    except Broken:
                        break
                    except Continued:
                        continue
                else:
                    self.block(s.orelse)
            elif isinstance(s, ast.Break):
                raise Broken()
            elif isinstance(s, ast.Continue):
                raise Continued()
            elif isinstance(s, ast.Pass):
                continue
            else:
                raise Unsupported(type(s).__name__)

    def run(self, fn, args):
        self.env = dict(zip((v.arg for v in fn.args.args), copy.deepcopy(args)))
        try:
            self.block(fn.body)
        except Returned as e:
            return e.args[0]
        return None


def exact(a, b):
    if type(a) != type(b):
        return False
    if type(a) in (tuple, list):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def evaluate(item, answer, stop, *, trace=None, counter_alias=False):
    cases = item["examples"]
    if stop != "stop":
        return dict(ok=None, reason="incomplete function", passed=None)
    try:
        fn = parse_function(answer, len(cases[0][0]), counter_alias=counter_alias)
        passed = 0
        why = None
        for args, wanted in cases:
            try:
                got = Interpreter(counter_alias=counter_alias).run(fn, args)
                if exact(got, wanted):
                    if trace is not None:
                        trace.append(True)
                    passed += 1
                    continue
                detail = (
                    "expected "
                    + repr(wanted)[:70]
                    + ", got "
                    + (
                        repr(got)[:70]
                        if type(got) in (int, bool, float, str, type(None))
                        else "different " + type(got).__name__
                    )
                )
            except (
                ArithmeticError,
                LookupError,
                TypeError,
                ValueError,
                StopIteration,
            ) as exc:
                detail = type(exc).__name__
            if trace is not None:
                trace.append(False)
            if why is None:
                why = detail + " on f(" + ", ".join(repr(v) for v in args) + ")"
        ok = passed == len(cases)
        return dict(
            ok=ok,
            passed=passed,
            reason=f"{passed}/{len(cases)} hidden checks"
            + (" passed" if ok else " · " + why),
        )
    except (Unsupported, RecursionError, MemoryError, OverflowError) as e:
        return dict(ok=None, passed=None, reason="manual review · " + str(e)[:70])
    except (SyntaxError, ValueError, TypeError, LookupError, Broken, Continued) as e:
        return dict(
            ok=False,
            passed=0,
            reason=type(e).__name__ + " · " + str(e).partition("\n")[0][:75],
        )


def behavior(item, row):
    """Per-input results. A restricted Counter replay is descriptive and never alters the grade."""
    trace = []
    answer, stop = row["answer"], row["stop"]
    grade = evaluate(item, answer, stop, trace=trace)
    relaxed = False
    if grade["ok"] is None and stop == "stop" and "Counter" in answer:
        trace.clear()
        grade = evaluate(item, answer, stop, trace=trace, counter_alias=True)
        relaxed = grade["ok"] is not None
    if grade["ok"] is None:
        return dict(flags=None, relaxed=False)
    if not trace and grade["passed"] == 0:
        trace = [False] * len(item["examples"])
    require(
        len(trace) == len(item["examples"]) and sum(trace) == grade["passed"],
        "incomplete behavior map",
    )
    return dict(flags=trace, relaxed=relaxed)


def input_trace(item, rows):
    observed = [behavior(item, r) for r in rows]

    def compare(i, j):
        a, b = observed[i], observed[j]
        if a["flags"] is None or b["flags"] is None:
            return None
        same = list(zip(a["flags"], b["flags"]))
        wins = [k for k, (before, after) in enumerate(same) if after and not before]
        lost = [k for k, (before, after) in enumerate(same) if before and not after]
        return dict(gains=wins, losses=lost, relaxed=a["relaxed"] or b["relaxed"])

    from .code_witness import reduce_failure

    return dict(
        cases=item["examples"],
        observed=observed,
        change=compare(0, 2),
        original=compare(0, 1),
        repair=compare(1, 2),
        witness=reduce_failure(item, rows, observed),
    )


def live_grade(item, answer, stop="stop"):
    """Grade for hf_observer. Only strict answers provide positive evidence."""
    flags = []
    value = evaluate(item, answer, stop, trace=flags)
    n = len(item["examples"])
    if value["ok"] is None:
        flags = [None] * n
    elif not flags and value["passed"] == 0:
        flags = [False] * n
    require(len(flags) == n, "partial assessment")
    return dict(ok=value["ok"], checks=flags)


def tasks(seed=119802, suite="core"):
    rng = random.Random(seed)
    # None of the example inputs or expected values are sent to the model.
    examples = [
        [],
        [0],
        [-4],
        [1, 1],
        [4, -5, 0, 3],
        [1, -2, 1, -2, 3],
        [-8, 4, 4, 4, -8],
    ]
    examples.extend([rng.choices(range(-8, 9), k=rng.randint(2, 12)) for _ in range(9)])
    strings = [
        "",
        "a",
        "aa",
        "ab",
        "aabbcc",
        "abca",
        "acbacc",
        "zzyzz",
        "abcaaab",
        "abba",
        "abcbad",
        "aAbBa",
        "bbccdde",
        "abcd",
        "aaaaabb",
        "abcaabc",
    ]
    pairs = [
        (-9, -4, -3, -1),
        (1, 1, 2, 4),
        (0, 5, 5, 9),
        (0, 9, 2, 4),
        (7, 12, 2, 19),
        (1, 5, 2, 6),
        (-4, 0, -2, 4),
        (0, 0, 0, 0),
    ]
    pairs += [
        tuple(
            sorted(rng.sample(range(-12, 12), 2))
            + sorted(rng.sample(range(-12, 12), 2))
        )
        for i in range(8)
    ]
    defs = [
        (
            "running",
            "xs",
            "Given a list of integers, return a list of the running sums in order. The empty list gives an empty list.",
            [([v], list(itertools.accumulate(v))) for v in examples],
        ),
        (
            "first",
            "s",
            "Given a string, return the zero-based index of the first character occurring exactly once, or -1 if none. Case sensitive.",
            [
                ([v], next((i for i, c in enumerate(v) if v.count(c) == 1), -1))
                for v in strings
            ],
        ),
        (
            "overlap",
            "a, b, c, d",
            "Return the integer length of the intersection of the half-open intervals [a,b) and [c,d). The inputs are integers with a <= b and c <= d.",
            [(list(v), len(set(range(*v[:2])) & set(range(*v[2:])))) for v in pairs],
        ),
        (
            "stable",
            "xs",
            "Given a list of integers, return a new list with duplicates removed while keeping first occurrence order.",
            [([v], list(dict.fromkeys(v))) for v in examples],
        ),
        (
            "second",
            "xs",
            "Return the second largest distinct integer in the input list, or None if there are fewer than two distinct values.",
            [([v], sorted(set(v))[-2] if len(set(v)) > 1 else None) for v in examples],
        ),
        (
            "runs",
            "s",
            "Return the integer length of the longest consecutive run of the same character in the string s. Return 0 for an empty string.",
            [
                ([v], max([len(list(g)) for _, g in itertools.groupby(v)] or [0]))
                for v in strings
            ],
        ),
        (
            "balance",
            "xs",
            "Return the first index where the sum of integers strictly to the left equals the sum strictly to the right. Return -1 if no index exists. The input is a list.",
            [
                (
                    [v],
                    next(
                        (i for i in range(len(v)) if sum(v[:i]) == sum(v[i + 1 :])), -1
                    ),
                )
                for v in examples
            ],
        ),
        (
            "odd",
            "xs",
            "Return a list of the squares of all odd integers from the input list in their original order, including repeats.",
            [([v], [k * k for k in v if k & 1]) for v in examples],
        ),
    ]
    if suite not in ("core", "challenge", "both"):
        raise ValueError("unknown suite")
    rugged = [
        [],
        [-2],
        [-1, -3, -4],
        [0, 0, 0, 0],
        [2, -2, -2, 2],
        [0, 2, -2, 0, 2, -2],
        [4, -5, 0, 3],
        [1, -2, 1, -2, 3],
        [-8, 4, 4, 4, -8],
        [9, -20, 8, 8],
        [-9, 5, -4, 6, 7],
        [-2, 2, 0, 8, 1, 2, 0],
    ]
    rugged.extend([rng.choices(range(-5, 6), k=k) for k in (7, 9, 10, 11)])
    circular = [
        [],
        [0],
        [1],
        [1, 1],
        [0, 0],
        [1, 0, 1],
        [0, 1, 0],
        [1, 1, 0, 1],
        [1, 0, 1, 1, 1],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 1, 0, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 1, 1, 1],
        [1, 1, 0, 0, 1, 1, 0, 1, 1],
    ]

    def ring(v):
        return max(
            [
                n
                for i in range(len(v))
                for n in range(1, len(v) + 1)
                if all(v[(i + j) % len(v)] for j in range(n))
            ]
            or [0]
        )

    def best(v, k):
        return max(
            (
                sum(v[i:j])
                for i in range(len(v))
                for j in range(i + 1, len(v) + 1)
                if j - i <= k
            ),
            default=None,
        )

    harder = [
        (
            "bounded",
            "xs, k",
            "For a list of integers xs and nonnegative integer k, return the largest sum of any nonempty contiguous slice of length at most k. Return None if no such slice exists.",
            [
                ([v, k], best(v, k))
                for v, k in zip(
                    rugged, [3, 1, 2, 0, 7, 3, 1, 2, 4, 2, 3, 1, 4, 0, 5, 12]
                )
            ],
        ),
        (
            "ring",
            "xs",
            "Return the longest run of consecutive ones in a circular list of zeros and ones. A run can wrap around but can use each index at most once. Empty gives 0.",
            [([v], ring(v)) for v in circular],
        ),
        (
            "pairs",
            "xs",
            "Given a list of integers, count the index pairs i < j with xs[i] + xs[j] == 0. Count each pair of indices once even when values repeat.",
            [
                ([v], sum(x + y == 0 for x, y in itertools.combinations(v, 2)))
                for v in rugged
            ],
        ),
        (
            "leaders",
            "xs",
            "Return a list of indices i in increasing order such that xs[i] is strictly greater than every value to its right. The last index always qualifies. Input is a list of integers, possibly empty.",
            [
                ([v], [i for i, x in enumerate(v) if all(x > y for y in v[i + 1 :])])
                for v in rugged
            ],
        ),
    ]
    defs = {"core": defs, "challenge": harder, "both": defs + harder}[suite]
    return {
        "code." + name: dict(
            id="code." + name,
            group=name,
            kind="function",
            prompt=f"Write only one Python 3 function def f({params}): with no imports. "
            + task,
            expected="A working function passing all 16 hidden checks",
            examples=tests,
        )
        for name, params, task, tests in defs
    }
