"""Reproduce a failure on smaller valid inputs without editing or re-scoring the original panel."""

from .code_checks import parse_function, Interpreter, exact, Unsupported
import itertools


def reference(item, args):
    """Independent small-input oracle for the 12 supported Python tasks."""
    k = item["group"]
    xs = args[0]
    if k == "overlap":
        a, b, c, d = args
        if b < a or d < c:
            raise ValueError("invalid interval")
        return max(0, min(b, d) - max(a, c))
    n = len(xs)
    if k == "first":
        counts = {}
        for c in xs:
            counts[c] = counts.get(c, 0) + 1
        return next((i for i, c in enumerate(xs) if counts[c] == 1), -1)
    if k == "stable":
        result = []
        for a in xs:
            if a not in result:
                result.append(a)
        return result
    if k == "running":
        return [sum(xs[:i]) for i in range(1, n + 1)]
    if k == "second":
        return max((x for x in xs if x < max(xs)), default=None)
    if k == "runs":
        last = None
        best = cur = 0
        for c in xs:
            cur = cur + 1 if c == last else 1
            last = c
            best = max(cur, best)
        return best
    if k == "balance":
        left = 0
        for i, v in enumerate(xs):
            if 2 * left + v == sum(xs):
                return i
            left += v
        return -1
    if k == "odd":
        return [x**2 for x in xs if x % 2]
    if k == "leaders":
        return [i for i, x in enumerate(xs) if i == n - 1 or x > max(xs[i + 1 :])]
    if k == "pairs":
        return sum(xs[:i].count(-x) for i, x in enumerate(xs))
    if k == "ring":
        if any(x not in (0, 1) for x in xs):
            raise ValueError("nonbinary")
        return min(
            n,
            max((len(list(g)) for x, g in itertools.groupby(xs + xs) if x), default=0),
        )
    if k == "bounded":
        cap = args[1]
        if cap < 0:
            raise ValueError("negative length")
        prefix = [0, *itertools.accumulate(xs)]
        return max(
            (
                prefix[i] - min(prefix[max(0, i - cap) : i])
                for i in range(1, n + 1)
                if cap
            ),
            default=None,
        )
    raise ValueError("unknown task")


def rank(args):
    return (
        sum(len(x) for x in args if type(x) in (list, str)),
        sum(
            abs(x)
            if type(x) is int
            else sum(abs(y) for y in x)
            if type(x) is list
            else len(x)
            for x in args
        ),
    )


def simpler(args):
    for i, x in enumerate(args):

        def put(y):
            return args[:i] + [y] + args[i + 1 :]

        if type(x) is int:
            for t in (0, 1, -1):
                if abs(t) < abs(x):
                    yield put(t)
        elif type(x) in (list, str):
            for size in range(len(x), 0, -1):
                for j in range(len(x) - size + 1):
                    yield put(x[:j] + x[j + size :])
            if type(x) is list:
                for j, num in enumerate(x):
                    for t in (0, 1, -1):
                        if abs(t) < abs(num):
                            yield put(x[:j] + [t] + x[j + 1 :])


def reduce_failure(item, rows, observed, limit=96):
    """Keep the full pass/fail pattern. Unknown and truncated programs never become witnesses."""
    if any(r["flags"] is None or r["relaxed"] for r in observed):
        return None
    examples = item["examples"]
    options = []
    for pos, (args, wanted) in enumerate(examples):
        if not exact(reference(item, args), wanted):
            raise ValueError("oracle mismatch " + item["id"])
        pattern = [obs["flags"][pos] for obs in observed]
        if all(pattern):
            continue
        priority = (
            0 if any(pattern[:2]) and not pattern[2] else 1 if any(pattern) else 2
        )
        options.append((priority, rank(args), pos, pattern))
    if not options:
        return None
    _, _, pos, pattern = min(options)
    start = list(examples[pos][0])
    try:
        parsed = [parse_function(row["answer"], len(start)) for row in rows]
    except (SyntaxError, ValueError, Unsupported, RecursionError):
        return None

    def reproduce(args):
        try:
            target = reference(item, args)
            vals = []
            for fn in parsed:
                try:
                    val = Interpreter().run(fn, args)
                    if exact(val, target):
                        vals.append("pass")
                    elif type(val) in (int, float, bool, str, type(None)):
                        vals.append(repr(val)[:60])
                    elif (
                        type(val) in (list, tuple)
                        and len(val) <= 24
                        and all(
                            type(x) in (int, float, bool, str, type(None)) for x in val
                        )
                    ):
                        vals.append(repr(val)[:80])
                    else:
                        vals.append("incorrect " + type(val).__name__)
                except (
                    ArithmeticError,
                    LookupError,
                    TypeError,
                    ValueError,
                    StopIteration,
                ) as e:
                    vals.append(type(e).__name__)
            if [v == "pass" for v in vals] == pattern:
                return dict(expected=target, outcomes=vals)
        except (ValueError, Unsupported, RecursionError):
            return None

    args = start
    saved = reproduce(args)
    if not saved:
        return None
    count = 0
    while count < limit:
        for trial in simpler(args):
            if count >= limit:
                break
            count += 1
            result = reproduce(trial)
            if result and rank(trial) < rank(args):
                args, saved = trial, result
                break
        else:
            break
    return dict(index=pos, arguments=args, shrunk=args != start, probes=count, **saved)
