"""Compare matched token runs and follow capability losses along a checkpoint tree. Standard library only."""

import argparse, json, hashlib, difflib, math
from pathlib import Path


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(obj):
    return hashlib.sha256(
        json.dumps(
            obj,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def split(a, b):
    """First unmatched token under the actual common prefix, including one-sided stops."""
    n = min(len(a), len(b))
    return next((k for k in range(n) if a[k] != b[k]), n if len(a) != len(b) else None)


def outcome(a, b):
    if a is None or b is None:
        return "review"
    if a == b:
        return "kept" if a else "unresolved"
    return "loss" if a else "gain"


def required(rows):
    """Union of demonstrated wins. Unknown grades can never discharge a requirement."""
    need(
        bool(rows) and bool(rows[0]) and all(set(r) == set(rows[0]) for r in rows),
        "incomplete panels",
    )
    return {k for k in rows[0] if any(r[k] is True for r in rows)}


def retain(anchors, candidate):
    targets = required(anchors)
    need(set(candidate) == set(anchors[0]), "candidate coverage")
    return dict(
        targets=len(targets),
        missing=sorted(k for k in targets if candidate[k] is not True),
        extra=sorted(k for k, v in candidate.items() if v is True and k not in targets),
        review=sorted(k for k, v in candidate.items() if v is None),
    )


def validate(r):
    need(isinstance(r, dict), "malformed answer")
    need(
        all(
            type(r.get(k)) == str and r[k] for k in ("id", "context", "tokenizer", "stop", "rubric")
        ),
        "missing identity",
    )
    need(
        "ok" in r
        and (r["ok"] is None or type(r["ok"]) == bool)
        and isinstance(r.get("answer"), str),
        "grade must be true, false or null",
    )
    for field in ("prompt_ids", "ids"):
        arr = r.get(field)
        need(
            isinstance(arr, list) and all(type(i) == int and i >= 0 for i in arr),
            "invalid " + field,
        )
    need(
        r["prompt_ids"] and r.get("free") is True,
        "diagnostic or unmatched run cannot be scored",
    )
    need(
        r["stop"] in ("stop", "length") and (r["stop"] != "length" or r["ok"] is not True),
        "bad stop or truncation",
    )
    if "pieces" in r:
        need(
            len(r["pieces"]) == len(r["ids"]) and all(isinstance(t, str) for t in r["pieces"]),
            "pieces",
        )
    if "scores" in r:
        need(len(r["scores"]) == len(r["ids"]), "scores")
        for i, (s, t) in enumerate(zip(r["scores"], r["ids"])):
            need(
                s["k"] == i
                and s["preferred"] == s["emitted"] == t
                and len(s["logits"]) == 2
                and all(math.isfinite(v) for v in s["logits"])
                and s["logits"][0] >= s["logits"][1],
                "invalid greedy choice",
            )


def compare(a, b, *, details=True):
    validate(a)
    validate(b)
    for field in ("id", "prompt_ids", "context", "tokenizer", "rubric"):
        need(a[field] == b[field], "incomparable " + field)
    x, y = a["ids"], b["ids"]
    i = split(x, y)
    state = "tokens" if i is not None else ("stop" if a["stop"] != b["stop"] else "equal")
    if state == "equal":
        need(a["answer"] == b["answer"] and a["ok"] == b["ok"], "grader or decoder drift")
    if i is None and state == "stop":
        i = len(x)

    def point(r):
        if i is None:
            return None
        if i >= len(r["ids"]):
            return dict(token=None, piece="<" + r["stop"] + ">")
        obj = dict(token=r["ids"][i], piece=r["pieces"][i] if "pieces" in r else str(r["ids"][i]))
        if "scores" in r:
            s = r["scores"][i]
            obj.update(second=s["second"], lead=s["logits"][0] - s["logits"][1])
        return obj

    spans = []
    limited = i is not None and details and (len(x)-i)*(len(y)-i)>4_000_000
    if i is not None and details and not limited:
        # Anchor at the *true* prefix. Equal later pieces need not imply equal hidden states.
        spans = [
            (mode, l + i, r + i, u + i, v + i)
            for mode, l, r, u, v in difflib.SequenceMatcher(
                None, x[i:], y[i:], autojunk=False
            ).get_opcodes()
        ]
    return dict(
        id=a["id"],
        verdict=outcome(a["ok"], b["ok"]) if a["stop"] == b["stop"] == "stop" else "review",
        state=state,
        first=i,
        prefix=len(x) if i is None else i,
        left=point(a),
        right=point(b),
        same_text=a["answer"] == b["answer"],
        spans=spans,
        **({'spans_omitted': True} if limited else {}),
        rewritten=state != "equal" and a["ok"] is True and b["ok"] is True,
    )


def trace(nodes):
    """Input is a parent-first list. Siblings never share a regression history."""
    index = {}
    result = []
    seen = {}
    open_losses = {}
    first_loss = {}
    root = None
    for n in nodes:
        name = n["name"]
        p = n["parent"]
        rows = n["rows"]
        need(
            isinstance(name, str)
            and name
            and name not in index
            and (p in index if p is not None else root is None),
            "duplicate, orphan or extra root",
        )
        need(
            rows and len({r["id"] for r in rows}) == len(rows),
            "empty or duplicate rows",
        )
        for r in rows:
            validate(r)
        d = index[name] = {r["id"]: r for r in rows}
        state = seen[name] = dict(seen.get(p, {}))
        active = open_losses[name] = dict(open_losses.get(p, {}))
        firsts = first_loss[name] = dict(first_loss.get(p, {}))
        edges = []
        restored = []
        uncertain = []
        if p is None:
            root = name
        else:
            need(d.keys() == index[p].keys(), "different cohort")
            for k, v in d.items():
                pair = compare(index[p][k], v)
                if pair["state"] != "equal":
                    edges.append(pair)
                if v["stop"] == "stop" and v["ok"] is False and k in state and k not in active:
                    loss = dict(
                        last_good=state[k],
                        first_observed_bad=name,
                        adjacent=state[k] == p,
                    )
                    active[k] = loss
                    firsts.setdefault(k, loss)
                elif v["ok"] is True and k in active:
                    restored.append(dict(id=k, **active.pop(k)))
        for k, v in d.items():
            if v["ok"] is True:
                state[k] = name
            if v["ok"] is None or v["stop"] != "stop":
                uncertain.append(k)
        result.append(
            dict(
                name=name,
                parent=p,
                hash=digest(n),
                correct=sum(v["ok"] is True for v in rows),
                total=len(d),
                events=edges,
                restored=restored,
                open_losses=active,
                first_losses=firsts,
                review=uncertain,
                missing=sorted(k for k in state if d[k]["ok"] is not True),
            )
        )
    need(result, "no checkpoints")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nodes", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = trace(json.loads(a.nodes.read_bytes()))
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
