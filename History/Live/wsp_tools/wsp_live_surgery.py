"""Answer-aware transactions for PyTorch surgery and native Strata profiles."""

import copy, hashlib, json, os, tempfile
from pathlib import Path

try:
    from .lab189_chain.wsp_chaintrace import (
        compare,
        trace as _trace,
        digest,
        validate,
        need,
    )
except ImportError:
    try:
        from lab189_chain.wsp_chaintrace import (
            compare,
            trace as _trace,
            digest,
            validate,
            need,
        )
    except ImportError:
        from wsp_chaintrace import compare, trace as _trace, digest, validate, need


def immutable(path, data):
    path = Path(path)
    raw = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1
    ).encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)
    return hashlib.sha256(raw).hexdigest()


def checked(rows):
    rows = copy.deepcopy(list(rows))
    need(len(rows) > 0, "no graded rows")
    for r in rows:
        validate(r)
        need(
            bool(r.get("ids"))
            and r.get("layer") is None
            and r.get("forced") in (None, False)
            and r.get("force", [-1])[0] == -1
            and r.get("requested", r.get("limit")) == r.get("limit")
            and not r.get("diagnostic", False),
            "non-free evaluation",
        )
        if "pieces" in r:
            need(isinstance(r["pieces"], list), "invalid pieces")
        if "checks" in r:
            bits = r["checks"]
            need(
                isinstance(bits, list)
                and bits
                and all(v is None or type(v) is bool for v in bits),
                "invalid input outcomes",
            )
            need(
                (r["ok"] is None and all(v is None for v in bits))
                or (all(v is not None for v in bits) and r["ok"] is all(bits)),
                "inconsistent input outcomes",
            )
    need(len({r["id"] for r in rows}) == len(rows), "duplicate case ID")
    return {r["id"]: r for r in rows}


def _check_shape(a, b):
    need(len(a.get("checks", [])) == len(b.get("checks", [])), "input panel drift")
    if a["ids"] == b["ids"] and a["stop"] == b["stop"]:
        need(a.get("checks") == b.get("checks"), "input grader drift")


def _input_moves(refs, after):
    lost, won = {}, {}
    for k, r in after.items():
        for source in refs:
            _check_shape(source[k], r)
        for i, bit in enumerate(r.get("checks", [])):
            before = [ref[k]["checks"][i] for ref in refs]
            if True in before and bit is False:
                lost.setdefault(k, []).append(i)
            if all(y is False for y in before) and bit is True:
                won.setdefault(k, []).append(i)
    return lost, won


def trace(nodes):
    """Follow individual input outcomes along each branch, including within partially correct functions."""
    result = _trace(nodes)
    history = {}
    for node, record in zip(nodes, result):
        current = checked(node["rows"])
        parent = node["parent"]
        if parent is None:
            known, active, first = {}, {}, {}
        else:
            last, origin, ongoing, initial = history[parent]
            known, active, first = origin.copy(), ongoing.copy(), initial.copy()
            for k, r in current.items():
                _check_shape(last[k], r)
        restored = []
        for k, r in current.items():
            for pos, bit in enumerate(r.get("checks", [])):
                idx = k, pos
                if bit is True:
                    if idx in active:
                        restored.append(active.pop(idx))
                    known[idx] = node["name"]
                elif bit is False and idx in known and idx not in active:
                    row = dict(
                        id=k,
                        index=pos,
                        last_good=known[idx],
                        first_observed_bad=node["name"],
                        adjacent=known[idx] == parent,
                    )
                    active[idx] = row
                    first.setdefault(idx, row)
        history[node["name"]] = (current, known, active, first)
        if any("checks" in r for r in current.values()):
            record.update(
                input_first_losses=list(first.values()),
                input_open_losses=list(active.values()),
                input_restored=restored,
            )
    return result


def prefix_leads(a, b):
    """Track only decisions reached under the same input. Later margins are not comparable."""
    first = compare(a, b)["first"]
    if not ("scores" in a and "scores" in b):
        return None
    n = min(len(a["ids"]), len(b["ids"]))
    end = n if first is None else min(n, first)
    points = []
    for i in range(end):
        l, r = [x["scores"][i]["logits"] for x in (a, b)]
        left, right = l[0] - l[1], r[0] - r[1]
        points.append(
            dict(
                position=i,
                token=a["ids"][i],
                before=left,
                after=right,
                drop=left - right,
            )
        )
    if not points:
        return None
    hardest = min(points, key=lambda r: r["after"])
    worst = max(points, key=lambda r: r["drop"])
    return dict(
        count=end,
        weakest=hardest,
        largest_drop=worst,
        watch=bool(
            a["ok"] and b["ok"] and hardest["after"] <= 0.10 and hardest["drop"] >= 0.05
        ),
    )


def decision(parent, proposal, protected=(), require_gain=True):
    """Every earlier success must survive. Unknown, incomplete, or incomparable evidence blocks promotion."""
    a, b = checked(parent), checked(proposal)
    refs = [a] + [checked(x) for x in protected]
    need(all(r.keys() == b.keys() for r in refs), "different case panels")
    changes = [compare(a[k], b[k]) for k in sorted(a)]
    for ref in refs[1:]:
        for k, v in b.items():
            compare(ref[k], v)
    wanted = {k for k in b if any(r[k]["ok"] is True for r in refs)}
    gains = sorted(
        k
        for k in b
        if a[k]["ok"] is False and a[k]["stop"] == "stop" and b[k]["ok"] is True
    )
    input_losses, input_gains = _input_moves(refs, b)
    dropped = sorted(k for k in wanted if b[k]["ok"] is not True)
    pending = sorted(
        k
        for k in b
        if any(r[k]["ok"] is None or r[k]["stop"] != "stop" for r in refs + [b])
    )
    near = {k: z for k in a if (z := prefix_leads(a[k], b[k])) and z["watch"]}
    return dict(
        near_ties=near,
        n=len(a),
        baseline=sum(v["ok"] is True for v in a.values()),
        candidate=sum(v["ok"] is True for v in b.values()),
        gains=gains,
        required=len(wanted),
        missing=dropped,
        pending=pending,
        rewritten=sorted(x["id"] for x in changes if x["rewritten"]),
        forks=[x for x in changes if x["state"] != "equal"],
        input_losses=input_losses,
        input_gains=input_gains,
        eligible=not dropped
        and not input_losses
        and not pending
        and (bool(gains) or not require_gain),
        previous=digest(a),
        proposed=digest(b),
        references=[digest(r) for r in refs],
    )


def repeat(left, right, *, allow_equivalent=True):
    a, b = checked(left), checked(right)
    need(a.keys() == b.keys(), "repeat coverage")
    alternate = []
    for k in a:
        z = compare(a[k], b[k])
        _check_shape(a[k], b[k])
        if z["state"] == "equal":
            continue
        need(
            allow_equivalent
            and z["rewritten"]
            and a[k]["stop"] == b[k]["stop"] == "stop",
            "unstable repetition " + k,
        )
        alternate.append(k)
    return sorted(alternate)


def paired(parent, proposal, protected=(), *, require_gain=True):
    panels = [parent, proposal, *protected]
    n = len(parent)
    need(
        n >= 2 and all(len(g) == n for g in panels),
        "require two or more matched passes per checkpoint",
    )
    audits = []
    for g in panels:
        audits.append([repeat(g[0], g[i]) for i in range(1, n)])
    result = decision(parent[0], proposal[0], [g[0] for g in protected], require_gain)
    result.update(passes=n, repeat_rewrites=audits, evidence=digest(panels))
    return result


def compatible_rows(ref, trial):
    """Explicitly audit a changed case panel without treating mismatches as regressions."""
    a, b = checked(ref), checked(trial)
    need(a.keys() == b.keys(), "panel drift")
    for key in a:
        compare(a[key], b[key])
        _check_shape(a[key], b[key])


class LiveChain:
    """Bind an isolated deterministic evaluation to a live edit. The caller owns the model exclusively."""

    def __init__(
        self,
        observe,
        *,
        references=(),
        directory=None,
        require_gain=True,
        repeat_check=True,
    ):
        self.observe = observe
        self.references = [list(checked(rows).values()) for rows in references]
        self.require_gain = require_gain
        self.repeat_check = repeat_check
        self.directory = None if directory is None else Path(directory)
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=False)
        self.events = []
        self.repetitions = []

    def _repeat(self, rows, model):
        second = list(checked(self.observe(model)).values())
        return dict(rewrites=repeat(rows, second), rows=second)

    def baseline(self, model):
        rows = list(checked(self.observe(model)).values())
        for ref in self.references:
            compatible_rows(rows, ref)
        if self.repeat_check:
            self.repetitions.append(self._repeat(rows, model))
        return rows

    def assess(self, model, parent, label, *, limits=True, identity=None):
        rows = list(checked(self.observe(model)).values())
        verdict = decision(parent, rows, self.references, self.require_gain)
        replay = self._repeat(rows, model) if self.repeat_check else None
        verdict.update(
            label=label,
            limits=bool(limits),
            accepted=bool(limits) and verdict["eligible"],
        )
        nodes = [
            dict(name="parent", parent=None, rows=parent),
            dict(name="proposed", parent="parent", rows=rows),
        ]
        result = dict(
            identity=identity,
            verdict=verdict,
            checkpoints=nodes,
            trace=trace(nodes),
            references=self.references,
            replay=replay,
            baseline_replay=self.repetitions[-1]
            if self.repeat_check and self.repetitions
            else None,
        )
        if self.directory is not None:
            verdict["record"] = str(len(self.events)).zfill(6) + ".json"
            immutable(self.directory / verdict["record"], result)
        self.events.append(copy.deepcopy(verdict))
        return verdict


def trace_tree(tree, observer=None, *, destination=None):
    """Re-evaluate every branch on the same new questions and restore HEAD even on failure."""
    chain = observer or tree.chain
    need(chain is not None, "missing observer")
    if __package__:
        from .wsp_surgery import _evaluation
    else:
        from wsp_surgery import _evaluation
    head = tree.head_id
    # Refuse to overwrite a user's unrecorded changes.
    tree.verify_current()
    nodes = []
    replays = {}
    try:
        with _evaluation(tree.model):
            for cid in sorted(tree.commits, key=lambda key: len(tree._lineage(key))):
                tree.checkout(cid)
                commit = tree.commits[cid]
                rows = chain.baseline(tree.model)
                tree.verify_current()
                nodes.append(
                    dict(
                        name=cid, parent=commit.parent_id, rows=rows, label=commit.label
                    )
                )
                if chain.repeat_check:
                    replays[cid] = chain.repetitions[-1]
    finally:
        tree.checkout(head)
    result = dict(head=head, checkpoints=nodes, replays=replays, trace=trace(nodes))
    result = json.loads(json.dumps(result, allow_nan=False))
    if destination is not None:
        immutable(destination, result)
    return result


def with_tokens(row, item, tokenizer, context, rubric):
    return dict(
        row,
        prompt=item["prompt"],
        expected=item["expected"],
        context=context,
        rubric=digest([rubric, item]),
        tokenizer=tokenizer,
    )


def hf_observer(
    tokenizer,
    cases,
    *,
    tokenizer_id,
    context,
    grade,
    grade_id,
    max_new_tokens=48,
    reset=None,
    token_scores=False,
):
    """A greedy complete-answer observer. No generated code is executed. reset must clear external adaptive state."""
    import torch

    cases = copy.deepcopy(list(cases))
    need(
        bool(cases)
        and len({c["id"] for c in cases}) == len(cases)
        and type(max_new_tokens) is int
        and max_new_tokens > 0,
        "case count or budget",
    )

    @torch.inference_mode()
    def observe(model):
        results = []
        seen = set()
        for item in cases:
            if reset:
                reset(model)
            tokens = tokenizer(item["prompt"], return_tensors="pt")
            device = model.get_input_embeddings().weight.device
            batch = {
                k: v.to(device)
                for k, v in tokens.items()
                if k in ("input_ids", "attention_mask")
            }
            prompt = batch["input_ids"][0].tolist()
            need(tuple(prompt) not in seen, "duplicate tokenized prompt")
            seen.add(tuple(prompt))
            generated = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=token_scores,
                **({"output_scores": True} if token_scores else {}),
            )
            out = generated.sequences if token_scores else generated
            need(out.ndim == 2 and out.shape[0] == 1, "unexpected generated batch")
            seq = out[0].tolist()
            if not getattr(model.config, "is_encoder_decoder", False):
                need(seq[: len(prompt)] == prompt, "changed input tokens")
                seq = seq[len(prompt) :]
            eos = getattr(model.generation_config, "eos_token_id", None)
            if eos is None:
                eos = tokenizer.eos_token_id
            stop = (
                "stop"
                if seq and seq[-1] in (eos if isinstance(eos, (list, tuple)) else [eos])
                else "length"
            )
            ans = tokenizer.decode(seq, skip_special_tokens=True).strip()
            mark = grade(item, ans) if stop == "stop" else None
            extra = {}
            if isinstance(mark, dict) and "checks" in mark:
                extra["checks"] = mark["checks"]
                mark = mark["ok"]
            elif (
                stop != "stop"
                and item.get("kind") == "function"
                and item.get("examples")
            ):
                extra["checks"] = [None] * len(item["examples"])
            r = dict(
                id=item["id"],
                prompt_ids=prompt,
                ids=seq,
                answer=ans,
                stop=stop,
                ok=mark,
                free=True,
                **extra,
            )
            if hasattr(tokenizer, "convert_ids_to_tokens"):
                r["pieces"] = [
                    str(piece) for piece in tokenizer.convert_ids_to_tokens(seq)
                ]
            if token_scores:
                scores = generated.scores
                need(0 < len(scores) <= len(seq), "no decision scores")
                if getattr(model.config, "is_encoder_decoder", False):
                    # Teacher start IDs precede actual generated decisions.
                    seq = seq[-len(scores) :]
                    r["ids"] = seq
                    if "pieces" in r:
                        r["pieces"] = r["pieces"][-len(seq) :]
                need(len(scores) == len(seq), "unmatched decision scores")
                r["scores"] = []
                for pos, (tok, z) in enumerate(zip(seq, scores)):
                    need(
                        z.ndim == 2 and z.shape[0] == 1 and z.shape[1] >= 2,
                        "score shape",
                    )
                    logits, index = z[0].float().topk(2)
                    need(
                        bool(torch.isfinite(logits).all())
                        and float(z[0, tok].float()) == float(logits[0]),
                        "forced or invalid decision",
                    )
                    runner = next(int(x) for x in index.tolist() if x != tok)
                    r["scores"].append(
                        dict(
                            k=pos,
                            preferred=tok,
                            second=runner,
                            emitted=tok,
                            logits=logits.tolist(),
                        )
                    )
            results.append(
                with_tokens(
                    r,
                    item,
                    tokenizer_id,
                    digest([context, max_new_tokens, "greedy"]),
                    grade_id,
                )
            )
        return results

    return observe


def dispatch(model):
    """Intercept only the explicit --chain subcommand, before importing an HTTP launcher."""
    import sys

    if len(sys.argv) < 2 or sys.argv[1] != "--chain":
        return
    path = Path(__file__).resolve().parent
    from subprocess import run

    script = path / "lab190_live" / "run_live.py"
    need(script.is_file(), "live lab not installed")
    raise SystemExit(
        run(
            [
                sys.executable,
                "-B",
                str(script),
                *([model] if model else []),
                *sys.argv[2:],
            ],
            cwd=Path.cwd(),
        ).returncode
    )
