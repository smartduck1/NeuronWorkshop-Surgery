"""Command line shared by Antigravity's native labs and --chain launch paths."""

from pathlib import Path
import sys, os, json, argparse, math

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
# Older labs can contain different implementations with the same module names.
# Preserve the intended order and keep this lab and its matching tools first.
roots = (
    HERE,
    TOOLS,
    TOOLS / "lab189_chain",
    TOOLS / "lab187_repair",
    TOOLS / "lab187_cross",
    TOOLS / "lab188",
)
sys.path[1:1] = [str(p) for p in roots if p.is_dir()]
from live_results import show, verify_evidence, write_evidence, MODES, need, digest
from wsp_live_surgery import immutable


def environment():
    ai = Path(os.environ.get("CHAIN_AI", Path.home() / "AI"))
    pool = Path(os.environ.get("CHAIN_POOL", ai / "wsp_tools/lab187_cross"))
    need(pool.is_dir(), "Local model ledger is required for live testing")
    os.environ.update(
        CHAIN_AI=str(ai),
        CHAIN_POOL=str(pool),
        CHAIN_REPAIR=str(pool.parent / "lab187_repair"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    for p in (
        pool.parent / "lab189_chain",
        pool.parent / "lab187_repair",
        pool,
        pool.parent / "lab188",
    ):
        if str(p) not in sys.path:
            sys.path.append(str(p))


def cohort(path):
    z = json.loads(Path(path).read_bytes())
    need(isinstance(z, list) and z, "use a nonempty list of graded cases")
    for x in z:
        need(
            all(
                type(x.get(k)) == str and x[k].strip()
                for k in ("id", "group", "prompt", "kind")
            ),
            "missing field",
        )
        s = x["prompt"]
        need(
            len(s) <= 3000 and "<|" not in s and "|>" not in s,
            "oversized prompt or special control string",
        )
        g = x["expected"]
        need(
            {
                "int": type(g) == int,
                "decimal": type(g) in (float, int) and math.isfinite(g),
                "array": type(g) == list and all(type(v) == int for v in g),
                "word": type(g) == str and g.isalpha(),
            }.get(x["kind"]),
            "invalid reference",
        )
    need(
        len({x["id"] for x in z}) == len({x["prompt"].strip() for x in z}) == len(z),
        "duplicate case",
    )
    return {x["id"]: x for x in z}


def run_cases(args):
    from repair import causal, loadrun
    from collect import build_panel
    from wsp_q4_trace import read, sha

    deck = cohort(args.cases)
    folder = args.out.resolve()
    need(2 <= args.passes <= 20, "supply 2 to 20 repetitions")
    source = args.weights.resolve()
    need(source.is_file(), "missing candidate")
    folder.mkdir(parents=True, exist_ok=False)
    initial = sha(source)
    immutable(
        folder / "plan.json",
        dict(deck=deck, weights=initial, passes=args.passes, model=args.model),
    )
    if args.model == "inkling":
        from ink_native import InkSession as Session, base, edit
    else:
        from q_native import QSession as Session, packed
    modes = list(MODES)
    with Session(folder / "run") as b:
        if args.model == "inkling":
            # Resolve once. Keep the exact byte-verified profile in memory for this run.
            spec = [base, edit, source]
            fingerprints = [b.weights.pack(x)[0] for x in spec]
        else:
            spec = [
                packed(b.weights.old),
                packed(b.weights.new),
                b.weights.load(source),
            ]
            fingerprints = [x[0] for x in spec]
        need(len(set(fingerprints)) == 3, "duplicate proposal")
        profiles = dict(zip(modes, fingerprints))
        need(sha(source) == initial, "candidate changed")
        first = [{} for _ in modes]
        for run in range(args.passes):
            for i, k in enumerate(list(deck) if run % 2 == 0 else list(reversed(deck))):
                # Rotate and reverse order to expose reuse or state leakage.
                offset = (list(deck).index(k) + run) % 3
                order = [(offset + j) % 3 for j in range(3)]
                for j in order:
                    row = b.run(deck[k], spec[j], f"compare.{modes[j]}.{run}")[0]
                    need(
                        row.get("profile", row["mask"]) == fingerprints[j],
                        "runtime profile changed",
                    )
                    if run == 0:
                        first[j][k] = row
                print("pass", run + 1, i + 1, "/", len(deck), flush=True)
        causes = (
            causal(
                b, deck, first[0], first[2], spec[0], spec[2], args.model == "inkling"
            )
            if args.diagnose
            else []
        )
    need(sha(source) == initial, "weight drift")
    data = loadrun(folder / "run")
    cfg = read(folder / "run/config.json")
    raw = {
        m: [
            [r for r in data if r["tag"] == f"compare.{m}.{j}"]
            for j in range(args.passes)
        ]
        for m in modes
    }
    panel = build_panel(args.model, deck, raw, cfg["tokenizer"], digest(cfg))
    blob = dict(
        model=args.model,
        version=1,
        panels=dict(custom=panel),
        causes=causes,
        source=dict(
            proposal=initial,
            engine=cfg["engine"],
            masks=profiles,
            reference=sha(folder / "run/complete.json"),
        ),
    )
    report = write_evidence(folder / "evidence.json.gz", blob)
    immutable(folder / "result.json", report)
    from visual_report import render

    render([report], folder / "result.html")
    show(report)


def main():
    ap = argparse.ArgumentParser(
        description="Compare free answers and replay affected checkpoints. All profiles stay separate from the launcher."
    )
    ap.add_argument("model", choices=["inkling", "qwen"])
    sub = ap.add_subparsers(dest="operation", required=True)
    replay = sub.add_parser(
        "verify", help="offline replay and regrade of recorded evidence"
    )
    replay.add_argument("--file", type=Path)
    replay.add_argument("--html", type=Path, help="new offline viewer path")
    replay.add_argument("--json", type=Path, help="new file for full checkpoint trace")
    if sys.argv[1:2] == ["qwen"]:
        spot = sub.add_parser(
            "pinpoint",
            help="isolate a confirmed Qwen loss across all 32 coda edit combinations",
        )
        spot.add_argument("--file", type=Path, required=True)
        spot.add_argument("--weights", type=Path, required=True)
        spot.add_argument("--id", required=True)
        spot.add_argument("--out", type=Path, required=True)
        spot.add_argument("--correct", choices=MODES, default="base")
        spot.add_argument("--failed", choices=MODES, default="donor")
        spot.add_argument(
            "--extend",
            action="store_true",
            help="also revisit token cutoffs with a separate 128-token allowance",
        )
    demo = sub.add_parser(
        "compare", help="grade a new local adapter with repeated GPU inference"
    )
    demo.add_argument("--weights", type=Path, required=True)
    demo.add_argument("--cases", type=Path, required=True)
    demo.add_argument("--out", type=Path, required=True)
    demo.add_argument("--passes", type=int, default=2)
    demo.add_argument(
        "--diagnose",
        action="store_true",
        help="separate activation and token interventions for the first gain and loss",
    )
    test = sub.add_parser(
        "study", help="repeat the entire search and held-out evaluation"
    )
    test.add_argument("--out", type=Path, required=True)
    test.add_argument(
        "--previous-search",
        type=Path,
        help="prior Qwen study folder, use only its observed development losses for protection",
    )
    challenge = sub.add_parser(
        "challenge",
        help="make an independent 20-question arithmetic and program-tracing panel",
    )
    challenge.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="existing case list to avoid",
    )
    challenge.add_argument("--seed", type=int, help="deterministic optional seed")
    challenge.add_argument("--out", type=Path, required=True)
    if sys.argv[1:2] == ["inkling"]:
        follow = sub.add_parser(
            "refit",
            help="fit controller signals on a completed study, with a separate fresh panel",
        )
        follow.add_argument("--study", type=Path, required=True)
        follow.add_argument("--cases", type=Path, required=True)
        follow.add_argument("--out", type=Path, required=True)
        check = sub.add_parser(
            "load-check", help="independent replay with and without drafting"
        )
        check.add_argument("--study", type=Path, required=True)
        check.add_argument("--refit", type=Path)
        check.add_argument("--out", type=Path, required=True)
    extend = sub.add_parser(
        "extend", help="recheck all cutoffs separately with a longer budget"
    )
    extend.add_argument("--file", type=Path)
    extend.add_argument("--weights", type=Path, required=True)
    extend.add_argument("--out", type=Path, required=True)
    extend.add_argument("--budget", type=int, default=128)
    code = sub.add_parser(
        "code", help="generate Python functions and evaluate unseen inputs twice"
    )
    code.add_argument("--weights", type=Path, required=True)
    code.add_argument("--second", type=Path, help="optional second experimental file")
    code.add_argument("--seed", type=int, default=119802)
    code.add_argument("--suite", choices=["core", "challenge", "both"], default="both")
    code.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.operation == "verify":
        path = a.file or HERE / "evidence" / (a.model + ".json.gz")
        h = (
            None
            if a.file
            else json.loads((HERE / "evidence/index.json").read_bytes())[a.model]
        )
        result = verify_evidence(path, h)
        need(result["model"] == a.model, "wrong model")
        if a.html:
            from visual_report import render

            render([result], a.html)
        if a.json:
            immutable(a.json, result)
        show(result)
        return
    environment()
    if a.operation == "pinpoint":
        import pinpoint

        pinpoint.run(
            a.file,
            a.weights.resolve(),
            a.id,
            a.out.resolve(),
            a.correct,
            a.failed,
            a.extend,
        )
        return
    if a.operation == "code":
        import functional

        functional.run(
            a.model,
            [x.resolve() for x in (a.weights, a.second) if x],
            a.out,
            a.seed,
            suite=a.suite,
        )
        return
    if a.operation == "extend":
        from length_probe import longer

        evidence = a.file or HERE / "evidence" / (a.model + ".json.gz")
        longer(a.model, evidence, a.weights.resolve(), a.out.resolve(), a.budget)
        return
    if a.operation == "challenge":
        import secrets, gzip
        from q_refine import choose_reserve

        seed = a.seed if a.seed is not None else secrets.randbits(48)
        previous = []
        for file in a.exclude:
            previous.extend(cohort(file).values())
        for file in (HERE / "evidence").glob("*.json.gz"):
            frozen = json.loads(gzip.decompress(file.read_bytes()))
            for group in frozen["panels"].values():
                previous.extend(group["cases"].values())
        generated = choose_reserve(dict(enumerate(previous)), seed)
        # Never reuse a checkpoint ID even if the text is different.
        fresh = [
            dict(r, id="case-" + digest(r["prompt"])[:20]) for r in generated.values()
        ]
        need(
            len(fresh) == 20
            and not {r["id"] for r in fresh}.intersection(r["id"] for r in previous),
            "duplicate question",
        )
        immutable(a.out, fresh)
        print("Saved", len(fresh), "questions. Seed", seed, "Panel", digest(fresh))
        return
    if a.operation == "compare":
        run_cases(a)
    if a.operation == "load-check":
        import loader_audit

        loader_audit.run(a.study / "reference", a.study / "study", a.out, a.refit)
    if a.operation == "refit":
        import ink_selective

        ink_selective.run(a.study / "reference", a.study / "study", a.cases, a.out)
    if a.operation == "study":
        need(
            a.model == "qwen" or a.previous_search is None,
            "previous-search applies to Qwen only",
        )
        from collect import from_study

        out = a.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        if a.model == "inkling":
            import ink_compare, ink_repair

            ink_compare.run(out / "reference")
            ink_repair.run(out / "reference", out / "study")
        else:
            import q_repair

            q_repair.run(out / "study", a.previous_search)
        raw = from_study(a.model, out / "study", out / "reference")
        show(write_evidence(out / "evidence.json.gz", raw))


if __name__ == "__main__":
    main()
