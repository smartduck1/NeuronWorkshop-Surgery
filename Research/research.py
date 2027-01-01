"""One local entry point for Workshop, streaming, plasticity, growth and repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SEEDS = (157, 179, 199, 229, 263)
STAGES = (
    "replay",
    "cycles",
    "resolution",
    "trace_chain",
    "repairs",
    "union_fit",
    "blind",
    "local_repair",
    "threshold",
)
OLD = (
    "bench",
    "growth",
    "retention",
    "confirm",
    "feedback",
    "votes",
    "combined",
    "transfer",
    "precision",
    "routes",
)
SCENARIOS = ("original", "anchor", "union", "local", "rectified")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def call(name, *args, quiet=False):
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "-1",
        "PYTHONIOENCODING": "utf-8",
    }
    subprocess.run(
        [sys.executable, "-B", str(ROOT / name), *map(str, args)],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL if quiet else None,
    )


def summarize(folder):
    """Recompute all main results from case logs and matched experimental controls."""
    counts = []
    cases = []
    times = []
    initial = read(ROOT / "lab/evidence/confirm.json")["runs"]
    for s in SEEDS:
        hist = read(folder / f"history/{s}/manifest.json")
        require(
            hist["changes"] == initial[str(s)]["split_all_anchor"]["changes"],
            "prior counts",
        )
        trace = read(folder / f"traces/{s}.json")
        require(len(trace["cases"]) == trace["totals"]["lost"], "trace coverage")
        for r in trace["cases"]:
            require(
                r["path"][0] == r["label"] and r["path"][-1] != r["label"],
                "incorrect loss episode",
            )
            require(
                trace["steps"][
                    next(i for i, t in enumerate(r["path"]) if t != r["label"])
                ]
                == r["first"],
                "first break",
            )
            require(
                abs(sum(r["block_deltas"]) - r["margin_to"] + r["margin_from"])
                < 0.0001,
                "attribution",
            )
            require(
                [i for i in range(3) if r["hybrid_choices"][7 ^ (1 << i)] == r["label"]]
                == r["reverting_one_fixes"],
                "swap",
            )
            cases.append({**r, "seed": s})
        fine = read(folder / f"fine/{s}.json")
        cy = read(folder / f"cycles/{s}/results.json")["cycles"]
        require(len(cy) == len(fine) == 5, "growth schedule")
        for i, (stage, test) in enumerate(zip(cy, fine, strict=True), 1):
            for arm in ("clean", "repeated", "projected"):
                require(
                    stage[arm]["checkpoint"]["width"] == 256 + 32 * i, "wrong width"
                )
                r = test[arm]
                first = next((k for k in range(96) if all(r["adam_ok"][k:])), None)
                require(
                    first == r["adam_steps"]
                    and abs(stage[arm]["calibrated_kl"] - 0.06) < 0.0001,
                    "timing consistency",
                )
            times.append({**test, "seed": s})
        runs = read(folder / f"repair/{s}/results.json")["repairs"]
        union = read(folder / f"union/{s}/results.json")
        sparse = read(folder / f"local/{s}/results.json")
        final = read(folder / f"rectified/{s}/results.json")
        for b in ("1", "31", "1024"):
            entry = union["batches"][b]
            require(
                entry["missing"] == 0
                and entry["required"] + entry["extra"] == sparse["kept"],
                "union",
            )
            for lab in ("old", "new"):
                v = runs[-1]["batches"][b][lab]
                require(
                    v["wins"] == hist["changes"][lab]["gains"]
                    and v["lost"] == hist["changes"][lab]["losses"],
                    "replication",
                )
                for item in (
                    v,
                    entry["by_source"][lab],
                    sparse["batches"][b][lab],
                    final["batches"][b][lab],
                ):
                    require(
                        item["fixed"] == item["lost"]
                        and item["dropped_correct"] == item["lost_wins"] == 0,
                        "regressed",
                    )
            require(
                sum(z["after"] for z in sparse["batches"][b].values()) == final["kept"],
                "inconsistent protected set",
            )
        counts.append(
            {
                "seed": s,
                **trace["totals"],
                "context": runs[-1]["checkpoint"]["context"],
                "union": union["batches"]["1024"]["required"],
                "anchors": union["sources"],
                "rectified": final["kept"],
                "final": sum(z["after"] for z in final["batches"]["1024"].values()),
            }
        )
    ev = folder / "evaluation"
    archive = read(ev / "rectified.json")
    require(archive["lock"] == digest(ev / "rectified-lock.json"), "holdout lock")
    first = read(ev / "blind.json")
    second = read(ev / "local.json")
    require(
        first["manifest"] == digest(ev / "lock.json")
        and second["lock"] == digest(ev / "local-lock.json"),
        "prior locks",
    )
    scores = []
    for i, (pair, table) in enumerate(archive["results"].items()):
        require(set(table) == {str(a) for a in SEEDS}, "run coverage")
        if i < 2:
            for s, v in table.items():
                for name in ("original", "anchor", "union", "local"):
                    require(
                        v[name] == second["results"][("earlier", "fresh")[i]][s][name],
                        "earlier trial changed",
                    )
                if i == 0:
                    require(
                        v["union"] == first["scores"][s]["union"], "first trial changed"
                    )
        score = {}
        for k in SCENARIOS:
            row = [sample[k][s] for sample in table.values() for s in ("old", "new")]
            require(
                all(
                    a["after"]
                    == a["candidate"] + a["fixed"] + a["extra"] - a["dropped_correct"]
                    for a in row
                ),
                "gain accounting",
            )
            score[k] = {
                "n": sum(a["n"] for a in row),
                "after": sum(a["after"] for a in row),
                "gain": sum(a["fixed"] + a["extra"] for a in row),
                "drop": sum(a["dropped_correct"] for a in row),
                "lost_wins": sum(a["lost_wins"] for a in row),
                "nll": mean(a["losses"][2] for a in row),
            }
        scores.append({"pair": pair, **score})
    means = {
        k: [
            mean(t[k]["adam_steps"] for t in times if t["cycle"] == i)
            for i in range(1, 6)
        ]
        for k in ("clean", "repeated")
    }
    speed = {k: median(t["repeated"]["ms"][k] for t in times) for k in ("adam", "fit")}
    totals = {
        k: sum(v[k] for v in counts)
        for k in ("gained", "lost", "conflicts", "union", "rectified", "final")
    }
    return {
        "panels": counts,
        "cases": cases,
        "times": times,
        "means": means,
        "speed": speed,
        "totals": totals,
        "scores": scores,
    }


def verify(folder, live=False):
    manifest = ROOT / "SHA256SUMS"
    for row in manifest.read_text(encoding="utf-8").splitlines():
        key, file = row.split("  ", 1)
        path = (ROOT / file).resolve()
        require(
            path.is_relative_to(ROOT) and digest(path) == key,
            f"Damaged component {file}",
        )
    call("lab/audit.py", quiet=True)
    call("stream/audit.py", quiet=True)
    summary = summarize(folder)
    print("All evidence checks passed")
    print("Updates by cycle", summary["means"])
    print("Protected decisions", summary["totals"])
    print("Previous round, final pair vs adapted", summary["scores"][-1]["rectified"])
    if not live:
        from recovery import audit

        audit(folder)
        from foresight import audit as check_previews

        check_previews(folder)
        from transform_audit import audit as check_transformers

        check_transformers(folder)
        from retention_audit import audit as check_guards

        check_guards(folder)
        from pair_audit import audit as check_interactions

        check_interactions(folder)
        from cross_audit import audit as cross_audit
        from cycle_audit import audit as cycle_audit

        cycle_audit(folder)
        cross_audit(folder)
        from cross_control import score as numeric

        print("Answer-first follow-up", numeric(folder / "cross")["summary"]["all"])
    if live:
        records = [
            folder / "evaluation" / name
            for name in ("lock.json", "local-lock.json", "rectified-lock.json")
        ]
        records.extend(
            folder / stage / str(seed) / name
            for seed in SEEDS
            for stage, name in [
                ("history", "manifest.json"),
                ("cycles", "results.json"),
                ("union", "results.json"),
                ("repair", "results.json"),
                ("local", "results.json"),
                ("rectified", "results.json"),
            ]
        )
        for f in records:

            def check(node, root=folder):
                if isinstance(node, list):
                    for a in node:
                        check(a)
                if isinstance(node, dict):
                    if "sha256" in node and "file" in node:
                        p = (root / node["file"]).resolve()
                        require(
                            p.is_relative_to(root.resolve())
                            and digest(p) == node["sha256"],
                            "changed checkpoint",
                        )
                    for a in node.values():
                        check(a)

            check(read(f))
        print("Live checkpoint hashes verified")


def trial(folder, download):
    folder.mkdir(parents=True, exist_ok=True)
    if download:
        call("fetch.py", folder)
    for name in STAGES:
        print("Running", name, flush=True)
        call(f"{name}.py", folder)
    verify(folder, True)


def predict_text(text):
    import torch
    from study import restore

    samples = ROOT / "sample"
    encoded = torch.tensor(
        [min(t, 127) for t in text.encode("ascii", errors="replace")]
    )
    require(len(encoded) >= 32, "Supply at least 32 ASCII characters")
    for key, record in read(samples / "models.json").items():
        m = restore(samples, record)
        context = record.get("context", 16)
        with torch.inference_mode():
            prob = m(encoded[-context:][None, :]).softmax(1)[0]
        print(
            key,
            [
                (repr(chr(int(i))), round(float(prob[i]), 5))
                for i in prob.topk(3).indices
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="command", required=True)
    tasks.add_parser(
        "verify", help="Audit supplied evidence without model dependencies"
    )
    tasks.add_parser("test", help="Run the research, plasticity and streaming tests")
    tasks.add_parser(
        "recovery-demo", help="Damage an in-memory sample and test internal recovery"
    )
    p = tasks.add_parser(
        "case", help="Inspect a loss or gain from the 84 recent changes"
    )
    p.add_argument("seed", type=int)
    p.add_argument("case", type=int)
    p = tasks.add_parser("trace", help="Inspect one recorded regression")
    p.add_argument("seed", type=int)
    p.add_argument("case", type=int)
    p = tasks.add_parser("predict", help="Run the exported example models on a prefix")
    p.add_argument("prefix")
    p = tasks.add_parser(
        "forecast-case",
        help="Inspect one of the 27 reader failures and its predicted repair",
    )
    p.add_argument("seed", type=int)
    p.add_argument("position", type=int)
    for name in (
        "cycles",
        "plasticity",
        "stream",
        "workshop",
        "recovery",
        "relay",
        "foresight",
        "transformer",
        "retention",
        "interactions",
        "cycle",
        "export-repairs",
    ):
        p = tasks.add_parser(name)
        p.add_argument("folder", type=Path)
        if name not in ("workshop", "relay", "export-repairs"):
            p.add_argument("--download", action="store_true")
        if name == "stream":
            p.add_argument("--control", type=Path)
        if name in ("transformer", "retention", "interactions", "cycle"):
            p.add_argument("--t5", type=Path)
            p.add_argument("--flan", type=Path)
        if name == "workshop":
            p.add_argument("--open", action="store_true")
    p = tasks.add_parser(
        "transformer-case",
        help="Show the measured and predicted effect of each edited projection",
    )
    p.add_argument("index", type=int)
    p = tasks.add_parser("repair-case", help="Trace a case across all T5 repairs")
    p.add_argument("index", type=int)
    p = tasks.add_parser(
        "interaction-case",
        help="Inspect a joint loss, or use --panel for a post-test loss",
    )
    p.add_argument("index", type=int)
    p.add_argument(
        "--panel", choices=["reserve2", "pblind", "publisher"], default="reserve2"
    )
    p = tasks.add_parser(
        "cross-case", help="Inspect four real GGUF states for one repeated question"
    )
    p.add_argument("model", choices=["dory", "qwen"])
    p.add_argument(
        "question",
        help="code-01 to code-12, math-13 to math-24, reasoning-25 to reasoning-36",
    )
    p = tasks.add_parser(
        "witness", help="Inspect a repaired loss or retained win in the latest model"
    )
    p.add_argument("panel", choices=["pblind", "publisher"])
    p.add_argument("kind", choices=["repaired", "retained"])
    p.add_argument(
        "position", type=int, help="Position within the chosen group, starting at one"
    )
    p = tasks.add_parser("next-loss", help="Open a traced loss in the newest holdout")
    p.add_argument("panel", choices=["untouched", "press"])
    p.add_argument("position", type=int, help="1-based position in the loss list")
    p = tasks.add_parser(
        "format-case", help="Inspect an answer-first Qwen numeric control"
    )
    p.add_argument("question")
    args = parser.parse_args()
    evidence = ROOT / "evidence"
    op = args.command
    if op == "verify":
        verify(evidence)
    elif op == "format-case":
        from cross_control import score as numeric

        rows = numeric(evidence / "cross")["cases"]
        require(args.question in rows, "Choose a numeric question")
        print(json.dumps(rows[args.question], indent=2))
    elif op == "cross-case":
        from cross_audit import summarize as generated

        ledger = generated(evidence / "cross" / args.model)
        require(args.question in ledger["questions"], "Unknown question ID")
        print(json.dumps(ledger["questions"][args.question], indent=2))
    elif op == "witness":
        from cycle_audit import audit as newest

        rows = [
            r
            for r in newest(evidence, False)["witness"][args.panel]
            if r["kind"] == args.kind
        ]
        require(1 <= args.position <= len(rows), f"Choose 1 through {len(rows)}")
        print(json.dumps(rows[args.position - 1], indent=2))
    elif op == "next-loss":
        from cycle_audit import audit as newest

        rows = newest(evidence, False)["traces"][args.panel]
        require(1 <= args.position <= len(rows), f"Choose 1 through {len(rows)}")
        print(json.dumps(rows[args.position - 1], indent=2))
    elif op == "interaction-case":
        from pair_audit import inspect as pair_inspect

        print(json.dumps(pair_inspect(evidence, args.index, args.panel), indent=2))
    elif op == "repair-case":
        from retention_audit import inspect

        print(json.dumps(inspect(evidence, args.index), indent=2))
    elif op == "transformer-case":
        from transform_audit import trace_item

        print(json.dumps(trace_item(evidence, args.index), indent=2))
    elif op == "forecast-case":
        from foresight import trace as trace_forecast

        trace_forecast(args.seed, args.position)
    elif op == "case":
        from recovery import show

        show(args.seed, args.case)
    elif op == "recovery-demo":
        from recovery import demo

        demo()
    elif op == "test":
        for sub in (ROOT, ROOT / "lab", ROOT / "stream"):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    ".",
                    "-p",
                    "test*.py",
                ],
                cwd=sub,
                check=True,
            )
    elif op == "trace":
        require(args.seed in SEEDS, "Choose a recorded seed")
        table = read(evidence / f"traces/{args.seed}.json")
        record = next((r for r in table["cases"] if r["id"] == args.case), None)
        require(record is not None, "No recorded final loss at this position")
        print(
            json.dumps(
                {"steps": table["steps"], "blocks": table["blocks"], **record}, indent=2
            )
        )
    elif op == "predict":
        predict_text(args.prefix)
    else:
        folder = args.folder.resolve()
        if op == "cycles":
            trial(folder, args.download)
        elif op == "transformer":
            from transform_audit import run as experiment

            experiment(folder, args.download, args.t5, args.flan)
        elif op == "cycle":
            from cycle_audit import run as latest_cycle

            latest_cycle(folder, args.download, args.t5, args.flan)
        elif op == "interactions":
            from pair_audit import run as combinations

            combinations(folder, args.download, args.t5, args.flan)
        elif op == "retention":
            from retention_audit import run as repair_study

            repair_study(folder, args.download, args.t5, args.flan)
        elif op == "foresight":
            from foresight import run as forecasts

            forecasts(folder, args.download)
        elif op == "export-repairs":
            from foresight import export

            export(folder)
        elif op == "recovery":
            from recovery import run

            run(folder, args.download)
        elif op == "relay":
            call("relay.py", folder)
        elif op == "plasticity":
            for name in OLD:
                if not (
                    folder / f"{'base' if name == 'bench' else name}.json"
                ).exists():
                    call(
                        "lab/" + name + ".py",
                        folder,
                        *(["--download"] if name == "bench" and args.download else []),
                    )
            call("lab/audit.py", folder)
        elif op == "stream":
            model = folder / "t5"
            if args.download:
                call("stream/fetch_example.py", model)
            record = folder / "output.json"
            call(
                "stream/experiment.py",
                model,
                record,
                "--export",
                folder / "split",
                *(["--control", args.control.resolve()] if args.control else []),
            )
            call(
                "stream/cold.py",
                folder / "split",
                read(record)["export_manifest_sha256"],
                "--baseline",
                record,
                "--output",
                folder / "fresh.json",
            )
            call(
                "stream/audit.py", "--results", record, "--fresh", folder / "fresh.json"
            )
        else:
            verify(evidence)
            folder.mkdir(parents=True, exist_ok=False)
            with zipfile.ZipFile(ROOT / "NeuronWorkshop-208.zip") as z:
                require(
                    all(
                        (folder / f).resolve().is_relative_to(folder)
                        for f in z.namelist()
                    ),
                    "Invalid archive path",
                )
                z.extractall(folder)
            studio = folder / "NeuronWorkshop" / "workshop.py"
            print(studio)
            if args.open:
                call(studio, "studio")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"NeuronWorkshop"))
    if sys.argv[1:] not in (["-h"],["--help"]):
        from workshop_core.terms import require_agreement
        require_agreement()
    main()
