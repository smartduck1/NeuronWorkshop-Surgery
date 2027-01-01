"""Neuron Workshop 210.2 by HOHASHA Studios. Use lab, capture, find, self-test or the core commands. Run first-run for a complete independent edit, test, bake and recovery."""

from pathlib import Path
import argparse, json, sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__" and sys.flags.isolated and str(ROOT) not in sys.path:
    # A portable launcher ignores the user's startup files and Python search path.
    sys.path.insert(0, str(ROOT))

_WHEEL = (ROOT / "workshop_data" / "SHA256SUMS").is_file()
_PACKAGES = ("neuronkit", "workshop_core", "workshop_lab", "wsp_tools")


def command_parser(*,prog=None):
    """Build the full parser without executing commands, loading models or importing frameworks."""
    parser = argparse.ArgumentParser(prog=prog,description=__doc__)
    commands = parser.add_subparsers(dest="action")
    from workshop_core.cli import add_commands
    parser.add_argument("--version", action="version", version="Neuron Workshop 210.2 (208 core)")
    add_commands(commands)
    commands.add_parser("checkpoint",help="Lossless storage for checkpoint files and folders. Use checkpoint --help")
    tools = commands.add_parser(
        "tools", help="search by purpose, API or Live Surgery method without importing PyTorch"
    )
    tools.add_argument("terms", nargs="*")
    tools.add_argument("--top", type=int, default=12)
    tools.add_argument("--details", action="store_true")
    tools.add_argument("--json", action="store_true")
    relay = commands.add_parser(
        "relay", help="measure which paths actually carry a decision with matched signal swaps"
    )
    relay.add_argument("new_folder", type=Path)
    relay.add_argument(
        "--source",
        type=Path,
        help="numeric NPZ with states, weight, direct, columns, target and stratum",
    )
    relay.add_argument("--seed", type=int, default=6693)
    session = commands.add_parser("session", help="pause and resume six checkpointed CPU stages")
    session.add_argument("folder", type=Path)
    session.add_argument("--resume", action="store_true")
    session.add_argument("--seconds", type=float, default=30.0)
    session.add_argument("--max-new", type=int)
    density = commands.add_parser(
        "density", help="audit saved gated projections without loading a model"
    )
    density.add_argument(
        "checkpoint", type=Path, help="safetensors file or directory of non-overlapping shards"
    )
    density.add_argument("--previous", type=Path)
    density.add_argument("--site", action="append", dest="sites")
    density.add_argument("--out", type=Path, help="new JSON report")
    density.add_argument(
        "--require-growth",
        action="store_true",
        help="require unchanged prefixes and connected additions at every selected site",
    )
    conflict = commands.add_parser(
        "conflict", help="explain incompatible requirements and replay their alternatives"
    )
    conflict.add_argument("new_folder", type=Path)
    conflict.add_argument("--source", type=Path, help="NPZ with dependencies, settings and passed")
    conflict.add_argument("--max-calls", type=int, default=512)
    weave = commands.add_parser(
        "weave", help="choose interacting readout columns, replay and export after verification"
    )
    weave.add_argument("new_folder", type=Path)
    weave.add_argument(
        "--source", type=Path, help="NPZ with weight, options, states, accepted, group and split"
    )
    weave.add_argument("--checks", type=int, default=9)
    weave.add_argument("--max-runs", type=int, default=4096)
    circuit = commands.add_parser(
        "circuit",
        help="graft a bounded arithmetic circuit into a counter, swap internal states and restore",
    )
    circuit.add_argument("new_folder", type=Path)
    circuit.add_argument(
        "--expression", help="optional unsigned inputs of up to three digits, e.g. (37+58)*4"
    )
    circuit.add_argument("--seed", type=int, default=729005)
    circuit.add_argument("--case-seed", type=int, default=776531)
    implant = commands.add_parser(
        "implant", help="learn new hidden neurons and check their effect on a CPU model"
    )
    implant.add_argument("new_folder", type=Path)
    implant.add_argument(
        "--source", type=Path, help="NPZ with normalized MLP parameters and split examples"
    )
    implant.add_argument("--margin", type=float, default=0.25)
    implant.add_argument(
        "--sweep",
        type=int,
        default=0,
        help="search this many strength intervals and keep a private calibration cache",
    )
    arc = commands.add_parser("arc", help="reopen the saved search from implant --sweep")
    arc.add_argument("paths", type=Path)
    arc.add_argument("--receipt", required=True, help="trusted digest printed by implant")
    arc.add_argument("--steps", type=int, default=1000000)
    arc.add_argument("--radius", type=int, default=1000)
    arc.add_argument("--margin", type=float, default=0.0)
    blend = commands.add_parser(
        "merge", help="combine multiple readout edits and replay a single finalist"
    )
    blend.add_argument("new_folder", type=Path)
    blend.add_argument(
        "--source", type=Path, help="NPZ with weight, candidates, states, accepted, split and group"
    )
    blend.add_argument("--margin", type=float, default=0.12)
    blend.add_argument("--budget", type=float, default=1.0)
    blend.add_argument("--signed", action="store_true")
    power = commands.add_parser(
        "strength", help="explore blend strengths, protect answers and replay one selection"
    )
    power.add_argument("new_folder", type=Path)
    power.add_argument(
        "--source", type=Path, help="NPZ with weight, proposed, states, accepted, split and group"
    )
    power.add_argument("--margin", type=float, default=0.01)
    link = commands.add_parser(
        "connect", help="compare a direct gate repair with a learned cross-depth connection"
    )
    link.add_argument("new_folder", type=Path)
    link.add_argument(
        "--source", type=Path, help="numeric NPZ with source, states, gate, wanted, group, split"
    )
    link.add_argument("--rank", type=int, default=4)
    link.add_argument("--movement", type=float, default=0.01)
    teach = commands.add_parser(
        "teach", help="fit, replay, trace and roll back a linear readout on CPU"
    )
    teach.add_argument("folder", type=Path)
    teach.add_argument(
        "--source", type=Path, help="numeric NPZ with weight, states, accepted, split and group"
    )
    teach.add_argument(
        "--resume", action="store_true", help="reuse compatible completed trial grades"
    )
    teach.add_argument("--repeats", type=int, default=2)
    teach.add_argument("--steps", type=int, default=192)
    teach.add_argument("--ridge", type=float, default=0.08)
    teach.add_argument("--margin", dest="levels", type=float, action="append")
    commands.add_parser(
        "demo", help="score the recorded Dory gate projections with standard Python"
    )
    scan = commands.add_parser("rank", help="rank your activation columns from a numeric NPZ")
    scan.add_argument("source", type=Path)
    scan.add_argument("--top", type=int, default=5)
    scan.add_argument("--risk", type=float, default=1.0)
    scan.add_argument("--out", type=Path)
    gate = commands.add_parser(
        "gates",
        help="fit and rank candidate gate matrices from NPZ calibration and validation states",
    )
    gate.add_argument("source", type=Path)
    gate.add_argument("new_folder", type=Path)
    gate.add_argument("--risk", type=float, default=2.0)
    fix = commands.add_parser("repair", help="refit only the gate rows, then check separate data")
    fix.add_argument("source", type=Path)
    fix.add_argument("new_folder", type=Path)
    fix.add_argument("--margin", type=float, default=4.0)
    fix.add_argument("--tolerance", type=float, default=0.02)
    fix.add_argument("--ridge", type=float, default=0.2)
    fix.add_argument("--boundary", type=float, default=0.0)
    fix.add_argument("--max-shift", type=float, default=0.05)
    fix.add_argument("--max-steps", type=int, default=128)
    trial = commands.add_parser(
        "surgery", help="train two small networks, test transplants and verify rollback"
    )
    trial.add_argument("new_folder", type=Path)
    gradual = commands.add_parser(
        "gradual",
        help="introduce small groups of connections and replay the first failing step",
    )
    gradual.add_argument("new_folder", type=Path)
    single = commands.add_parser(
        "anchor",
        help="keep prior successes while restoring one incoming row in small steps",
    )
    single.add_argument("new_folder", type=Path)
    loop = commands.add_parser("feedback", help="cut or swap one visit of a shared projection")
    loop.add_argument("new_folder", type=Path)
    imagine = commands.add_parser(
        "imagine", help="learn a tiny internal forecast and swap its coordinates on CPU"
    )
    imagine.add_argument("new_folder", type=Path)
    stability = commands.add_parser(
        "stability",
        help="audit per-case retention across arbitrary run orders and batch sizes",
    )
    stability.add_argument("new_folder", type=Path)
    stability.add_argument(
        "--source", type=Path, help="numeric NPZ file, omit to try the CPU example"
    )
    cmd = commands.add_parser(
        "trace",
        help="locate first token changes and losses across a JSON checkpoint history",
    )
    cmd.add_argument("nodes", type=Path)
    cmd.add_argument("out", type=Path)
    audit = commands.add_parser("audit", help="verify a staged wiring journal and trace a case")
    audit.add_argument("folder", type=Path)
    audit.add_argument("--case")
    commands.add_parser("test", help="run all tests including CPU tensor tests")
    export = commands.add_parser("unpack", help="copy the verified source, tests and clients to a new folder")
    export.add_argument("folder", type=Path)
    verification = commands.add_parser("verify", help="check packaged files against SHA256SUMS")
    verification.add_argument(
        "--strict", action="store_true", help="also reject extra files in a clean extraction"
    )
    return parser


def main():
    parser=command_parser()
    if sys.argv[1:2]==["--chain"]:
        from wsp_tools.wsp_live_surgery import dispatch
        return dispatch()
    args = parser.parse_args()
    if getattr(args, "portable", False):
        from workshop_core.cli import dispatch
        return dispatch(args)
    if args.action == "unpack":
        count = unpack(args.folder)
        print("Wrote",count,"files to",args.folder)
        return
    if args.action == "tools":
        from neuronkit.catalog import show

        show(args.terms, top=args.top, details=args.details, as_json=args.json)
        return
    if args.action == "relay":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.relay_demo import run

        run(args.new_folder, args.source, seed=args.seed)
        return
    if args.action == "session":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.run_window import demo

        demo(args.folder, resume=args.resume, seconds=args.seconds, max_new=args.max_new)
        return
    if args.action == "density":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.checkpoint_density import run

        run(
            args.checkpoint,
            previous=args.previous,
            sites=args.sites,
            output=args.out,
            require_growth=args.require_growth,
        )
        return
    if args.action == "conflict":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.conflict_demo import run

        run(args.new_folder, args.source, max_calls=args.max_calls)
        return
    if args.action == "weave":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.weave import run

        result = run(args.new_folder, args.source, checks=args.checks, max_runs=args.max_runs)
        if result["status"] != "passed":
            raise SystemExit("Candidate withheld. See report.json.")
        return
    if args.action == "circuit":
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        from neuronkit.circuit_demo import run

        result = run(
            args.new_folder, seed=args.seed, expression=args.expression, case_seed=args.case_seed
        )
        if not result["passed"]:
            raise SystemExit(
                "Candidate did not clear all tests. See report.json for the observed outcomes."
            )
        return
    if args.action == "implant":
        from neuronkit.implant_demo import run

        run(args.new_folder, args.source, margin=args.margin, sweep=args.sweep)
        return
    if args.action == "arc":
        from neuronkit.arc import reopen

        review = reopen(args.paths, receipt=args.receipt)
        result = review.search(
            steps=args.steps, radius=args.radius, margin=args.margin, protect_rows=True
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.action == "merge":
        from neuronkit.merge import run

        run(
            args.new_folder, args.source, margin=args.margin, budget=args.budget, signed=args.signed
        )
        return
    if args.action == "strength":
        from neuronkit.strength import run

        run(args.new_folder, args.source, margin=args.margin)
        return
    if args.action == "connect":
        from neuronkit.connect_demo import run

        run(args.new_folder, args.source, rank=args.rank, movement=args.movement)
        return
    if args.action == "teach":
        from neuronkit.lesson import run

        run(
            args.folder,
            args.source,
            resume=args.resume,
            repeats=args.repeats,
            steps=args.steps,
            ridge=args.ridge,
            levels=(0.08, 0.22, 0.55) if args.levels is None else args.levels,
        )
        return
    if args.action == "imagine":
        from neuronkit.imagination import run

        run(args.new_folder)
    if args.action == "stability":
        from neuronkit.stability import run

        run(args.new_folder, args.source)
    if args.action == "feedback":
        from neuronkit.feedback_demo import demo

        demo(args.new_folder)
    if args.action == "anchor":
        from neuronkit.individual import demo

        demo(args.new_folder)
    if args.action == "audit":
        from neuronkit.audit import audit

        print(json.dumps(audit(args.folder, args.case), indent=2))
    if args.action == "gradual":
        from neuronkit.gradual_demo import demo

        demo(args.new_folder)
    if args.action == "repair":
        from neuronkit.repair import run

        run(
            args.source,
            args.new_folder,
            margin=args.margin,
            tolerance=args.tolerance,
            ridge=args.ridge,
            boundary=args.boundary,
            max_shift=args.max_shift,
            max_steps=args.max_steps,
        )
    if args.action in (None, "demo"):
        from neuronkit.demo import run

        run()
    if args.action == "surgery":
        from neuronkit.experiment import run

        run(args.new_folder)
    if args.action == "rank":
        import numpy as np
        from neuronkit.paths import find_routes

        with np.load(args.source, allow_pickle=False) as d:
            a = find_routes(
                d["task"],
                d["labels"],
                d["protected"],
                d.get("alignment"),
                top=args.top,
                risk=args.risk,
            )
        value = json.dumps(a, indent=2, allow_nan=False)
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(value + "\n")
        else:
            print(value)
    if args.action == "gates":
        import numpy as np
        from neuronkit.paths import gate_library, rank_gates

        with np.load(args.source, allow_pickle=False) as d:
            bank, params = gate_library(d["train"], d["train_labels"], d["train_guard"], d["gate"])
            result = rank_gates(
                bank, d["dev"], d["dev_labels"], d["dev_guard"], d["up"], risk=args.risk
            )
        args.new_folder.mkdir(parents=True, exist_ok=False)
        np.savez(args.new_folder / "options.npz", gates=bank, parameters=params)
        with (args.new_folder / "ranking.json").open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print(
            "First local candidate",
            result[0]["index"],
            "| require a full forward test before accepting changes",
        )
    if args.action == "trace":
        from wsp_tools.wsp_chaintrace import trace

        result = trace(json.loads(args.nodes.read_bytes()))
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        print("Wrote", args.out)
    if args.action == "test":
        if _WHEEL:
            import subprocess, tempfile
            with tempfile.TemporaryDirectory() as parent:
                target = Path(parent) / "Workshop"
                unpack(target)
                raise SystemExit(subprocess.call([sys.executable, "-B", "workshop.py", "test"], cwd=target))
        import unittest

        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        if not unittest.TextTestRunner().run(suite).wasSuccessful():
            raise SystemExit(1)
    if args.action == "verify":
        print("Verified", verify_files(ROOT, strict=args.strict), "files")


def verify_files(folder, *, strict=False):
    """Verify archive contents before a run. Compare the outer ZIP digest separately."""
    import hashlib, re

    root = Path(folder).resolve(strict=True)
    wheel = _WHEEL and root == ROOT
    auxiliary = root / "workshop_data" if wheel else root
    manifest = auxiliary / "SHA256SUMS"
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 4 * 1024**2:
        raise ValueError("invalid package manifest")
    seen = set()
    checked = set()
    for line in manifest.read_text(encoding="utf8").splitlines():
        matched = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9_./ -]+)", line)
        if not matched:
            raise ValueError("invalid checksum row")
        digest, key = matched.groups()
        if key.casefold() in seen or any(
            k in ("", ".", "..") or k != k.strip() or k.endswith(".") for k in key.split("/")
        ):
            raise ValueError("duplicate or ambiguous package path")
        name = _installed(root, key, wheel)
        if name.resolve() != name or not name.is_relative_to(root) or not name.is_file():
            raise ValueError("missing or redirected file " + key)
        h = hashlib.sha256()
        with name.open("rb") as f:
            for chunk in iter(lambda: f.read(1024**2), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            raise ValueError("mismatch " + key)
        seen.add(key.casefold())
        checked.add(key)
    required = {
        "workshop.py",
        "README.md",
        "requirements.txt",
        "START HERE.html",
        "neuronkit/__init__.py",
        "wsp_tools/wsp_live_surgery.py",
    }
    if not required <= checked:
        raise ValueError("incomplete manifest")
    if strict:
        extras = []
        for p, rel in _owned_files(root, wheel):
            if p.is_symlink() or (
                not p.is_dir()
                and p != manifest
                and rel.as_posix() not in checked
                and not (p.suffix == ".pyc" and p.parent.name == "__pycache__")
            ):
                extras.append(rel.as_posix())
                if len(extras) >= 5:
                    break
        if extras:
            raise ValueError("unlisted files " + ", ".join(extras))
    return len(checked)


def _installed(root, key, wheel):
    if wheel and key != "workshop.py" and key.split("/")[0] not in _PACKAGES:
        return root / "workshop_data" / key
    return root / key


def _owned_files(root, wheel):
    if not wheel:
        for p in root.rglob("*"):
            yield p, p.relative_to(root)
        return
    for sub in (*_PACKAGES, "workshop_data"):
        folder = root / sub
        if folder.is_symlink():
            raise ValueError("unexpected link in " + sub)
        for p in folder.rglob("*"):
            yield p, p.relative_to(folder if sub == "workshop_data" else root)


def unpack(folder):
    """Restore a complete Workshop source folder without copying surrounding packages."""
    import shutil
    from workshop_core.common import publish_dir
    count = verify_files(ROOT)
    manifest = _installed(ROOT, "SHA256SUMS", _WHEEL)
    with publish_dir(Path(folder).absolute()) as tmp:
        for row in manifest.read_text(encoding="utf-8").splitlines():
            key = row[66:]
            if not key or key.startswith("/") or ".." in key.split("/") or "\\" in key or ":" in key:
                raise ValueError("invalid relative path")
            src = _installed(ROOT, key, _WHEEL)
            dst = tmp / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as source, dst.open("xb") as output:
                shutil.copyfileobj(source, output)
            if key.endswith(".sh"):
                dst.chmod(0o755)
        shutil.copyfile(manifest, tmp / "SHA256SUMS")
        if verify_files(tmp, strict=True) != count:
            raise ValueError("file count changed")
    return count + 1


def entrypoint():
    try:
        args=sys.argv[1:]
        if args and args[0] not in ("studio","--help","-h","--version","verify") and not (len(args)==2 and args[1] in ("--help","-h")):
            from workshop_core.terms import require_agreement
            require_agreement()
        if args[:1]==["checkpoint"]:
            from workshop_core.checkpoints import cli
            return cli(args[1:])
        from portable_tools import dispatch
        if not dispatch(sys.argv[1:]):
            main()
    except (KeyError, OSError, ValueError, ImportError) as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    entrypoint()
