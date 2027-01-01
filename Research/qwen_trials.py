"""Replay the Q4 lab comparison in an existing trusted local Strata Live Surgery installation."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

from research import ROOT, digest, read, require


def run(a):
    src = a.live / "native_q4_base.py"
    ref = read(ROOT / "evidence/reasoning/qwen-outputs.json")
    require(digest(a.folder / "questions.json") == ref["questions"], "Questions differ")
    require(
        digest(a.live / "build/strata-q4-lite.exe") == ref["meta"]["engine"],
        "Requires the tested native probe build",
    )
    require(
        digest(a.live / "q_native.py") == ref["meta"]["surgery"]["script"],
        "Requires matching lab drivers",
    )
    os.environ.update(
        CHAIN_AI=str(a.ai),
        CHAIN_REPAIR=str(a.tools / "lab187_repair"),
        CHAIN_POOL=str(a.tools / "lab187_cross"),
        WSP_ORIGIN=str(a.live),
    )
    sys.path[:0] = [
        str(p)
        for p in [
            a.live,
            a.tools / "lab187_repair",
            a.tools / "lab187_cross",
            a.tools / "lab187",
            a.tools,
            a.tools / "lab189_chain",
            a.tools / "lab187_evidence",
        ]
    ]
    # Use the original local runtime with a smaller GPU reservation and the default PLE setting.
    text = (
        src.read_bytes().decode("utf8")
        .replace(
            "build = Path(__file__).resolve().parent",
            "build = Path(os.environ['WSP_ORIGIN'])",
        )
        .replace('"2560"', '"640"')
        .replace('            "--ple-io",', "")
        .replace('            "ram",', "")
    )
    copy = a.folder / "native_q4_base.py"
    with copy.open("x", encoding="utf8", newline="\n") as f:
        f.write(text)
    require(digest(copy) == ref["meta"]["driver"], "Different trial driver")
    spec = importlib.util.spec_from_file_location("native_q4_base", copy)
    engine = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = engine
    spec.loader.exec_module(engine)
    import q_native as q

    engine.assess = lambda *args: {}
    data = read(a.folder / "questions.json")
    with q.QSession(a.folder / "q-trial") as runner:
        variants = [
            ("C7", q.packed(runner.weights.old)),
            ("five", q.packed(runner.weights.new)),
        ]
        require(
            {tag: x[0] for tag, x in variants} == ref["meta"]["profiles"],
            "Changed weights",
        )
        for rep in range(2):
            for i, item in enumerate(data if not rep else reversed(data)):
                for name, weights in variants[:: (-1 if (i + rep) % 2 else 1)]:
                    row, _ = runner.run(
                        dict(item, kind="external"), weights, f"{name}.{rep}", limit=48
                    )
                    print(
                        rep, item["id"], name, len(row["ids"]), row["stop"], flush=True
                    )
    from reason_import import collect

    collect(a.folder, a.folder / "q-trial")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "live", "tools", "ai"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    run(p.parse_args())
