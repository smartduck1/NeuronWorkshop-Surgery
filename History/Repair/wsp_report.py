"""Rebuild the portable interactive report directly from the recorded native trials."""

from pathlib import Path
import json, argparse
from wsp_deck import sha
from wsp_verdict import read, require
from wsp_search import coordinates
from wsp_dose import split
from wsp_response import response
from wsp_proof import audit as proof_audit
from wsp_eval import registry, load
from wsp_casebook import q_runs, verify_holdout, compare, assess, clocks, rank
from wsp_witness import scancheck, snapshot
from wsp_lineage import history
from wsp_frontier import frontier, validate_pairs
from wsp_history import publish


def summarize(root):
    rt = registry(root)
    commitment = read(root / "freeze.json")
    require(
        commitment["decision"] == sha(root / "decision.json")
        and commitment["plan"] == sha(root / "plans/blindtest.json")
        and commitment["policy"] == sha(root / "policy.json"),
        "changed selection",
    )
    audit = read(root / "decoded.json")
    require(audit["receipts"] == snapshot(root), "changed trial set")
    for p in (root / "recipes").glob("*.json"):
        require(
            read(p)["sha256"] == audit["checkpoints"][p.stem]["sha256"], "unverified checkpoint"
        )
    scans = {}
    trials = set()
    for path in sorted((root / "scans").glob("*.json")):
        k = path.stem
        report = scancheck(root, k, rt)
        if k in ("calib", "fencedcheck"):
            scans[k] = dict(tested=report["tested"], drift=report["control_token_diffs"])
        elif "ranked" in report:
            trials.update(read(path)["variants"])
            scans[k] = report
        else:
            trials.update(read(path)["variants"])
            scans[k] = {
                name: val for name, val in report.items() if name not in ("complete", "finalists")
            }
            scans[k]["qualified"] = len(report["finalists"])
    for study in ("discovery", "twolayers", "champions", "corners"):
        trials.update(x for x in load(root, study, rt)[study] if x not in ("orig", "base"))
    runs = q_runs(root, rt, True)
    name = verify_holdout(root, runs)
    branches = {}
    for r in rank(root, runs):
        k = r["name"]
        branches[k] = dict(
            profile=r,
            mask=coordinates(split(k)[0]),
            recipe=read(root / "recipes" / (k + ".json")),
            lineage=history(root, runs, k)["cases"],
            comparisons={p: compare(root, runs, p, k, k == name) for p in ("orig", "full")},
        )
    baseline = compare(root, runs, "orig", "full", True)
    winner = branches[name]["comparisons"]
    counts = {p: assess(c) for p, c in winner.items()}
    gates = [
        (p, deck, v["stats"]["all"]["at_risk"])
        for p, c in winner.items()
        for deck, v in c.items()
        if v["stats"]["all"]["at_risk"]
    ]
    checks = clocks(root, rt)
    info = read(root / "release.json")
    require(
        not info["installed"]
        or (checks["verified"] and not checks["comparisons"]["step20"]["stats"]["all"]["at_risk"]),
        "clock release guard",
    )
    return dict(
        proof=proof_audit(root),
        doses=response(root),
        audit=audit["checked"],
        runs=audit["folders"],
        trials=len(trials),
        winner=name,
        branches=branches,
        baseline=baseline,
        summary=counts,
        scans=scans,
        vetoes=gates,
        clocks=checks,
        sensitivity=frontier(root),
        confirmed=validate_pairs(root, rt),
        info=info,
    )


def render(root, report):
    html = (root / "viewer.html").read_text(encoding="utf8")
    require(html.count("@DATA@") == 1, "viewer template")
    data = (
        json.dumps(
            report, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False
        )
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    return html.replace("@DATA@", data).encode("utf8")


def verify(root):
    manifest = read(root / "manifest.json")
    for key, h in manifest.items():
        p = root / key
        require(
            p.resolve().is_relative_to(root.resolve()) and not p.is_symlink() and sha(p) == h,
            "audit file changed " + key,
        )
    return len(manifest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    root = Path.cwd()
    if a.verify:
        print(verify(root), "file hashes verified")
    result = summarize(root)
    print(
        "Timing", result["clocks"]["verified"], "Qwen", result["winner"], "risks", result["vetoes"]
    )
    if a.out:
        publish(a.out, render(root, result))
    if a.verify:
        require(render(root, result) == (root / "index.html").read_bytes(), "not reproducible")
