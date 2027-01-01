"""Render one self-contained report. No model execution or network requests."""

import json, sys
from pathlib import Path
from live_results import verify_evidence


def render(results, path):
    records = {}
    for run in results:
        data = {k: run[k] for k in ("model", "source", "status", "evidence", "causes")}
        data["reports"] = {
            k: dict(summary=v["summary"], rows=v["rows"])
            for k, v in run["reports"].items()
        }
        key = run["model"] if run["model"] not in records else "controller"
        if key in records:
            raise ValueError("duplicate model report")
        records[key] = data
    serialized = (
        json.dumps(records, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    doc = Path(__file__).with_name("panel.html").read_text(encoding="utf8")
    if doc.count("__LIVE_DATA__") != 1:
        raise ValueError("bad template")
    with Path(path).open("xb") as f:
        f.write(doc.replace("__LIVE_DATA__", serialized).encode())


if __name__ == "__main__":
    render([verify_evidence(Path(p)) for p in sys.argv[2:]], Path(sys.argv[1]))
