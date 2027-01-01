"""Audit matching T5 experiment and fresh-process reports. Standard library only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from fetch_example import FILES, REVISION, file_hash

HERE = Path(__file__).resolve().parent
NAMES = {
    "natural_lru": "Original order · LRU",
    "paired_lru": "Paired · LRU",
    "recent": "Recent use only",
    "reuse": "Prior + recent use",
    "fresh": "Split model · verified pages",
    "reuse_early": "Reuse + selective hints",
    "reserved_only": "Reserved slots · no hints",
    "frequency": "Frequency hints",
    "learned": "Learned hints",
    "selective": "Selective hints",
    "unlikely": "Unlikely hints",
    "natural_116": "Original order · 116 slots",
    "paired_116": "Paired · 116 slots",
    "natural_no_cache": "Original order · no cache",
    "paired_no_cache": "Paired · no cache",
    "single_lru": "Single rows · 2 KiB",
    "eight_lru": "Eight rows · 16 KiB",
}


def check(ok, where):
    if not ok:
        raise ValueError(f"Evidence mismatch in {where}")


def load(result, cold):
    d = json.loads(result.read_text(encoding="utf-8"))
    f = json.loads(cold.read_text(encoding="utf-8"))
    p = HERE / "prompts.json"
    prompts = json.loads(p.read_text(encoding="utf-8"))
    kinds = [k for k, v in prompts["test"].items() for _ in v]
    check(file_hash(p) == d["prompts_sha256"], "prompt digest")
    check(
        d["weights_sha256"] == FILES["model.safetensors"] and d["revision"] == REVISION,
        "checkpoint",
    )
    check(d["export_manifest_sha256"] == f["export_manifest_sha256"], "split identity")
    check(
        d["reference_ids"] == d["sparse_ids"] == [x["ids"] for x in f["cases"]],
        "tokens",
    )
    n = len(kinds)
    check(n == len(d["reference_ids"]) == f["matches"], "case count")
    check(set(d["runs"]) == set(NAMES) - {"fresh"}, "policy coverage")
    for name, r in d["runs"].items():
        check(r["matches"] == len(r["cases"]) == n and r["matches_sparse_logits"], name)
        summed = Counter()
        for i, x in enumerate(r["cases"]):
            c = Counter(x["counts"])
            summed.update(c)
            check(
                x["case"] == i
                and x["kind"] == kinds[i]
                and x["equal_ids"]
                and x["matches_sparse_logits"],
                name,
            )
            check(len(d["reference_ids"][i]) == x["tokens"] == x["common_prefix"], name)
            check(
                c["calls"] == 6 * x["tokens"] and c["active"] <= 2048 * c["calls"], name
            )
            check(c["needed"] == c["hits"] + c["late"] + c["useful"], name)
            check(
                c["early"] == c["useful"] + c["unused"]
                and x["reads"] == c["early"] + c["late"],
                name,
            )
        check(
            summed
            == Counter(r["counts"])
            == sum((Counter(s) for s in r["per_layer"]), Counter()),
            name,
        )
        check(
            r["sum_layer_peak_payload_bytes"] <= r["payload_cap_bytes"] <= 3 * 2**20,
            name,
        )
        check(
            r["total_bytes"] == r["demand_bytes"] + r["page_bytes"] * summed["early"],
            name,
        )
        check(r["demand_bytes"] == summed["late"] * r["page_bytes"], name)
        check(r["unused_bytes"] == summed["unused"] * r["page_bytes"], name)
        check(r["tokens"] * 6 == summed["calls"], name)
    check(
        sum(x["pages"] for x in f["cases"]) * 4096
        == f["bytes"]
        == 4096 * f["counts"]["late"],
        "page count",
    )
    check(f["projection_payload_plus_tables_cap"] <= 3 * 2**20, "split budget")
    check(
        f["resident_unique_weights"] * 4 + d["full_projection_bytes"]
        == d["params"] * 4,
        "model partition",
    )
    return d, f, kinds


def totals(d, f, name, indices):
    if name == "fresh":
        return sum(f["cases"][i]["pages"] for i in indices) * 4096
    r = d["runs"][name]
    return r["page_bytes"] * sum(r["cases"][i]["reads"] for i in indices)


def display(d, f, kinds):
    n = len(kinds)
    tokens = sum(map(len, d["reference_ids"]))
    print(
        f"{len(d['runs'])} policies | {n} prompts | {tokens} tokens | fresh process matched"
    )
    for label, indices in [
        ("All", range(n)),
        ("Confirmation", [i for i, k in enumerate(kinds) if k == "confirmation"]),
    ]:
        a, b = (totals(d, f, key, indices) for key in ("natural_lru", "fresh"))
        print(f"{label} | original {a:,} B | split {b:,} B | savings {1 - b / a:.2%}")


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f1f4f1;color:#122d31;font:16px/1.5 "Segoe UI",Arial,sans-serif}
main{max-width:990px;margin:30px auto;padding:24px}header{border-top:4px solid #157866;padding:19px 0}
small{font:600 12px/1.4 Consolas,monospace;letter-spacing:.11em;text-transform:uppercase;color:#256e65}
h1{font:600 clamp(32px,5vw,49px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:16px 0}p{max-width:810px}
h2{font-size:22px;letter-spacing:-.02em}h3{margin:5px 0;font-size:17px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:#3c615e;border-radius:12px;overflow:hidden;margin:0 0 25px}
.stats div{background:#123d3e;color:#d4eae5;padding:16px 19px;font-size:14px}.stats b{display:block;color:white;font-size:31px;font-weight:500}
input{position:absolute;opacity:0}label{display:inline-block;font-weight:600;font-size:14px;cursor:pointer;border:1px solid #c4d8d2;padding:7px 12px;margin:0 4px 8px 0;border-radius:8px}
input:checked+label{color:white;background:#117365;border-color:#117365}
input:focus-visible+label{outline:3px solid #a86500}
section{display:none;background:white;border:1px solid #dae1df;border-radius:12px;padding:12px 20px;margin:8px 0}
#all:checked~.all,#first:checked~.first,#new:checked~.new{display:block}
.line{display:grid;grid-template-columns:225px 1fr 88px 98px;align-items:center;gap:12px;border-bottom:1px solid #e7eeec;min-height:36px;padding:6px 0;font-size:14px;font-variant-numeric:tabular-nums}
.line span{text-align:right}i{height:10px;background:#e9f1ef;border-radius:2px;display:block;overflow:hidden}
em{display:block;height:100%;background:#628383}.key em{background:#009576}.key{font-weight:650;color:#036453}
.head{color:#476761;font-weight:600}.group{margin-top:19px;color:#256e65;font-size:13px;font-weight:650;text-transform:uppercase;letter-spacing:.04em}
details{padding:13px 0;border-top:1px solid #cfdbd9}summary{font-weight:600;cursor:pointer}
.note{font-size:14px;color:#49625f}a{color:#005d55}footer{margin:15px 0}
@media(forced-colors:active){
 i,em,.key em,input:checked+label{forced-color-adjust:none}
 i{background:Canvas;outline:1px solid GrayText}em{background:CanvasText}.key em{background:LinkText}
 input:checked+label{background:Highlight;color:HighlightText;border-color:Highlight}
 .stats{border:1px solid CanvasText}.stats div{border:1px solid CanvasText}}
@media(max-width:660px){main{padding:12px;margin-top:6px}section{padding:12px}.stats{grid-template-columns:1fr}.stats b{font-size:23px}
.line{grid-template-columns:1fr 65px 72px;gap:4px;font-size:12px}.line i,.line u{display:none}label{font-size:12px;padding:6px}}
"""


def panel(d, f, tag, indices):
    base = totals(d, f, "natural_lru", indices)
    split = totals(d, f, "fresh", indices)
    n = sum(len(d["reference_ids"][i]) for i in indices)
    html = [
        f'<section class="{tag}"><h3>{len(indices)} prompts · {n} tokens · {1 - split / base:.1%} fewer bytes in the split run</h3>',
        '<div class="line head">Policy<u></u><span>MiB read</span><span>Read calls</span></div>',
    ]
    groups = [
        (
            "4 KiB · Page order and retention",
            ["natural_lru", "paired_lru", "recent", "reuse", "fresh"],
        ),
        (
            "4 KiB · Hints and their controls",
            [
                "reserved_only",
                "frequency",
                "learned",
                "selective",
                "unlikely",
                "reuse_early",
            ],
        ),
        (
            "4 KiB · Matched slot counts",
            [
                "natural_116",
                "paired_116",
                "fresh",
                "natural_no_cache",
                "paired_no_cache",
            ],
        ),
        ("Read size · Same payload budget", ["single_lru", "paired_lru", "eight_lru"]),
    ]
    for title, names in groups:
        html.append(f'<div class="group">{title}</div>')
        scale = max(totals(d, f, name, indices) for name in names)
        for name in names:
            amount = totals(d, f, name, indices)
            calls = amount // (
                4096 if name == "fresh" else d["runs"][name]["page_bytes"]
            )
            style = "line key" if name == "fresh" else "line"
            html.append(
                f'<div class="{style}">{escape(NAMES[name])}<i><em style="width:{100 * amount / scale:.2f}%"></em></i><span>{amount / 2**20:,.2f}</span><span>{calls:,}</span></div>'
            )
    html.append(
        '<p class="note">Each group scales to its largest read total. Counts include unused predictions. Each prompt starts with empty caches.</p></section>'
    )
    return "\n".join(html)


def render(d, f, kinds):
    n = len(kinds)
    ids = sum(map(len, d["reference_ids"]))
    r = d["runs"]
    learned = r["learned"]["counts"]
    score = learned["useful"] / learned["early"]
    waste = r["learned"]["total_bytes"] / r["paired_lru"]["total_bytes"] - 1
    control = d.get("control")
    dense = (
        f" FLAN-T5-base was {control['active'] / control['total']:.3%} active."
        if control
        else ""
    )
    groups = [
        ("all", "All prompts", list(range(n))),
        ("first", "Pilot", [i for i, k in enumerate(kinds) if k != "confirmation"]),
        (
            "new",
            "Confirmation",
            [i for i, k in enumerate(kinds) if k == "confirmation"],
        ),
    ]
    tabs = "".join(
        f'<input type="radio" name="split" id="{tag}" {"checked" if tag == "all" else ""}><label for="{tag}">{text}</label>'
        for tag, text, _ in groups
    )
    views = "".join(panel(d, f, tag, indices) for tag, _, indices in groups)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BranchFlow · Weight streaming</title><style>{STYLE}</style><main><header>
<small>Neuron Workshop &nbsp; / &nbsp; Research 01 &nbsp; / &nbsp; CPU · T5-small</small>
<h1>Which weights have to move?</h1>
<p>Six decoder projections use a small directory to find active rows. Pages stay in memory when the same branches are likely to fire again. A missing page always triggers a read.</p></header>
<div class="stats"><div><b>{ids} / {ids}</b>token choices matched</div><div><b>{1 - f["bytes"] / r["natural_lru"]["total_bytes"]:.1%}</b>fewer bytes vs original-order LRU</div><div><b>{f["projection_payload_plus_tables_cap"] / 2**20:.2f} MiB</b>split cache and tables for 24 MiB</div></div>
<h2>Read traffic for the six projections</h2>{tabs}{views}
<h2>What the complete run showed</h2>
<details open><summary>Why keeping pages helped</summary>
<p>Pairing rows that often activate together reduced traffic. The split run then ranked pages by calibration frequency and recent use. It reserved 116 weight pages per layer plus address, integrity and retention tables. Temporary gathered rows used up to {f["peak_gather_bytes"] / 1024:,.0f} KiB separately. The remaining {f["resident_unique_weights"]:,} parameters stayed resident.</p></details>
<details open><summary>What happened when a prediction was wrong</summary>
<p>The learned hints were useful {score:.1%} of the time. Total reads increased by {waste:.1%} against paired LRU. All {len(r)} streaming policies agreed on the same logits. Small floating-point differences from the original dense calculation left every tested token choice unchanged.</p></details>
<details open><summary>Where the result stops</summary>
<p>Application bytes include all page payload returned during decoding. OS caching, device transfers and process memory were not measured. The resident model took {d["resident_decode_seconds"]:.2f} s versus {r["reuse"]["seconds"]:.2f} s with paired reuse in this single timed pass. The fresh process was checked separately for correctness and bytes.{dense}</p></details>
<footer class="note">Greedy CPU decoding · Batch 1 · Up to {d["tokens_limit"]} new tokens · {len(d["reference_ids"])} independent prompts · Original checkpoint pinned in results.json</footer></main></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--fresh", type=Path, default=HERE / "fresh.json")
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    data = load(args.results, args.fresh)
    display(*data)
    if args.html:
        with args.html.open("x", encoding="utf-8") as output:
            output.write(render(*data))
