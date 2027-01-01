"""Independent verification of tokenizer inputs, decoded outputs, masks and checkpoint bytes."""

import argparse, re
from pathlib import Path
from collections import Counter
from wsp_eval import registry, load, raw
from wsp_deck import sha, write
from wsp_verdict import read, require
from wsp_splice import qwen, BASE
from wsp_coda import parts
from wsp_dose import assemble as build, split
from wsp_scan import inspect


def message(q, p):
    content = "Return only the final answer without explanation or formatting.\n" + p
    if q:
        return (
            "<|im_start|>user\n" + content + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
        + content
        + "<|end_message|><|message_model|><|content_text|>"
    )


def confirm(tok, q, c, r):
    require(
        tok.encode(message(q, c["prompt"]), add_special_tokens=False).ids == r["prompt_ids"],
        "wrong prompt " + r["id"],
    )
    require(
        tok.decode(r["ids"], skip_special_tokens=True).strip() == r["answer"],
        "decoding drift " + r["id"],
    )


def scancheck(root, name, rt):
    ref = read(root / "deck/reference.json")
    folder = root / name / "q3scan"
    cfg = read(folder / "config.json")
    fenced = name not in ("sweep", "calib")
    expected = dict(
        ref["q3"],
        alternate=ref["q0"]["weights"][BASE],
        clock=None,
        jitter=False,
        ms=None,
        engine=rt["hashes"]["fenced" if fenced else "switchbin"],
        driver=rt["hashes"]["wsp_scout.py"],
        suite=sha(root / "scans" / (name + ".json")),
    )
    require(cfg == expected, "wrong scan profile " + name)
    logs = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
    masks = re.findall(r"\[WSP-SWITCH\] ([01]{36})", logs)
    barriers = re.findall(r"\[WSP-FENCE\] ([01]{36})", logs)
    require(
        barriers
        == ([m for i, m in enumerate(masks) if i == 0 or m != masks[i - 1]] if fenced else []),
        "missing isolation fence",
    )
    if name in ("calib", "sweep", "fencedcheck", "refine"):
        return inspect(root, name)
    from wsp_counterexample import replay

    return replay(root, name)


def snapshot(root, selected=None):
    files = {}
    for p in sorted(
        [
            *root.glob("plans/*.json"),
            *root.glob("scans/*.json"),
            *root.glob("recipes/*.json"),
            *root.glob("*/*/receipt.json"),
        ]
    ):
        if p.parent.name in ("plans", "scans", "recipes") or (p.parent / "raw.jsonl").exists():
            files[p.relative_to(root).as_posix()] = sha(p)
    return files


def token_check(root, models, only=None):
    from tokenizers import Tokenizer

    rt = registry(root)
    tokenizers = {}
    for q, path in [
        (True, "Qwen4-35B-A3B/tokenizer/tokenizer.json"),
        (False, "Inkling-2-Mini/tokenizer.json"),
    ]:
        require(sha(models / path) == rt["models"][path], "tokenizer drift")
        tokenizers[q] = Tokenizer.from_file(str(models / path))
    counts = Counter()
    seen = set()

    def check_set(folder, rows, q, category):
        require(folder not in seen, "double count")
        seen.add(folder)
        idx = {x["id"]: x for x in rows}
        for r in raw(folder):
            confirm(tokenizers[q], q, idx[r["id"]], r)
            counts[category] += 1
            counts["generated_tokens"] += len(r["ids"])

    for p in sorted(root.glob("plans/*.json")):
        if only and p.stem not in only:
            continue
        study = load(root, p.stem, rt)
        for batch in read(p):
            result = study[batch["folder"]]
            rows = read(root / "suites" / (batch["suite"] + ".json"))
            folders = list((root / batch["folder"]).glob("*/receipt.json"))
            require(len(result) == len(folders), "inconsistent run list")
            for receipt in folders:
                check_set(receipt.parent, rows, batch["family"] == "q", batch["family"])
    for p in sorted(root.glob("scans/*.json")):
        if only and p.stem not in only:
            continue
        scancheck(root, p.stem, rt)
        check_set(root / p.stem / "q3scan", read(p)["items"], True, "scans")
    return dict(checked=dict(counts), folders=len(seen), receipts=snapshot(root))


def nearest(original, target, actual, d):
    """Check candidate versus both neighbors. Ties require an even low bit."""
    import numpy as np

    def f(b):
        return (b.astype("<u4") * 65536).view("<f4").astype(np.float64)

    def u(buf):
        return np.frombuffer(buf, dtype="<u2")

    code = u(actual)
    desired = (f(u(original)) * (100 - d) + f(u(target)) * d) / 100
    positive = code & 32767
    value = f(positive)
    below = f(np.maximum(positive, 1) - 1)
    above = f(positive + 1)
    absolute = np.abs(desired)
    dist = np.abs(value - absolute)
    require(
        np.isfinite(value).all() and (np.signbit(f(code)) == np.signbit(desired)).all(),
        "sign or magnitude mismatch",
    )
    for next_value in (below, above):
        alt = np.abs(next_value - absolute)
        require(((dist < alt) | ((dist == alt) & ((positive & 1) == 0))).all(), "wrong rounding")


def independent(a, b, out, spec):
    # Different parser from the assembler. Compare ALL tensors, explicitly including metadata scalars.
    from safetensors import deserialize

    parsed = dict(deserialize(out))
    require(a.keys() == b.keys() == parsed.keys(), "changed tensor set")
    core, d = split(spec)
    requested = parts(core)
    count = 0
    for key, v in parsed.items():
        src = a if spec in ("orig", "base") else b
        ref = src[key]
        require(v["shape"] == ref["shape"] and v["dtype"] == ref["dtype"], "tensor layout")
        t = re.fullmatch(r"coda_lora\.universal\.(\d+)\.(attn|mlp)_[ab]\.weight", key)
        refbytes = bytearray(ref["data"])
        if t and t[2][0] in requested.get(int(t[1]), ()):
            refbytes = a[key]["data"]
        if key == "meta.cd_omega":
            for i, tags in requested.items():
                if "o" in tags:
                    j = (i - 28) * 2
                    refbytes[j : j + 2] = a[key]["data"][j : j + 2]
        if d != 100 and refbytes != ref["data"]:
            nearest(ref["data"], refbytes, v["data"], d)
        else:
            require(v["data"] == refbytes, "incorrect edit " + key)
        count += v["data"] != src[key]["data"]
    return count


def weights(root, pool, models):
    from safetensors import deserialize

    registry(root)
    c = qwen(pool, models, root / "deck")
    a, b = [dict(deserialize(t.data)) for t in (c.a, c.b)]
    seen = {}
    for p in sorted(root.glob("recipes/*.json")):
        data, record = build(c, p.stem)
        require(read(p) == record, "incorrect recipe " + p.stem)
        seen[p.stem] = dict(
            sha256=record["sha256"], tensors=len(a), changed=independent(a, b, data, p.stem)
        )
        del data
    require(seen, "no checkpoints")
    return seen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path.home() / "AI/Strata-models")
    p.add_argument(
        "--pool", type=Path, default=Path.home() / "AI/wsp_tools/lab187_cross"
    )
    p.add_argument("--save", type=Path)
    p.add_argument("--only", nargs="+")
    p.add_argument("--weights", action="store_true")
    a = p.parse_args()
    root = Path.cwd()
    evidence = token_check(root, a.models, a.only)
    if a.weights:
        evidence["checkpoints"] = weights(root, a.pool, a.models)
    if a.save:
        write(a.save, evidence)
    elif not a.only and (root / "decoded.json").exists():
        expected = read(root / "decoded.json")
        if not a.weights:
            expected.pop("checkpoints", None)
        require(evidence == expected, "independent audit mismatch")
    print(
        evidence["checked"],
        evidence["folders"],
        "runs and",
        len(evidence.get("checkpoints", {})),
        "locally reconstructed checkpoints",
    )
