"""CPU lab for direct GGUF scale edits. Reopens a temporary model for every setting. No changes to the input file."""

import argparse
import hashlib
import json
import shutil
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import gguf
import numpy as np


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensors(model):
    if model == "dory":
        return [
            [f"blk.{n}.ffn_{site}_scale.weight" for n in (43, 51, 59, 67)]
            for site in ("gate", "up")
        ]
    return [
        [f"blk.{n}.{s}_norm.weight" for n in (20, 24, 28, 32)] for s in ("attn", "ffn")
    ]


def locate(path, names):
    reader = gguf.GGUFReader(str(path))
    found = {}
    for v in reader.tensors:
        if v.name not in names:
            continue
        code = v.tensor_type.name
        if code not in ("BF16", "F32") or len(v.shape) != 1:
            raise ValueError("Need a scale vector")
        raw = v.data.tobytes()
        if code == "BF16":
            x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        else:
            x = np.frombuffer(raw, "<f4")
        y = (x * np.float32(1.08)).astype("<f4")
        if not np.isfinite(y).all() or (x == y).all():
            raise ValueError("Invalid intervention")
        if code == "BF16":
            u = y.view("<u4")
            y = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")
        new = y.tobytes()
        if new == raw or len(new) != len(raw):
            raise ValueError("Scale unchanged")
        found[v.name] = (int(v.data_offset), raw, new)
    if set(names) != set(found):
        raise ValueError(sorted(set(names) - set(found)))
    return found


def update(p, targets, active):
    with p.open("r+b") as f:
        for k, (offset, raw, new) in targets.items():
            f.seek(offset)
            if f.read(len(raw)) not in (raw, new):
                raise ValueError("Unexpected bytes")
            f.seek(offset)
            f.write(new if k in active else raw)
    with p.open("rb") as f:
        for k, (offset, raw, new) in targets.items():
            f.seek(offset)
            if f.read(len(raw)) != (new if k in active else raw):
                raise ValueError("Write mismatch")


def request(port, route, data=None, timeout=300):
    req = Request(
        f"http://127.0.0.1:{port}/{route}",
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as reply:
        return json.load(reply)


def ask(port, model, q, limit, lead=""):
    prefix = "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
    if model == "dory":
        prefix += "<think></think>"
    out = request(
        port,
        "completion",
        {
            "prompt": prefix + lead,
            "n_predict": limit,
            "temperature": 0,
            "seed": 71,
            "n_probs": 2,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": False,
        },
    )
    scores = out.get("completion_probabilities", [])
    if not scores:
        raise ValueError("Missing top-two token evidence")
    vec = []
    for row in scores:
        top = row.get("top_logprobs", [])
        if len(top) < 2 or "id" not in row:
            raise ValueError(str(row)[:480])
        vec.append(
            [
                row["id"],
                top[0]["id"],
                top[1]["id"],
                float(top[0]["logprob"]),
                float(top[1]["logprob"]),
            ]
        )
    return {
        "answer": out["content"].strip(),
        "stop": out.get("stop_type"),
        "scores": vec,
        "count": out["tokens_predicted"],
        **(
            {"request": hashlib.sha256((prefix + lead).encode()).hexdigest()}
            if lead
            else {}
        ),
    }


def execute(a):
    path = a.out
    path.mkdir(parents=True, exist_ok=True)
    batches = tensors(a.name)
    edit = locate(a.model, [t for group in batches for t in group])
    items = json.loads(a.queries.read_bytes())
    if a.answer_first:
        items = [row for row in items if row["id"].startswith(("math-", "reasoning-"))]
        if len(items) != 24:
            raise ValueError("Expected 24 numeric controls")
    spec = {
        "model": sha(a.model),
        "engine": sha(a.server),
        "suite": sha(a.queries),
        "tensors": batches,
        "scale": 1.08,
        "reps": 2,
        "limit": 192 if a.answer_first else 48,
        "seed": 71,
    }
    if a.answer_first:
        spec["lead"] = "The integer answer is "
    cfg = path / "config.json"
    if cfg.exists() and json.loads(cfg.read_bytes()) != spec:
        raise ValueError("Use a clean folder")
    if not cfg.exists():
        cfg.write_text(json.dumps(spec, indent=1))
    with tempfile.TemporaryDirectory(dir=path) as work:
        copy = Path(work) / "candidate.gguf"
        if not a.probe:
            shutil.copyfile(a.model, copy)
            if sha(copy) != spec["model"]:
                raise ValueError("Model copy invalid")
        for mask in (0, 1, 2, 3):
            final = path / f"run-{mask}.json"
            if final.exists() and not a.probe:
                continue
            if not a.probe:
                update(
                    copy,
                    edit,
                    {k for j, g in enumerate(batches) if mask & (1 << j) for k in g},
                )
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = [
                a.server,
                "-m",
                a.model if a.probe else copy,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                "4096",
                "-np",
                "12",
                "-ngl",
                "0",
                "-t",
                "6",
                "--no-webui",
                "--no-warmup",
                "--cache-ram",
                "0",
            ]
            with (path / f"log-{mask}.txt").open("wb") as log:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=log,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                records = []
                try:
                    deadline = time.monotonic() + 160
                    while proc.poll() is None and time.monotonic() < deadline:
                        try:
                            if request(port, "health", timeout=2).get("status") == "ok":
                                break
                        except OSError:
                            time.sleep(0.25)
                    else:
                        raise RuntimeError("Server did not load. See log")
                    if a.probe:
                        print(
                            ask(port, a.name, "What is 17 minus 12? Integer only.", 16),
                            flush=True,
                        )
                        return
                    with ThreadPoolExecutor(max_workers=12) as pool:
                        for rep in range(2):
                            ordered = items if not rep else items[::-1]
                            for start in range(0, len(items), 12):
                                group = ordered[start : start + 12]
                                jobs = [
                                    pool.submit(
                                        ask,
                                        port,
                                        a.name,
                                        t["prompt"],
                                        spec["limit"],
                                        spec.get("lead", ""),
                                    )
                                    for t in group
                                ]
                                for t, job in zip(group, jobs, strict=True):
                                    records.append(
                                        dict(id=t["id"], rep=rep, **job.result())
                                    )
                                print(a.name, mask, rep, start + len(group), flush=True)
                    with final.open("x") as f:
                        json.dump(records, f)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait(timeout=60)
        update(copy, edit, set())
        if sha(copy) != spec["model"] or sha(a.model) != spec["model"]:
            raise ValueError("Undo check")
        print("Reversal and original byte checks passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("dory", "qwen"))
    for key in ("model", "server", "queries", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--answer-first",
        action="store_true",
        help="Repeat the full numeric suite with a fixed assistant prefix and 192 tokens",
    )
    execute(parser.parse_args())
