"""Isolated CPU trial for the local Dory llama.cpp runtime with controlled loop counts."""

import argparse
import hashlib
import json
import socket
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from reason_suite import put


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def query(url, data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)


@contextmanager
def engine(a, loops, path, gpu=False):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        str(a.exe),
        "-m",
        str(a.gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        "0",
        "-np",
        "1",
        "-c",
        "1024",
        "-t",
        "5",
        "-tb",
        "5",
        "--override-kv",
        f"dory.num_loops=int:{loops}",
        "--no-webui",
        "--cache-ram",
        "0",
    ]
    if gpu:
        cmd[cmd.index("-ngl") + 1] = "99"
        cmd.extend(["--reasoning-format", "deepseek", "--reasoning-budget", "112"])
    with tempfile.TemporaryDirectory(dir=a.folder) as tmp, path.open("wb") as log:
        proc = subprocess.Popen(
            cmd,
            cwd=tmp,
            stdout=log,
            stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError(
                        "Server initialization failed, inspect local log"
                    )
                try:
                    if query(url + "/health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("Server startup")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def prompt(url, text):
    messages = [
        {
            "role": "user",
            "content": "Return only the final answer without explanation or formatting.\n"
            + text,
        }
    ]
    body = {
        "messages": messages,
        "temperature": 0,
        "max_tokens": 48,
        "seed": 71,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    result = query(url + "/v1/chat/completions", body)
    c = result["choices"][0]
    return {
        "answer": c["message"].get("content") or "",
        "stop": c["finish_reason"],
        "tokens": result["usage"]["completion_tokens"],
    }


def main(a):
    p = a.folder
    src = p / "questions.json"
    data = json.loads(src.read_text())
    meta = {
        "input": digest(src),
        "model": digest(a.gguf),
        "engine": digest(a.exe),
        "passes": [2, 1],
        "replicates": 2,
        "seed": 71,
        "temperature": 0,
        "limit": 48,
    }
    put(p / "dory-config.json", meta)
    for loops in meta["passes"]:
        dest = p / f"dory-{loops}.jsonl"
        completed = set()
        if dest.exists():
            completed = {
                (x["rep"], x["id"])
                for x in map(json.loads, dest.read_text().splitlines())
            }
        if len(completed) == len(data) * 2:
            continue
        with (
            engine(a, loops, p / f"server-{loops}.log") as url,
            dest.open("a", encoding="utf8") as f,
        ):
            for rep in range(2):
                for item in data if not rep else reversed(data):
                    if (rep, item["id"]) in completed:
                        continue
                    result = prompt(url, item["prompt"])
                    rec = {
                        "id": item["id"],
                        "rep": rep,
                        "setting": str(loops),
                        **result,
                    }
                    print(json.dumps(rec, ensure_ascii=True), file=f, flush=True)
                    print(
                        loops,
                        rep,
                        item["id"],
                        result["stop"],
                        result["tokens"],
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "exe", "gguf"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    main(parser.parse_args())
