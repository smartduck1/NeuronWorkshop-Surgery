"""Compare answer modes on the same GPU with a fixed two-loop Dory checkpoint. Retain final answers only."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from dory_trials import digest, engine, query
from reason_suite import put


def main(a):
    p = a.folder
    src = p / "questions.json"
    data = json.loads(src.read_text())
    meta = {
        "input": digest(src),
        "model": digest(a.gguf),
        "engine": digest(a.exe),
        "passes": 2,
        "temperature": 0,
        "limit": 192,
        "budget": 112,
        "seed": 71,
    }
    put(p / "modes-config.json", meta)
    dest = p / "modes.jsonl"
    completed = set()
    if dest.exists():
        completed = {
            (x["rep"], x["id"], x["setting"])
            for x in map(json.loads, dest.read_text().splitlines())
        }
    with (
        engine(a, 2, p / "server-modes.log", True) as url,
        dest.open("a", encoding="utf8") as f,
    ):
        for rep in range(2):
            for j, item in enumerate(data if not rep else reversed(data)):
                for enabled in [False, True] if j % 2 == 0 else [True, False]:
                    mode = "deliberate" if enabled else "direct"
                    if (rep, item["id"], mode) in completed:
                        continue
                    if enabled:
                        raw = subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-gpu=temperature.gpu",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                        )
                        if int(raw.splitlines()[0]) >= 80:
                            time.sleep(3)
                    messages = [
                        {
                            "role": "user",
                            "content": "Return only the final answer without explanation or formatting.\n"
                            + item["prompt"],
                        }
                    ]
                    body = {
                        "messages": messages,
                        "temperature": 0,
                        "max_tokens": 192,
                        "seed": 71,
                        "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": enabled},
                    }
                    result = query(url + "/v1/chat/completions", body)
                    c = result["choices"][0]
                    msg = c["message"]
                    answer = msg.get("content") or ""
                    if "<think>" in answer:
                        answer = (
                            answer.split("</think>")[-1] if "</think>" in answer else ""
                        )
                    rec = {
                        "id": item["id"],
                        "rep": rep,
                        "setting": mode,
                        "answer": answer,
                        "stop": c["finish_reason"],
                        "tokens": result["usage"]["completion_tokens"],
                        "separate_reasoning": bool(msg.get("reasoning_content")),
                    }
                    print(json.dumps(rec, ensure_ascii=True), file=f, flush=True)
                    print(
                        rep,
                        item["id"],
                        mode,
                        rec["stop"],
                        rec["tokens"],
                        rec["separate_reasoning"],
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "exe", "gguf"):
        parser.add_argument(name, type=lambda s: Path(s).resolve())
    main(parser.parse_args())
