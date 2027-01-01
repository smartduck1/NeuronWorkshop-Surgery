"""Run a factorial comparison of native Inkling and Qwen checkpoints, over private stdio."""

import argparse
import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from tokenizers import Tokenizer
from wsp_history import History, write

HERE = Path(__file__).resolve().parent


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trial(a, tag):
    is_q = tag[0] == "q"
    k = int(tag[1])
    var = bool(k & 1)
    learned = bool(k & 2)
    family = "Qwen4-35B-A3B" if is_q else "Inkling-2-Mini"
    model = (a.models or a.ai / "Strata-models") / family
    tokpath = model / ("tokenizer/tokenizer.json" if is_q else "tokenizer.json")
    tok = Tokenizer.from_file(str(tokpath))
    work = a.out / tag
    work.mkdir(exist_ok=False, parents=True)
    exe = a.ai / (
        "strata-q4/engine/strata-q4-lite.exe"
        if is_q
        else "strata-tq/engine-gpuvis/strata-inkling.exe"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith(("INK_WSP_", "Q4_WSP_"))}
    bins = [exe.parent, a.ai / "cuda/13.4.3/bin/x64", a.ai / "cuda/13.4.3/bin"]
    env.pop("WSP_CLOCK_INPUT", None)
    if getattr(a, "executable", None):
        exe = a.executable.resolve()
    if getattr(a, "clock", None):
        if is_q or a.clock not in ("logical", "wall"):
            raise ValueError("clock")
        env["INK_WSP_CLOCK"] = a.clock
    if getattr(a, "ms", None):
        if a.bench != "fixed" or a.ms not in (10, 20, 50, 100, 200, 500):
            raise ValueError("unsupported simulated delay")
        env["WSP_CLOCK_INPUT"] = str(a.ms)
    if getattr(a, "bench", None):
        if is_q or a.bench not in ("shared", "wm", "fresh", "fixed"):
            raise ValueError("unsupported bench mode")
        exe = a.binary.resolve()
        env["INK_WSP_BENCH"] = a.bench
    env.update(
        STRATA_HOME=str(work), PATH=os.pathsep.join(map(str, bins)) + os.pathsep + env["PATH"]
    )
    cmd = [exe, "--serve"]
    spec = dict(
        engine=digest(exe),
        family=family,
        tokenizer=digest(tokpath),
        weights={},
        suite=digest(a.suite),
        max_new=48,
        seed=71 if is_q else None,
    )
    if getattr(a, "bench", None):
        spec["bench"] = a.bench
    spec.update(
        clock=getattr(a, "clock", None),
        ms=getattr(a, "ms", None),
        jitter=getattr(a, "jitter", False),
        driver=digest(Path(__file__)),
    )

    def use(name):
        h = History(a.pool / ("qpool" if is_q else "inkpool"))
        p = work / (name + ".safetensors")
        h.checkout(name, p)
        if h.node(name)["weight_sha"] != digest(p):
            raise ValueError(name)
        return p

    if is_q:
        loop = getattr(a, "loop", None) or (
            use("q4_c7_blend_v1_40_rec_15") if var else model / "Qwen4-35B-A3B-Loop.safetensors"
        )
        if getattr(a, "loop", None) is not None and digest(loop) != a.loop_digest:
            raise ValueError("unverified experimental adapter")
        bundle = (
            use("qwen4_wsp_bundle_v2_learned_wm_ak")
            if learned
            else a.ai / "wsp_tools/qwen4_strata_wsp_bundle.safetensors"
        )
        base = model / "Qwen4-35B-A3B-Balanced.strata"
        ple = model / "Qwen4-35B-A3B-PLE-Q4.gguf"
        cmd += [
            "--model",
            base,
            "--ple-gguf",
            ple,
            "--max-ctx",
            "2048",
            "--max-tokens",
            "128",
            "--kv",
            "k8v4",
            "--embed-host",
            "on",
            "--ple-io",
            "ram",
            "--vram-reserve",
            "2048",
            "--usage-profile",
            "off",
            "--ram-reserve-mib",
            "6144",
            "--loop-adapter",
            loop,
            "--loop-passes",
            "2",
            "--loop-coda",
            "universal",
        ]
        env.update(
            STRATA_Q4_NO_CHUNK="1",
            Q4_WSP_BUNDLE=str(bundle),
            Q4_WSP_MIDLOOP="1",
            Q4_WSP_WHITEMATTER="1",
            Q4_WSP_PORT_FILE=str(work / "isolated.bin"),
        )
        spec["weights"][loop.name] = digest(loop)
        spec["base_files"] = [base.name, ple.name]
    else:
        # Factor 1 = C10 -> C9c lineage. Factor 2 = learned WhiteMatter bundle.
        bundle = use(
            [
                "c10_v3_split_loop_ctrl",
                "c9c_v3_blackwell_s025",
                "c12a_c10_learned_wm",
                "c12d_c9c_learned_wm",
            ][k]
        )
        base = model / "Inkling-2-Mini-SQ-10.strata"
        cmd += [
            "--native",
            base,
            "--max-context",
            "4096",
            "--vram-experts-gb",
            "8.60",
            "--ram-experts-gb",
            "0.00",
            "--kv",
            "k8v4",
            "--parallel",
            "1",
        ]
        env.update(
            INK_WSP_LORA=str(bundle),
            INK_WSP_MIDLOOP="1",
            INK_WSP_PORT_FILE=str(work / "isolated.bin"),
            INK_WSP_WHITEMATTER="1",
            INK_WSP_LORA_SCALE="1.0",
        )
        spec["base_files"] = [base.name]
    spec["weights"][bundle.name] = digest(bundle)
    write(work / "config.json", spec)
    messages = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:
                messages.put(line.strip())
        finally:
            messages.put(None)

    def read(term, timeout):
        end = time.monotonic() + timeout
        lines = []
        while True:
            s = messages.get(timeout=max(0.05, end - time.monotonic()))
            if s is None or s.startswith("ERR"):
                raise RuntimeError((s, lines[-2:]))
            lines.append(s)
            if s.startswith(term):
                return lines

    tests = json.loads(a.suite.read_bytes())
    print(tag, "loading", bundle.name, flush=True)
    with (
        (work / "engine.log").open("wb") as log,
        (work / "raw.jsonl").open("x", encoding="utf8") as file,
    ):
        proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=reader, daemon=True).start()
        try:
            startup = read("READY", 300)
            print(tag, startup[-1][:250], flush=True)
            if is_q and not any("loop_passes=2" in s for s in startup):
                raise ValueError("two-pass not confirmed")
            for i, case in enumerate(tests):
                msg = (
                    "Return only the final answer without explanation or formatting.\n"
                    + case["prompt"]
                )
                if is_q:
                    msg = (
                        "<|im_start|>user\n"
                        + msg
                        + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                    )
                    mode = "seed=71 loop_passes=2"
                else:
                    msg = (
                        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>"
                        + msg
                        + "<|end_message|><|message_model|><|content_text|>"
                    )
                    mode = "top_k=1 top_p=1.0"
                ids = tok.encode(msg, add_special_tokens=False).ids
                if ids[-1] != (248069 if is_q else 200004):
                    raise ValueError("tokenizer")
                pause = (
                    (2.15 if i == 0 else (0.18 if i % 3 == 1 else 0.04)) if spec["jitter"] else 0
                )
                if pause:
                    time.sleep(pause)
                start = time.monotonic()
                proc.stdin.write(
                    "GEN 48 temperature=0 " + mode + " " + ",".join(map(str, ids)) + "\n"
                )
                proc.stdin.flush()
                lines = read("DONE", 120)
                if getattr(a, "bench", None) and any(s.startswith("RESUME") for s in lines):
                    raise RuntimeError("unexpected prefix reuse in isolation trial")
                tokens = [int(s.split()[1]) for s in lines if s.startswith("T ")]
                row = dict(
                    id=case["id"],
                    answer=tok.decode(tokens, skip_special_tokens=True).strip(),
                    ids=tokens,
                    done=lines[-1],
                    pause=pause,
                    prompt_ids=ids,
                    seconds=round(time.monotonic() - start, 5),
                )
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                if i == 0 or (i + 1) % 12 == 0:
                    print(tag, i + 1, row["answer"][:48], row["done"][:80], flush=True)
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.wait(timeout=20)
                except (BrokenPipeError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()
    if proc.returncode:
        raise RuntimeError("engine exit " + str(proc.returncode))
    write(
        work / "receipt.json",
        dict(
            config=digest(work / "config.json"),
            raw=digest(work / "raw.jsonl"),
            log=digest(work / "engine.log"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+")
    p.add_argument("--ai", type=Path, default=Path.home() / "AI")
    p.add_argument("--models", type=Path)
    p.add_argument("--pool", type=Path, default=HERE)
    p.add_argument("--suite", type=Path, default=HERE / "suite.json")
    p.add_argument("--out", type=Path, default=HERE / "trials")
    a = p.parse_args()
    a.out = a.out.resolve()
    a.ai = a.ai.resolve()
    if a.models:
        a.models = a.models.resolve()
    a.pool = a.pool.resolve()
    import re

    if any(not re.fullmatch("[qi][0-3][a-z0-9]*", tag) for tag in a.tags):
        p.error("use i0 to i3 or q0 to q3, with optional repeat suffix")
    for tag in a.tags:
        trial(a, tag)
