"""Offline Qwen native experiment driver. Only accepts the locally built lab binary."""

from pathlib import Path
import os, hashlib, subprocess, threading, time, queue, re, struct, math, json
import numpy as np
from tokenizers import Tokenizer
from wsp_history import History
from wsp_witness import message
from wsp_review import review
from wsp_proof import proof
from wsp_coda import parts
from wsp_verdict import grade

ORIGIN = "0" * 36
REPAIR = "ao28_am29to30_ao31_m32_am34_m35_m37to38"
LABELS = [t + str(i) for i in range(28, 40) for t in "amo"]


def bits(name):
    p = parts(name)
    return "".join(str(int(t in p.get(i, ()))) for i in range(28, 40) for t in "amo")


TRIAL = bits(REPAIR)


def recipe(mask):
    check(len(mask) == 36 and not set(mask) - set("01"), "invalid mask")
    return "_".join(t for b, t in zip(mask, LABELS) if int(b)) or "full"


def check(valid, text):
    if not valid:
        raise ValueError(text)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, d):
    with p.open("x", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, allow_nan=False, indent=1)


def assess(item, s, stop):
    ok, why = review(item, s, stop)
    reason = proof(item, s, stop)
    return dict(
        strict=bool(grade(item, s, stop)[0]),
        ok=bool(ok or reason),
        reason=reason or why,
    )


def cases(suite="blind"):
    rows = read(Path(os.environ["CHAIN_REPAIR"]) / "suites" / (suite + ".json"))
    check(len({v["id"] for v in rows}) == len(rows), "case collision")
    return {x["id"]: x for x in rows}


def snapshot(p, pos, patch=None):
    records = {}
    header = struct.Struct("<6i")
    with p.open("rb") as f:
        while raw := f.read(header.size):
            t, r, i, s, h, a = header.unpack(raw)
            key = (r, i, s)
            check(
                t == pos
                and key not in records
                and a == int(key == patch)
                and 0 < h <= 32768,
                "wrong residual identity",
            )
            v = np.frombuffer(f.read(4 * h), dtype="<f4")
            check(v.size == h and np.isfinite(v).all(), "invalid activation")
            records[key] = v
    order = [
        (r, i, s)
        for r, start, end in [(0, 0, 28), (1, 12, 28), (0, 28, 40)]
        for i in range(start, end)
        for s in (0, 1)
    ]
    check(
        list(records) == order
        and len(set(map(len, records.values()))) == 1
        and (patch is None or patch in records),
        "wrong layer schedule: " + str(list(records)[-5:]),
    )
    return records


def parse(lines, watches, prompt, inject, limit):
    log = []
    tokens = []
    d = lines[-1].split()
    check(
        d[0] == "DONE"
        and d[5] in ("length", "stop")
        and int(d[8]) == 0
        and int(d[2]) == len(prompt),
        "invalid inference " + " ".join(d),
    )
    for s in lines[:-1]:
        v = s.split()
        check(not s.startswith("RESUME"), "state reuse")
        if s.startswith("F "):
            _, k, best, alt, l1, l2, a, la, b, lb, chosen = v
            k, best, alt, a, b, chosen = map(int, (k, best, alt, a, b, chosen))
            l1, l2, la, lb = map(float, (l1, l2, la, lb))
            check(
                (a, b) == watches
                and k == len(log)
                and best != alt
                and all(map(math.isfinite, (l1, l2, la, lb)))
                and l1 >= max(l2, la, lb) - 1e-6,
                "invalid scores",
            )
            check(
                chosen == (inject[1] if inject[0] == k else best),
                "unexpected intervention",
            )
            log.append(
                dict(
                    k=k,
                    preferred=best,
                    second=alt,
                    logits=[l1, l2],
                    watched=[la, lb],
                    emitted=chosen,
                )
            )
        if s.startswith("T "):
            tokens.append(int(v[1]))
    check(
        0 < len(tokens) == int(d[1]) <= limit
        and tokens == [x["emitted"] for x in log]
        and inject[0] < len(log),
        "incomplete generation",
    )
    return tokens, log, d[5]


class Bench:
    def __init__(self, path, wall=False, loop=None, challenger=None):
        self.path = work = Path(path).resolve()
        work.mkdir(parents=True, exist_ok=False)
        ai = Path(os.environ["CHAIN_AI"])
        r = Path(os.environ["CHAIN_REPAIR"])
        base = ai / "Strata-models/Qwen4-35B-A3B"
        t = base / "tokenizer/tokenizer.json"
        ref = read(r / "deck/reference.json")["q3"]
        check(sha(t) == ref["tokenizer"], "tokenizer revision")
        self.tok = Tokenizer.from_file(str(t))
        vault = History(Path(os.environ["CHAIN_POOL"]) / "qpool")

        def checkout(name):
            file = work / (name + ".safetensors")
            vault.checkout(name, file)
            check(
                sha(file)
                == ref["weights"][file.name]
                == vault.node(name)["weight_sha"],
                "parent drift",
            )
            return file

        c7 = (
            checkout("q4_c7_blend_v1_40_rec_15")
            if loop is None
            else Path(loop).resolve()
        )
        bundle = checkout("qwen4_wsp_bundle_v2_learned_wm_ak")
        old = base / "Qwen4-35B-A3B-Loop.safetensors"
        check(
            sha(old)
            == "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2",
            "loop parent",
        )
        if challenger is not None:
            old = Path(challenger[0]).resolve()
            check(sha(old) == challenger[1], "challenger revision")
        build = Path(__file__).resolve().parent
        exe = build / "build/strata-q4-lite.exe"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("INK_WSP_", "Q4_WSP_", "WSP_", "STRATA_"))
        }
        env.update(
            STRATA_HOME=str(work),
            PATH=os.pathsep.join(
                map(
                    str,
                    [
                        ai / "strata-q4/engine",
                        ai / "cuda/13.4.3/bin/x64",
                        ai / "cuda/13.4.3/bin",
                        env["PATH"],
                    ],
                )
            ),
            STRATA_Q4_NO_CHUNK="1",
            Q4_WSP_BUNDLE=str(bundle),
            Q4_WSP_MIDLOOP="1",
            Q4_WSP_WHITEMATTER="1",
            Q4_WSP_PORT_FILE=str(work / "isolated.bin"),
            WSP_SEARCH_SECOND=str(old),
        )
        if wall:
            env["WSP_LAB_WALL"] = "1"
        cmd = [
            exe,
            "--serve",
            "--model",
            base / "Qwen4-35B-A3B-Balanced.strata",
            "--ple-gguf",
            base / "Qwen4-35B-A3B-PLE-Q4.gguf",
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
            "2560",
            "--usage-profile",
            "off",
            "--ram-reserve-mib",
            "6144",
            "--loop-adapter",
            c7,
            "--loop-passes",
            "2",
            "--loop-coda",
            "universal",
        ]
        save(
            work / "config.json",
            dict(
                clock="wall" if wall else "logical20",
                engine=sha(exe),
                patch=sha(build / "probe.diff"),
                loop=sha(c7),
                bundle=sha(bundle),
                original=sha(old),
                tokenizer=sha(t),
                driver=sha(Path(__file__)),
                base_files={z.name: z.stat().st_size for z in (cmd[3], cmd[5])},
                passes=2,
                seed=71,
                reuse=False,
            ),
        )
        self.messages = queue.Queue()
        self.masks = []
        self.stderr = (work / "engine.log").open("wb")
        self.proc = subprocess.Popen(
            cmd,
            cwd=work,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def pump():
            for s in self.proc.stdout:
                self.messages.put(s.strip())
            self.messages.put(None)

        threading.Thread(target=pump, daemon=True).start()

    def until(self, key, wait=150):
        deadline = time.monotonic() + wait
        lines = []
        while True:
            s = self.messages.get(timeout=max(0.2, deadline - time.monotonic()))
            if s is None or s.startswith("ERR"):
                raise RuntimeError((s, lines[-3:]))
            lines.append(s)
            if s.startswith(key):
                return lines

    def __enter__(self):
        try:
            hello = self.until("READY", 900)
            check(any("loop_passes=2" in s for s in hello), "pass count")
            print(hello[-1][:160], flush=True)
            return self
        except BaseException:
            self.__exit__(True, None, None)
            raise

    def __exit__(self, typ, val, tb):
        p = self.proc
        try:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
                p.stdin.close()
                p.wait(20)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()
        finally:
            self.stderr.close()
        if typ:
            return
        check(p.returncode == 0, "engine exit")
        log = (self.path / "engine.log").read_text(errors="replace")
        for event in ("FENCE", "SWITCH"):
            check(
                re.findall(r"\[WSP-" + event + r"\] ([01]{36})", log) == self.masks,
                "missing or reordered " + event,
            )
        check(
            not re.search(
                r"cuda error|illegal memory access|nonfinite|out of memory", log, re.I
            ),
            "engine health",
        )
        save(
            self.path / "complete.json",
            dict(
                requests=len(self.masks),
                log=sha(self.path / "engine.log"),
                rows=sha(self.path / "trials.jsonl"),
            ),
        )

    def run(
        self,
        item,
        mask,
        tag,
        *,
        watch=(0, 1),
        inject=(-1, 0),
        tap=-1,
        restore=None,
        limit=48,
    ):
        prompt = self.tok.encode(
            message(True, item["prompt"]), add_special_tokens=False
        ).ids
        check(
            prompt[-1] == 248069
            and 0 < limit <= 48
            and len(prompt) + limit <= 2048
            and -1 <= tap < limit
            and not (restore and inject[0] >= 0),
            "invalid experiment",
        )
        key = None if restore is None else restore[0]
        pos = len(prompt) - 1 + tap if tap >= 0 else -1
        recipe(mask)
        if restore:
            check(tap >= 0 and np.isfinite(restore[1]).all(), "bad patch")
            (self.path / "restore.bin").write_bytes(
                np.asarray(restore[1], dtype="<f4").tobytes()
            )
        for name, s in [
            ("switch.txt", mask),
            ("fork.cfg", " ".join(map(str, watch + inject))),
            ("residual.cfg", " ".join(map(str, (pos, *(key or (-1, -1, -1)))))),
        ]:
            (self.path / name).write_text(s, encoding="ascii")
        if tap >= 0:
            (self.path / "residual.bin").write_bytes(b"")
        # Native GEN 2 is a pre-reading control, truncates the prompt and emits a dummy stop.
        # Ask for three actual decisions in this case. Use only the requested position.
        requested = limit
        limit = 3 if requested == 2 else requested
        self.proc.stdin.write(
            f"GEN {limit} temperature=0 seed=71 loop_passes=2 "
            + ",".join(map(str, prompt))
            + "\n"
        )
        self.proc.stdin.flush()
        lines = self.until("DONE")
        ids, log, stop = parse(lines, watch, prompt, inject, limit)
        snap = snapshot(self.path / "residual.bin", pos, key) if tap >= 0 else {}
        if restore:
            check(np.array_equal(snap[key], restore[1]), "restoration mismatch")
        self.masks.append(mask)
        answer = self.tok.decode(ids, skip_special_tokens=True).strip()
        row = dict(
            id=item["id"],
            tag=tag,
            mask=mask,
            prompt_ids=prompt,
            ids=ids,
            answer=answer,
            stop=stop,
            done=lines[-1],
            scores=log,
            watch=watch,
            force=inject,
            layer=key,
            tap=tap,
            requested=requested,
            limit=limit,
            free=not restore and inject[0] < 0 and limit == 48,
            **assess(item, answer, stop),
        )
        with (self.path / "trials.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return row, snap


FOCUS = "tabx3 parityx0 negx0 frozenx1 bytesx3".split()


def initial(bench):
    pairs = {}
    deck = cases()
    for key in FOCUS:
        records = []
        for m in [ORIGIN, TRIAL]:
            row, _ = bench.run(deck[key], m, "direct")
            print(
                key,
                recipe(m),
                row["answer"][:65],
                row["ok"],
                row["done"][:40],
                flush=True,
            )
            records.append(row)
        pairs[key] = records
    return pairs


if __name__ == "__main__":
    import sys

    with Bench(sys.argv[1]) as bench:
        initial(bench)
