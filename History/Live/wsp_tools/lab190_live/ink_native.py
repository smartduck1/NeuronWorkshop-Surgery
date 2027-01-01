"""Private, single-writer Strata Inkling adapter session. Switches reset state and never touch the launcher."""

import os, hashlib, json, queue, threading, subprocess, struct, re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from safetensors.numpy import load_file
from wsp_q4_trace import Bench, parse, check, sha, read, save, assess
from wsp_witness import message

labels = ["forget11", "gain11", "forget17", "gain17", "port", "memory"]
keys = [
    "model.llm.layers." + str(i) + ".controllers.mlp." + s + "_weight.lora_B"
    for i in (11, 17)
    for s in ("forget", "gain")
]
ports = ["wsp.Q_port", "wsp.Q_calc", "wsp.Q_code"]
buffers = ["wsp.wm." + s for s in ("K", "O", "Q", "V")]
base = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
edit = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def hashbytes(d):
    return hashlib.sha256(d).hexdigest()


class InkWeights:
    def __init__(self):
        tk = Path(os.environ["CHAIN_POOL"]).parent
        ref = read(Path(os.environ["CHAIN_REPAIR"]) / "deck/reference.json")
        self.files = []
        for i in ("i0", "i3"):
            [(name, h)] = ref[i]["weights"].items()
            p = tk / "local_surgery_ledger" / name
            check(sha(p) == h, "Inkling checkpoint drift")
            self.files.append(p)
        self.left, self.right = map(lambda x: load_file(str(x)), self.files)
        check(
            set(self.right) == set(self.left) | set(buffers)
            and set(self.right) - set(self.left) == set(buffers),
            "different WM layout",
        )
        self.verify(self.right)

    def verify(self, data):
        expected = set(self.right) if buffers[0] in data else set(self.left)
        check(set(data) == expected, "unsupported keys")
        for name, v in data.items():
            ref = self.right[name]
            check(
                v.shape == ref.shape
                and v.dtype == ref.dtype == np.float32
                and np.isfinite(v).all(),
                "bad factor " + name,
            )
            if name not in keys + ports:
                check(np.array_equal(v, ref), "outside registered edit family " + name)

    def tensors(self, spec):
        if isinstance(spec, Path):
            d = load_file(str(spec))
            self.verify(d)
            return d
        check(
            len(spec) == 6
            and all(np.isfinite(t) and -1 <= t <= 2 for t in spec)
            and spec[4] in (0, 1)
            and spec[5] in (0, 1),
            "bad weights",
        )
        d = (self.right if spec[5] else self.left).copy()
        for u, n in zip(list(spec[:4]) + [spec[4]] * 3, keys + ports):
            a, b = self.left[n], self.right[n]
            d[n] = (
                b
                if u == 1
                else a
                if u == 0
                else ((1 - u) * a.astype(float) + u * b).astype("<f4")
            )
        self.verify(d)
        return d

    def pack(self, spec):
        d = self.tensors(spec)
        data = b"".join(d[n].tobytes() for n in keys + ports)
        wm = int(buffers[0] in d)
        return hashbytes(data + bytes([wm])), data, wm

    def persist(self, spec, p):
        d = self.tensors(spec)
        from safetensors.numpy import save as serialize

        with p.open("xb") as f:
            f.write(serialize(d))
        check(self.pack(spec) == self.pack(p), "storage mismatch")
        return sha(p)


def capture(path, tap, visit):
    obj = {}
    h = struct.Struct("<4i")
    with path.open("rb") as f:
        for expected in range(48):
            step, k, patched, size = h.unpack(f.read(h.size))
            check(
                step == tap
                and k == expected
                and patched == int(k == visit)
                and size == 2304,
                "visit mismatch",
            )
            v = np.frombuffer(f.read(size * 4), "<f4")
            check(v.size == size and np.isfinite(v).all(), "invalid trace")
            obj[k] = v
        check(not f.read(1), "unexpected extra traces")
    return obj


class InkSession:
    engine_path = "ink-build/src/inkling2/strata-inkling.exe"
    until = Bench.until

    def __init__(self, path, *, reference=None, draft=False):
        self.reference = reference
        check(not draft or reference is not None, "drafts require independent loader")
        self.path = work = Path(path).resolve()
        work.mkdir(parents=True, exist_ok=False)
        self.weights = InkWeights()
        ai = Path(os.environ["CHAIN_AI"])
        model = ai / "Strata-models/Inkling-2-Mini"
        t = model / "tokenizer.json"
        self.tok = Tokenizer.from_file(str(t))
        self.tokenizer = sha(t)
        check(
            self.tokenizer
            == read(Path(os.environ["CHAIN_REPAIR"]) / "deck/reference.json")["i0"][
                "tokenizer"
            ],
            "tokenizer changed",
        )
        exe = Path(__file__).resolve().parent / self.engine_path
        self.env = env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("STRATA_", "INK_WSP_", "Q4_WSP_", "WSP_"))
        }
        env.update(
            STRATA_HOME=str(work),
            PATH=os.pathsep.join(
                map(
                    str,
                    [
                        ai / "strata-tq/engine-gpuvis",
                        ai / "cuda/13.4.3/bin/x64",
                        ai / "cuda/13.4.3/bin",
                        env["PATH"],
                    ],
                )
            ),
            INK_WSP_LORA=str(self.weights.files[1]),
            INK_WSP_MIDLOOP="1",
            INK_WSP_PORT_FILE=str(work / "isolated.bin"),
            INK_WSP_WHITEMATTER="1",
            INK_WSP_LORA_SCALE="1.0",
            INK_WSP_CLOCK="logical",
            INK_WSP_BENCH="fixed",
            WSP_CLOCK_INPUT="20",
        )
        cmd = [
            exe,
            "--serve",
            "--native",
            model / "Inkling-2-Mini-SQ-10.strata",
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
            "--draft",
            "off",
        ]
        if reference is not None:
            exe = cmd[0] = (
                Path(__file__).resolve().parent
                / "ref-build/src/inkling2/strata-inkling.exe"
            )
            env["INK_WSP_LORA"] = str(reference.resolve())
            if draft:
                cmd[-1] = "auto"
        self.cfg = dict(
            reference=sha(reference) if reference is not None else None,
            draft=draft,
            engine=sha(exe),
            tokenizer=self.tokenizer,
            parents=[sha(p) for p in self.weights.files],
            clock="20ms",
            reset=True,
            base_size=cmd[3].stat().st_size,
            driver=sha(Path(__file__)),
        )
        save(work / "config.json", self.cfg)
        self.messages = queue.Queue()
        self.masks = []
        self.current = None
        self.last = None
        self.stderr = (work / "engine.log").open("wb")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=work,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            encoding="utf8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def pump():
            for line in self.proc.stdout:
                self.messages.put(line.strip())
            self.messages.put(None)

        threading.Thread(target=pump, daemon=True).start()

    def __enter__(self):
        try:
            print(self.until("READY", 600)[-1][:150], flush=True)
            self.start_resets = len(
                re.findall(
                    r"\[WSP-BENCH\] reset=(\d+)",
                    (self.path / "engine.log").read_text(errors="replace"),
                )
            )
            check(
                self.start_resets == (1 if self.reference is not None else 0),
                "unexpected startup reset count",
            )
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
                p.wait(30)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()
        finally:
            self.stderr.close()
        if typ:
            return
        log = (self.path / "engine.log").read_text(errors="replace")
        check(
            p.returncode == 0
            and "logical-20ms" in log
            and "Mid-Loop ONLINE" in log
            and ("LEARNED" in log or self.reference is not None),
            "Inkling runtime drift",
        )
        check(
            re.findall(r"\[SURGERY\] (\w+) ([01])", log)
            == (self.masks if self.reference is None else [])
            and list(map(int, re.findall(r"\[WSP-BENCH\] reset=(\d+)", log)))
            == list(range(1, self.start_resets + len(self.masks) + 1)),
            "missing reset",
        )
        save(
            self.path / "complete.json",
            dict(
                count=len(self.masks),
                log=sha(self.path / "engine.log"),
                rows=sha(self.path / "trials.jsonl"),
            ),
        )

    def run(
        self,
        item,
        spec,
        tag,
        *,
        watch=(0, 1),
        inject=(-1, 0),
        tap=-1,
        restore=None,
        limit=48,
    ):
        check(self.reference is None, "use original() for direct loading")
        prompt = self.tok.encode(
            message(False, item["prompt"]), add_special_tokens=False
        ).ids
        check(
            prompt[-1] == 200004
            and len(prompt) + limit <= 4096
            and 0 < limit <= 256
            and -1 <= tap < limit
            and -1 <= inject[0] < limit,
            "invalid trial",
        )
        visit = -1 if restore is None else restore[0]
        if restore:
            check(
                0 <= visit < 48
                and tap >= 0
                and inject[0] < 0
                and restore[1].shape == (2304,)
                and np.isfinite(restore[1]).all(),
                "bad activation",
            )
            (self.path / "restore.bin").write_bytes(
                np.asarray(restore[1], dtype="<f4").tobytes()
            )
        if spec != self.last or isinstance(spec, Path):
            digest, packed, wm = self.weights.pack(spec)
            if self.current != digest:
                (self.path / "factors.bin").write_bytes(packed)
            self.current = digest
            self.wm = wm
            self.last = spec
        digest = self.current
        (self.path / "trial.cfg").write_text(
            f"{digest} {self.wm} {tap} {visit}", encoding="ascii"
        )
        (self.path / "fork.cfg").write_text(
            " ".join(map(str, watch + inject)), encoding="ascii"
        )
        if tap >= 0:
            (self.path / "trace.bin").write_bytes(b"")
        self.proc.stdin.write(
            f"GEN {limit} temperature=0 top_k=1 top_p=1.0 "
            + ",".join(map(str, prompt))
            + "\n"
        )
        self.proc.stdin.flush()
        lines = self.until("DONE", 180)
        try:
            ids, scores, stop = parse(lines, watch, prompt, inject, limit)
        except Exception:
            save(self.path / "protocol_error.json", lines)
            raise
        snap = capture(self.path / "trace.bin", tap, visit) if tap >= 0 else {}
        if restore:
            check(np.array_equal(snap[visit], restore[1]), "intervention failed")
        self.masks.append((digest, str(self.wm)))
        answer = self.tok.decode(ids, skip_special_tokens=True).strip()
        from code_checks import assessment

        grading = assessment if item["kind"] == "function" else assess
        row = dict(
            id=item["id"],
            tag=tag,
            mask=digest,
            spec=spec if not isinstance(spec, Path) else sha(spec),
            ids=ids,
            prompt_ids=prompt,
            answer=answer,
            stop=stop,
            done=lines[-1],
            scores=scores,
            watch=watch,
            force=inject,
            layer=None if visit == -1 else visit,
            tap=tap,
            limit=limit,
            free=restore is None
            and inject[0] < 0
            and limit == (112 if item["kind"] == "function" else 48),
            **grading(item, answer, stop),
        )
        with (self.path / "trials.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        return row, snap

    def original(self, item, pass_id):
        check(self.reference is not None, "independent load required")
        prompt = self.tok.encode(
            message(False, item["prompt"]), add_special_tokens=False
        ).ids
        self.proc.stdin.write(
            "GEN 48 temperature=0 top_k=1 top_p=1.0 "
            + ",".join(map(str, prompt))
            + "\n"
        )
        self.proc.stdin.flush()
        lines = self.until("DONE", 180)
        tokens = [int(s.split()[1]) for s in lines if s.startswith("T ")]
        d = lines[-1].split()
        check(
            not any(s.startswith("RESUME") for s in lines)
            and 0 < len(tokens) == int(d[1]) <= 48
            and int(d[2]) == len(prompt)
            and d[5] in ("stop", "length")
            and int(d[8]) == 0,
            "direct control failed",
        )
        if not self.cfg["draft"]:
            check(int(d[7]) == 0, "unexpected draft")
        answer = self.tok.decode(tokens, skip_special_tokens=True).strip()
        self.masks.append(self.cfg["reference"])
        row = dict(
            id=item["id"],
            tag=pass_id,
            prompt_ids=prompt,
            ids=tokens,
            stop=d[5],
            done=lines[-1],
            answer=answer,
            **assess(item, answer, d[5]),
        )
        with (self.path / "trials.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row
