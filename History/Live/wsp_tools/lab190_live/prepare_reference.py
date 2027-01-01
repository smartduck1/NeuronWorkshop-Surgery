"""Independent Inkling loader. Only isolate memory, use the same clock, and disable cache reuse.
No replacement weights or token hooks are compiled into this binary.
"""

import shutil, sys, difflib
from pathlib import Path
from prepare_ink import sha, sub


def prepare(src, bench, dest):
    if sha(bench) != "9c6ffadb7f37c204964a1f703cbf6656a476439ca71ad2c7249bf1ce89c22da9":
        raise ValueError("bench changed")
    files = {
        "cuda/ink_wsp_loop.cuh": "83abfe3361cdcddcae7575458df2973e7df3f1cd8a95bd24be8c6d7ef44af741",
        "cuda/ink_runner.cuh": "c3f97bd192af94852066770e0f9b70b01d3813b1d68d3938873ce3cb81c89f6f",
        "ink_serve.h": "ef3502671a4f476cb7eafdbba594530f89e65f4379849e567d4641a4a169fb1e",
    }
    changes = {}
    diff = []
    for name, h in files.items():
        f = src / "src/inkling2" / name
        if sha(f) != h:
            raise ValueError("source changed")
        old = z = f.read_text(encoding="utf8")
        if name.endswith("loop.cuh"):
            z = bench.read_text(encoding="utf8")
        elif name.endswith("runner.cuh"):
            z = sub(
                z,
                "        wsp.init(m, max_batch, st);",
                "        wsp.init(m, max_batch, st);\n        wsp.bench_setup(max_slots,m.ls_active);",
            )
            z = sub(
                z,
                "    void reset_slot(int slot) {",
                "    void reset_slot(int slot) {\n        wsp.bench_reset(st);",
            )
        else:
            z = sub(
                z,
                "        (void)used_ckpt;",
                "        (void)used_ckpt;\n        reuse=0;",
            )
            z = sub(
                z,
                "rq.ckpt_pending = (pg.images.empty() && rq.prompt_len >= 16 && reuse < rq.prompt_len - 1);",
                "rq.ckpt_pending = false;",
            )
        changes[name] = z
        diff += list(
            difflib.unified_diff(
                old.splitlines(True),
                z.splitlines(True),
                fromfile="a/src/inkling2/" + name,
                tofile="b/src/inkling2/" + name,
            )
        )
    shutil.copytree(src, dest)
    for name, z in changes.items():
        (dest / "src/inkling2" / name).write_bytes(z.encode())
    (dest.parent / "reference.diff").write_bytes("".join(diff).encode())


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
