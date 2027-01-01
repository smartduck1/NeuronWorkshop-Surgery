"""Operate the teacher for a bounded number of local trials and verify recorded segments on restart."""

import argparse, sys, time, os
from pathlib import Path
from pilot import pilot, read, journal, immutable, sha, need, TOOLS, HERE, lock


def seals(dest, steps):
    count = 0
    for name in sorted((dest / "seals").glob("*.json")):
        row = read(name)
        k = row["steps"]
        need(
            count < k <= steps
            and name.name == f"{k:07}.json"
            and sha(dest / f"step-{k - 1:07}.json") == row["digest"],
            "changed segment or missing tail",
        )
        count = k
    return count


def run(root, out, steps, seconds, seed, cap, patience, chunk):
    need(
        1 <= steps <= 50000 and 1 <= seconds <= 2592000 and 1 <= chunk <= 2000,
        "invalid run limits",
    )
    t = time.monotonic()
    root = root.resolve()
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    sealsdir = out / "seals"
    sealsdir.mkdir(exist_ok=True)
    with lock(sealsdir):
        if (out / "STOP").exists():
            print("STOP requested. No GPU work started.")
            return
        pinned = sealsdir / "dependencies.sha"
        sig = {
            k.name: sha(k)
            for k in [
                HERE / "bot.py",
                TOOLS / "wsp_live_surgery.py",
                TOOLS / "lab189_chain/wsp_chaintrace.py",
            ]
        }
        if not pinned.exists():
            immutable(pinned, sig)
        need(read(pinned) == sig, "changed dependencies")
        rows = journal(out)
        n = len(rows)
        signed = seals(out, n)
        while n < steps:
            left = int(seconds - (time.monotonic() - t))
            if left < 1 or (out / "STOP").exists():
                break
            budget = cap - (
                (sum(p.stat().st_size for p in sealsdir.iterdir()) + 1048575) // 1048576
            )
            if budget < 64:
                break
            goal = min(n + chunk, steps)
            pilot(
                root,
                out,
                steps=goal,
                seconds=left,
                seed=seed,
                cap=budget,
                patience=patience,
            )
            rows = journal(out)
            now = len(rows)
            if now > signed:
                winner = next((r for r in rows[::-1] if r.get("checkpoint")), None)
                immutable(
                    sealsdir / f"{now:07}.json",
                    dict(
                        steps=now,
                        digest=sha(out / f"step-{now - 1:07}.json"),
                        winner=winner and winner["step"],
                    ),
                )
                signed = now
            if now < goal:
                break
            n = now
        print("Verified steps", len(rows), "sealed prefix", signed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    for key, default in dict(
        steps=500, seconds=900, seed=72, cap=4096, patience=200, chunk=250
    ).items():
        p.add_argument("--" + key, type=int, default=default)
    run(**vars(p.parse_args()))
