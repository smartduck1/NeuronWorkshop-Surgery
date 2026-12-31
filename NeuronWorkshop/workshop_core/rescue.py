"""Private, byte-exact base recovery from a self-contained native bake.

Keep the printed SHA-256 separately. A recovery set can recreate every
original input file, including files intentionally removed by a revision.
To distribute only a final model, share only the model directory.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

from . import delivery
from .common import (
    check_digest,
    digest,
    hashfile,
    inside,
    is_link,
    load,
    require,
    write_new,
)
from .progress import measure


def _read(folder, sha256):
    root = Path(folder).absolute()
    require(root.is_dir() and not is_link(root), "Choose a real export directory")
    root = root.resolve()
    recovery = inside(root, "recovery", file=False)
    model = inside(root, "model", file=False)
    require(recovery.is_dir() and model.is_dir(), "Missing recovery or model folder")
    index = delivery._index(recovery, check_digest(sha256))
    receipt = load(inside(root, "receipt.json"), limit=512 << 20)
    require(
        digest(receipt) == index["receipt"]
        and all(receipt.get(k) == index[k] for k in ("base", "revision", "status"))
        and receipt.get("entry") == index["target"],
        "Receipt and private recovery data disagree",
    )
    return root, model, recovery, index


def _summary(index, sha256):
    records = index["files"]
    return dict(
        sha256=sha256,
        revision=index["revision"],
        base=index["base"],
        original_files=sum(r["before"] is not None for r in records),
        final_files=sum(r["after"] is not None for r in records),
        original_bytes=sum(r["before"]["size"] for r in records if r["before"]),
        patches=sum("patch" in r for r in records),
        patch_bytes=sum(r.get("bytes", 0) for r in records),
    )


def info(folder):
    """Read the advertised recovery ID. This alone does not verify any model bytes."""
    pin = hashfile(inside(folder, "recovery/delivery.json"))
    return _summary(_read(folder, pin)[-1], pin)


def _list(folder, expected):
    present = set()
    for path in folder.rglob("*"):
        require(not is_link(path), "A recovery input was redirected")
        if path.is_dir():
            continue
        require(path.is_file(), "Unexpected special file")
        present.add(path.relative_to(folder).as_posix())
    require(present == expected, "Unexpected or missing files in " + folder.name)


def verify(folder, *, sha256):
    """Check the pinned receipt, every final file and the reconstructed original hashes.

    Reads the final files and the reverse deltas, discarding the decoded
    bytes. No checkpoint loader, project, model or history is required.
    """
    root, model, recovery, index = _read(folder, sha256)
    records = index["files"]
    _list(model, {x["path"] for x in records if x["after"]})
    _list(recovery, {"delivery.json"} | {x["patch"] for x in records if "patch" in x})
    total = sum((x["after"] or x["before"])["size"] for x in records)
    empty = any(x["after"] is None for x in records)
    from contextlib import nullcontext

    with (
        (
            tempfile.TemporaryDirectory(prefix="nw-empty-") if empty else nullcontext()
        ) as tmp,
        measure("Checking recovery bytes", total) as advance,
    ):
        blank = None
        if empty:
            blank = Path(tmp) / "empty"
            blank.touch(exist_ok=False)
        for x in records:
            before, after = x["before"], x["after"]
            final = inside(model, x["path"]) if after else blank
            if "patch" in x:
                decoded = delivery._reader(
                    final,
                    inside(recovery, x["patch"]),
                    True,
                    x["sha256"],
                    lambda pos, data: None,
                    index["revision"],
                )
                require(
                    decoded["result"]
                    == (before["sha256"] if before else delivery.EMPTY)
                    and decoded["source"]
                    == (after["sha256"] if after else delivery.EMPTY)
                    and decoded["bytes"] == (before["size"] if before else 0)
                    and final.stat().st_size == (after["size"] if after else 0),
                    "Wrong endpoint for " + x["path"],
                )
            else:
                require(
                    delivery._description(final) == before == after,
                    "An unchanged file drifted",
                )
            advance((after or before)["size"])
    require(
        _read(root, sha256)[-1] == index, "Recovery index changed during verification"
    )
    return dict(**_summary(index, sha256), checked=True)


def restore(folder, output, *, sha256):
    """Recreate the original file tree in a new directory, even after the history was lost."""
    root, model, recovery, index = _read(folder, sha256)
    require(
        not Path(output).resolve().is_relative_to(root),
        "Choose a destination outside this export",
    )
    result = delivery.install(model, recovery, output, sha256=sha256, reverse=True)
    return dict(
        **_summary(index, sha256),
        entry=result["entry"],
        output=str(Path(output).absolute()),
        exact_files=True,
    )


def _attach(project, final, folder, receipt):
    """Called before publication while the original model and verified output still exist."""
    summary = delivery._pack(project.model, final, receipt, folder / "recovery")
    pin = summary["sha256"]
    verified = verify(folder, sha256=pin)
    project.verify_base()
    project._check_materialized(final, receipt["snapshot"])
    # Read original file identities after the reverse pass as a final cross-check.
    index = delivery._index(folder / "recovery", pin)
    originals = {r["path"]: r["before"] for r in index["files"] if r["before"]}
    require(
        originals.keys() == project.model.files.keys(),
        "Recovery file set differs from the original",
    )
    for name, x in originals.items():
        require(
            delivery._description(project.model.files[name]) == x,
            "Wrong original recovery bytes",
        )
    require(
        verified["revision"] == receipt["revision"],
        "Recovery belongs to another revision",
    )
    write_new(
        folder / "PRIVATE RECOVERY.txt",
        f"""Neuron Workshop 208   |   Private original files

Only the model folder is needed at inference time. A recipient with the
recovery folder and model can reconstruct all original files, including
deleted inputs. Keep recovery data private unless you intend to share those.

Save this SHA-256 separately before moving the export.

{pin}

In Workshop, choose Restore original files from Projects. Or run these
commands from the Workshop source. Replace EXPORT and NEW_FOLDER with paths.

python workshop.py verify-recovery EXPORT --sha256 {pin}
python workshop.py restore-original EXPORT NEW_FOLDER --sha256 {pin}

Recovery uses the model and recovery folders plus receipt.json. It works
without the edit history or a model loader. To reconstruct intermediate
versions as well, keep your project history.
""",
    )
