"""Split export and fresh-process inference without the original six matrices."""

from __future__ import annotations

import argparse
import json
import shutil
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from branchflow import Pack, Stream, inverse
from fetch_example import FILES, REVISION, file_hash
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration


def export(folder, original, model, packs, priors):
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in FILES:
        if name != "model.safetensors":
            shutil.copyfile(original / name, folder / name)
            hashes[name] = FILES[name]
    state = {name: p.detach() for name, p in model.named_parameters()}
    if any(k.startswith("decoder.") and k.endswith(".wo.weight") for k in state):
        raise ValueError("Decoder projection remained in resident state")
    save_file(state, str(folder / "resident.safetensors"))
    hashes["resident.safetensors"] = file_hash(folder / "resident.safetensors")
    for i, (pack, prior) in enumerate(zip(packs, priors, strict=True)):
        target = folder / f"layer{i}.bin"
        shutil.copyfile(pack.path, target)
        header = (
            pack.positions.astype("<u2", copy=False).tobytes()
            + prior.astype("<f4", copy=False).tobytes()
        )
        with target.open("rb") as f:
            digests = b"".join(
                sha256(block).digest()
                for block in iter(lambda size=pack.page_bytes: f.read(size), b"")
            )
        name = f"layer{i}.idx"
        (folder / name).write_bytes(header + digests)
        hashes[name] = file_hash(folder / name)
    manifest = folder / "manifest.json"
    manifest.write_text(
        json.dumps({"revision": REVISION, "files": hashes}, sort_keys=True),
        encoding="utf-8",
    )
    return file_hash(manifest)


def restore(folder, digest, stack):
    # Only trust a digest supplied separately by the operator or a verified result.
    from experiment import PageLinear, projections

    blob = (folder / "manifest.json").read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError("Wrong split model or changed manifest")
    manifest = json.loads(blob)
    expected = (
        (set(FILES) - {"model.safetensors"})
        | {"resident.safetensors"}
        | {f"layer{i}.idx" for i in range(6)}
    )
    if manifest["revision"] != REVISION or set(manifest["files"]) != expected:
        raise ValueError("Unexpected split format")
    for name, check in manifest["files"].items():
        if file_hash(folder / name) != check:
            raise ValueError(f"Corrupt split component {name}")
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False
    )
    config = T5Config.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):
        model = T5ForConditionalGeneration(config)
    streams = []
    for i, block in enumerate(projections(model)):
        raw = (folder / f"layer{i}.idx").read_bytes()
        pos = np.frombuffer(raw, dtype="<u2", count=2048).copy()
        inverse(pos)
        pos.flags.writeable = False
        prior = np.frombuffer(raw, dtype="<f4", count=1024, offset=4096)
        pack = Pack(folder / f"layer{i}.bin", pos, 512, 2, "")
        # 116 payload + 8 digest + 2 reuse + 1 address pages per layer.
        s = stack.enter_context(Stream(pack, 116, prior=prior, page_hashes=raw[8192:]))
        streams.append(s)
        block.wo = PageLinear(s, None, None, "off")
    state = load_file(str(folder / "resident.safetensors"), device="cpu")
    for key in (
        "encoder.embed_tokens.weight",
        "decoder.embed_tokens.weight",
        "lm_head.weight",
    ):
        state[key] = state["shared.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    model.eval()
    if any(p.is_meta for p in model.parameters()):
        raise ValueError("Missing resident weights")
    return tok, model, streams


@torch.inference_mode()
def main(args):
    from experiment import PROMPTS, decode, stats

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    with ExitStack() as stack:
        tok, model, streams = restore(args.folder, args.digest, stack)
        if args.prompt:
            ids, _ = decode(tok, model, args.prompt)
            print(tok.decode(ids, skip_special_tokens=True))
            print("Projection pages read", stats(streams)["late"])
            return
        if not args.baseline or not args.output:
            raise ValueError("Supply --prompt or both --baseline and --output")
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        if (
            baseline["prompts_sha256"] != file_hash(PROMPTS)
            or baseline["export_manifest_sha256"] != args.digest
        ):
            raise ValueError("Test set or split model mismatch")
        data = json.loads(PROMPTS.read_text(encoding="utf-8"))
        cases = []
        for i, p in enumerate(p for group in data["test"].values() for p in group):
            for s in streams:
                s.reset()
            before = stats(streams)
            ids, _ = decode(tok, model, p)
            counts = stats(streams) - before
            cases.append(
                {
                    "ids": ids,
                    "equal_ids": ids == baseline["reference_ids"][i],
                    "pages": counts["late"],
                }
            )
        fixed = sum(
            s.keep * s.pack.page_bytes
            + len(s.page_hashes)
            + s.pack.positions.nbytes
            + s.prior.nbytes
            + s.recent.nbytes
            for s in streams
        )
        report = {
            "export_manifest_sha256": args.digest,
            "cases": cases,
            "resident_unique_weights": sum(
                {p.data_ptr(): p.numel() for p in model.parameters()}.values()
            ),
            "projection_payload_cap": sum(s.keep * s.pack.page_bytes for s in streams),
            "projection_payload_plus_tables_cap": fixed,
            "peak_gather_bytes": max(s.peak_gather for s in streams),
            "bytes": stats(streams)["late"] * 4096,
            "counts": dict(stats(streams)),
            "matches": sum(c["equal_ids"] for c in cases),
        }
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(
            "Matches",
            report["matches"],
            "of",
            len(cases),
            "Bytes",
            report["bytes"],
            "Budget",
            fixed,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--prompt")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
