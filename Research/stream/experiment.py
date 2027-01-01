"""Run T5-small greedy decoding with physical FP32 page reads in six projections."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import transformers
from branchflow import Links, Pack, Stream, order_for
from fetch_example import FILES, REVISION, file_hash, verify
from transformers import AutoTokenizer, T5ForConditionalGeneration

STEPS = 16
PROMPTS = Path(__file__).with_name("prompts.json")


def projections(model):
    return [b.layer[-1].DenseReluDense for b in model.decoder.block]


def load(path):
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = T5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, use_safetensors=True, trust_remote_code=False
    ).eval()
    return tokenizer, model


def decode(tokenizer, model, prompt):
    t = tokenizer(prompt, return_tensors="pt")
    out = model.generate(
        input_ids=t.input_ids,
        attention_mask=t.attention_mask,
        do_sample=False,
        num_beams=1,
        max_new_tokens=STEPS,
        use_cache=True,
        return_dict_in_generate=True,
        output_logits=True,
    )
    ids = out.sequences[0, 1:].tolist()
    logits = torch.cat(out.logits).float().numpy()
    if len(ids) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Invalid decoder output")
    return ids, logits


def trace(tokenizer, model, prompts):
    blocks = projections(model)
    acts = [[] for _ in blocks]

    def capture(i):
        def hook(module, inputs):
            x = inputs[0]
            if x.shape[:2] != (1, 1) or x.dtype != torch.float32:
                raise ValueError(
                    "This measurement needs one FP32 decoder token at a time"
                )
            acts[i].append(x[0, 0].numpy().copy())

        return hook

    with ExitStack() as stack:
        for i, block in enumerate(blocks):
            stack.callback(block.wo.register_forward_pre_hook(capture(i)).remove)
        lengths = [len(decode(tokenizer, model, p)[0]) for p in prompts]
    arr = np.asarray(acts)
    if arr.shape[1] != sum(lengths) or not np.isfinite(arr).all():
        raise ValueError("Incomplete trace")
    return arr


def density_control(path, tests):
    tok, model = load(path)
    a = trace(tok, model, [p for _, p in tests])
    return {
        "activation": model.config.feed_forward_proj,
        "shape": list(a.shape),
        "active": int(np.count_nonzero(a)),
        "total": a.size,
        "per_layer_active_fraction": (a != 0).mean(axis=(1, 2)).tolist(),
        "safetensors_sha256": file_hash(path / "model.safetensors"),
    }


def make_packs(path, model, training, workshop, model_dir):
    if workshop:
        sys.path.insert(0, str(workshop))
        from workshop_core import open_model

        source = open_model(model_dir / "model.safetensors")
    natural, packed, links, priors = [], [], [], []
    small, large = [], []
    for i, block in enumerate(projections(model)):
        rows = block.wo.weight.detach().numpy().T
        if workshop:
            key = f"decoder.block.{i}.layer.2.DenseReluDense.wo.weight"
            other = source.read(key).T
            if not np.array_equal(rows, other):
                raise ValueError("Workshop and runtime weights disagree")
            rows = other
        order = order_for(training[i])
        small.append(Pack.write(path / f"single{i}", rows, np.arange(len(rows)), 1))
        large.append(Pack.write(path / f"eight{i}", rows, order_for(training[i], 8), 8))
        natural.append(Pack.write(path / f"natural{i}", rows, np.arange(len(rows))))
        packed.append(Pack.write(path / f"packed{i}", rows, order))
        active = (training[i][:, order] != 0).reshape(len(training[i]), -1, 2)
        priors.append(active.any(axis=2).mean(axis=0, dtype=np.float32))
        if i:
            links.append(Links.fit(training[i - 1], training[i], order))
    return natural, packed, links, priors, small, large


class PageLinear(torch.nn.Module):
    # T5 inspects the dtype of wo.weight. All inputs here remain in FP32.
    weight = None

    def __init__(self, current, after, links, policy):
        super().__init__()
        self.current, self.after, self.links, self.policy = (
            current,
            after,
            links,
            policy,
        )

    def forward(self, hidden):
        if (
            hidden.shape[:2] != (1, 1)
            or hidden.device.type != "cpu"
            or hidden.dtype != torch.float32
        ):
            raise ValueError("Use CPU, FP32 and a single decoder step")
        x = hidden[0, 0].numpy()
        if self.after is not None and self.policy != "off":
            hints = self.links.propose(x, self.policy, self.after.hot, self.after.ahead)
            self.after.prefetch(hints)
        ids, rows = self.current.gather(x)
        if not len(ids):
            return hidden.new_zeros((1, 1, self.current.pack.columns))
        # Canonical ordering avoids different sums across predictor and layout policies.
        y = torch.from_numpy(x[ids]) @ torch.from_numpy(rows)
        return y.reshape(1, 1, -1)


def stats(streams):
    return sum((s.counters for s in streams), Counter())


def compare(ref, output):
    base, logits = ref
    ids, trial = output
    n = min(len(ids), len(base))
    first = next((i for i in range(n) if ids[i] != base[i]), n)
    common = min(first + 1, n)
    return {
        "equal_ids": base == ids,
        "common_prefix": first,
        "first_difference": None if base == ids else first,
        "max_logit_delta_same_prefix": float(
            np.abs(trial[:common] - logits[:common]).max()
        ),
    }


def run_policy(
    model, tok, tests, refs, packs, links, keep, ahead, policy, expected, priors=None
):
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                Stream(p, keep, ahead, None if priors is None else priors[i])
            )
            for i, p in enumerate(packs)
        ]
        for i, block in enumerate(projections(model)):
            has_next = i + 1 < len(streams)
            block.wo = PageLinear(
                streams[i],
                streams[i + 1] if has_next else None,
                links[i] if has_next and policy != "off" else None,
                policy,
            )
        cases = []
        predictions = []
        t = perf_counter()
        for j, (kind, prompt) in enumerate(tests):
            for s in streams:
                s.reset()
            before = stats(streams)
            out = decode(tok, model, prompt)
            predictions.append(out)
            counts = stats(streams) - before
            if (
                counts["calls"] != len(out[0]) * len(streams)
                or counts["early"] != counts["useful"] + counts["unused"]
                or counts["needed"]
                != counts["hits"] + counts["late"] + counts["useful"]
            ):
                raise ValueError("Accounting mismatch")
            identical = expected is None or (
                out[0] == expected[j][0] and np.array_equal(out[1], expected[j][1])
            )
            cases.append(
                dict(
                    case=j,
                    kind=kind,
                    tokens=len(out[0]),
                    reads=counts["late"] + counts["early"],
                    counts=dict(counts),
                    matches_sparse_logits=identical,
                    **compare(refs[j], out),
                )
            )
        elapsed = perf_counter() - t
        c = stats(streams)
        page = packs[0].page_bytes
        if any(s.peak_pages > keep + ahead for s in streams):
            raise ValueError("Payload cache exceeded the requested bound")
        result = {
            "policy": policy,
            "retention": "reuse" if priors is not None else "lru",
            "retention_state_bytes": 0
            if priors is None
            else 2 * sum(v.nbytes for v in priors),
            "keep": keep,
            "ahead": ahead,
            "page_bytes": page,
            "payload_cap_bytes": (keep + ahead) * page * len(packs),
            "sum_layer_peak_payload_bytes": sum(s.peak_pages for s in streams) * page,
            "peak_gather_bytes": max(s.peak_gather for s in streams),
            "counts": dict(c),
            "per_layer": [dict(s.counters) for s in streams],
            "cases": cases,
            "tokens": sum(x["tokens"] for x in cases),
            "total_bytes": page * (c["early"] + c["late"]),
            "demand_bytes": page * c["late"],
            "unused_bytes": page * c["unused"],
            "seconds": round(elapsed, 4),
            "matches": sum(x["equal_ids"] for x in cases),
            "matches_sparse_logits": all(x["matches_sparse_logits"] for x in cases),
            "max_logit_delta_same_prefix": max(
                x["max_logit_delta_same_prefix"] for x in cases
            ),
        }
        return result, predictions


@torch.inference_mode()
def main(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    verify(args.model)
    corpus = json.loads(PROMPTS.read_text(encoding="utf-8"))
    calibration = corpus["calibration"]
    tests = [(k, p) for k, group in corpus["test"].items() for p in group]
    if len(set(calibration + [p for _, p in tests])) != len(calibration) + len(tests):
        raise ValueError("Duplicate prompt")
    tok, model = load(args.model)
    total_params = sum(p.numel() for p in model.parameters())
    training = trace(tok, model, calibration)
    report = {
        "model": "google-t5/t5-small",
        "revision": REVISION,
        "weights_sha256": FILES["model.safetensors"],
        "prompts_sha256": file_hash(PROMPTS),
        "tokens_limit": STEPS,
        "params": total_params,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "threads": 4,
        "workshop_cross_check": bool(args.workshop),
        "calibration_shape": list(training.shape),
        "runs": {},
    }
    print("Calibration", training.shape, flush=True)
    with TemporaryDirectory() as tmp:
        natural, packed, links, priors, small, large = make_packs(
            Path(tmp), model, training, args.workshop, args.model
        )
        del training
        report.update(
            map_bytes=sum(v.nbytes for v in links),
            address_bytes=sum(p.positions.nbytes for p in packed),
            packed_fingerprints=[p.digest for p in packed],
            full_projection_bytes=sum(p.pages * p.page_bytes for p in packed),
        )
        t = perf_counter()
        refs = [decode(tok, model, p) for _, p in tests]
        report.update(
            resident_decode_seconds=round(perf_counter() - t, 4),
            reference_ids=[out[0] for out in refs],
        )
        for b in projections(model):
            b.wo = torch.nn.Identity()
        if args.export:
            from cold import export

            report["export_manifest_sha256"] = export(
                args.export, args.model, model, packed, priors
            )
        if (
            4 * (total_params - sum(p.numel() for p in model.parameters()))
            != report["full_projection_bytes"]
        ):
            raise ValueError("Unexpected removed parameter count")
        reference = None
        for key, files, keep, ahead, policy in [
            ("natural_no_cache", natural, 0, 0, "off"),
            ("paired_no_cache", packed, 0, 0, "off"),
            ("natural_lru", natural, 128, 0, "off"),
            ("paired_lru", packed, 128, 0, "off"),
            ("reserved_only", packed, 120, 8, "off"),
            ("frequency", packed, 120, 8, "prior"),
            ("learned", packed, 120, 8, "map"),
            ("selective", packed, 120, 8, "selective"),
            ("unlikely", packed, 120, 8, "cold"),
            ("reuse", packed, 126, 0, "off"),
            ("reuse_early", packed, 118, 8, "selective"),
            ("recent", packed, 126, 0, "off"),
            ("natural_116", natural, 116, 0, "off"),
            ("paired_116", packed, 116, 0, "off"),
            ("single_lru", small, 256, 0, "off"),
            ("eight_lru", large, 32, 0, "off"),
        ]:
            retention = priors if key.startswith("reuse") else None
            if key == "recent":
                retention = [np.zeros_like(v) for v in priors]
            r, pred = run_policy(
                model,
                tok,
                tests,
                refs,
                files,
                links,
                keep,
                ahead,
                policy,
                reference,
                retention,
            )
            if key == "recent":
                r["retention"] = "recent"
            if reference is None:
                reference = pred
                report["sparse_ids"] = [out[0] for out in pred]
            report["runs"][key] = r
            print(
                key,
                r["tokens"],
                r["matches"],
                r["matches_sparse_logits"],
                r["total_bytes"],
                r["demand_bytes"],
                r["seconds"],
                flush=True,
            )
    del model, tok
    if args.control:
        report["control"] = density_control(args.control, tests)
        print("Control", report["control"], flush=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--workshop", type=Path, help="Trusted NeuronWorkshop source folder"
    )
    parser.add_argument("--control", type=Path, help="Local FLAN-T5-base directory")
    parser.add_argument(
        "--export", type=Path, help="Create a new local split model for the cold test"
    )
    main(parser.parse_args())
