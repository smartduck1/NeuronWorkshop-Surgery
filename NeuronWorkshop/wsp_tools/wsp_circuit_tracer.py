"""Trace the first distinguishing token and test hidden-state transfers in PyTorch.

Use logit_lens for a projection of intermediate states and causal_patch_scan for
actual interventions. All input IDs refer to the same tokenizer. For models with
unusual layouts specify the layers, norm and head in a backbone map.
"""

from __future__ import annotations
from contextlib import contextmanager
import torch
import torch.nn as nn
from workshop_core.common import as_int, require
from workshop_core.causal import scan, torch_probe


def locate_backbone(model: nn.Module, *, layers=None, norm="auto", head=None):
    """Resolve the ordered blocks, optional norm and output head. Accept objects or dotted paths."""

    def get(q):
        if type(q) is str:
            try:
                return model.get_submodule(q)
            except AttributeError as err:
                raise ValueError("Unknown module " + q) from err
        return q

    def find(*paths):
        for path in paths:
            try:
                return model.get_submodule(path)
            except AttributeError:
                pass

    if layers is None:
        layers = find(
            "model.language_model.layers",
            "language_model.model.layers",
            "language_model.layers",
            "model.decoder.layers",
            "model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "transformer.blocks",
            "transformer.block",
            "backbone.layers",
            "decoder.layers",
            "layers",
        )
    if layers is None:
        candidates = [
            m
            for k, m in model.named_modules()
            if isinstance(m, nn.ModuleList)
            and len(m)
            and not any(
                tag in k.lower() for tag in ("vis", "encoder", "audio", "expert")
            )
        ]
        require(
            len(candidates) == 1,
            "Ambiguous or missing blocks. Supply an ordered layers list.",
        )
        layers = candidates[0]
    if type(layers) in (list, tuple):
        layers = [get(x) for x in layers]
    else:
        layers = get(layers)
    require(
        isinstance(layers, (list, tuple, nn.Sequential, nn.ModuleList))
        and len(layers) > 0
        and len(set(layers)) == len(layers)
        and all(isinstance(m, nn.Module) for m in layers),
        "Select individual distinct transformer blocks",
    )
    if norm == "auto":
        norm = find(
            "model.language_model.norm",
            "language_model.model.norm",
            "language_model.norm",
            "model.decoder.final_layer_norm",
            "model.norm",
            "transformer.ln_f",
            "gpt_neox.final_layer_norm",
            "transformer.norm_f",
            "decoder.final_layer_norm",
            "norm",
        )
    else:
        norm = get(norm)
    if head is None:
        head = getattr(model, "get_output_embeddings", lambda: None)()
        if head is None:
            head = find(
                "lm_head",
                "language_model.lm_head",
                "embed_out",
                "output",
                "output_projection",
            )
    else:
        head = get(head)
    known = set(model.modules())
    require(
        head in known and set(layers) <= known and (norm is None or norm in known),
        "Select layers, norm and output head from this model",
    )
    return layers, norm, head


def _tokens(tokenizer, text):
    if type(text) is int:
        text = [text]
    if type(text) is str:
        text = tokenizer.encode(text, add_special_tokens=False)
    require(
        isinstance(text, (list, tuple)) and text,
        "Supply a nonempty continuation or exact token IDs",
    )
    return [as_int(i, "token ID") for i in text]


def token_fork(tokenizer, prompt, good_str, bad_str, *, separate=False):
    """Append common continuation IDs and return the first differing pair. Reject unstable boundaries."""
    enc = tokenizer(prompt, return_tensors="pt")
    tensor = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
    require(
        tensor.ndim == 2 and tensor.shape[0] == 1 and tensor.shape[1] > 0,
        "Supply one nonempty unpadded prompt",
    )
    ids = tensor[0].tolist()

    def suffix(choice):
        if separate or type(choice) is not str:
            return _tokens(tokenizer, choice)
        raw = tokenizer.encode(prompt, add_special_tokens=False)
        seq = tokenizer.encode(prompt + choice, add_special_tokens=False)
        require(
            raw
            and list(seq[: len(raw)]) == list(raw)
            and ids[-len(raw) :] == list(raw),
            "Prompt boundary retokenizes. Supply exact continuation token IDs or separate=True.",
        )
        return _tokens(tokenizer, list(seq[len(raw) :]))

    good, bad = suffix(good_str), suffix(bad_str)
    cut = next((i for i, (a, b) in enumerate(zip(good, bad)) if a != b), None)
    require(
        cut is not None,
        "No differing token. Include the end token for a prefix choice.",
    )
    return dict(
        prompt_ids=ids + good[:cut],
        prefix=good[:cut],
        good=good[cut],
        bad=bad[cut],
        offset=cut,
    )


def _device(m, fallback="cpu"):
    for p in m.parameters():
        if p.device.type != "meta":
            return p.device
    return fallback


def _probe(model, backbone, fork, positions="last"):
    if positions == "last":
        cut = -1
    elif positions == "all":
        cut = slice(None)
    else:
        require(
            type(positions) in (list, tuple)
            and positions
            and len(set(positions)) == len(positions)
            and all(
                type(i) is int and 0 <= i < len(fork["prompt_ids"]) for i in positions
            ),
            "Select last, all or distinct zero-based token positions",
        )
        cut = list(positions)
    layers, norm, head = locate_backbone(model, **(backbone or {}))
    source = getattr(model, "get_input_embeddings", lambda: None)()
    device = _device(source or model, _device(model))
    ids = torch.tensor([fork["prompt_ids"]], device=device, dtype=torch.long)

    def margin(result):
        output = (
            result.logits
            if hasattr(result, "logits")
            else result["logits"]
            if isinstance(result, dict)
            else result
        )
        if isinstance(output, tuple):
            output = output[0]
        require(
            isinstance(output, torch.Tensor)
            and output.ndim == 3
            and output.shape[0] == 1
            and max(fork["good"], fork["bad"]) < output.shape[2],
            "Expected [1,time,vocab] and valid IDs",
        )
        logits = output[0, -1].float()
        return logits[fork["good"]] - logits[fork["bad"]]

    return (
        torch_probe(
            model,
            {str(i): v for i, v in enumerate(layers)},
            lambda m: m(input_ids=ids),
            margin,
            index=(slice(None), cut, slice(None)),
        ),
        norm,
        head,
    )


@contextmanager
def _evaluation(model):
    flags = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        yield
    finally:
        for m, f in flags:
            m.training = f


@torch.no_grad()
def logit_lens(
    model,
    tokenizer,
    prompt,
    good_str,
    bad_str,
    verbose=True,
    *,
    backbone=None,
    separate=False,
):
    """Project the state before the first divergent token, through each selected block."""
    fork = token_fork(tokenizer, prompt, good_str, bad_str, separate=separate)
    run, norm, head = _probe(model, backbone, fork)
    actual, states = run({})
    rows = []
    g, b = fork["good"], fork["bad"]
    with _evaluation(model):
        for i, value in states.items():
            if norm is not None:
                value = norm(value.to(_device(norm, value.device)))
            logits = head(value.to(_device(head, value.device)))[0].float()
            require(
                logits.ndim == 1 and torch.isfinite(logits).all().item(),
                "Invalid layer projection",
            )
            probs = logits.softmax(dim=-1)
            token = tokenizer.decode([logits.argmax().item()]).replace("\n", "\\n")
            margin = (logits[g] - logits[b]).item()
            row = dict(
                layer=int(i),
                margin=round(margin, 3),
                p_good=round(probs[g].item(), 5),
                p_bad=round(probs[b].item(), 5),
                top1_tok=token,
                actual_margin=actual,
                offset=fork["offset"],
                good_id=g,
                bad_id=b,
            )
            rows.append(row)
            if verbose:
                print(f"Layer {i}  margin {margin:+.4f}  highest {token!r}")
    return rows


@torch.no_grad()
def causal_patch_scan(
    model,
    tokenizer,
    clean_prompt,
    corrupt_prompt,
    good_str,
    bad_str,
    verbose=True,
    *,
    comparison=None,
    backbone=None,
    comparison_backbone=None,
    positions="last",
    separate=False,
    **settings,
):
    """Intervene at the last token, a list of token indices or all positions at a layer.

    The continuation must fork at the same token pair and shared prefix on both
    prompts. A null restoration means the reference gap is too small for a ratio.
    """
    a = token_fork(tokenizer, clean_prompt, good_str, bad_str, separate=separate)
    b = token_fork(tokenizer, corrupt_prompt, good_str, bad_str, separate=separate)
    require(
        all(a[k] == b[k] for k in ("prefix", "good", "bad")), "Mismatched token fork"
    )
    if positions != "last":
        require(
            len(a["prompt_ids"]) == len(b["prompt_ids"]),
            "Align the two token sequences before patching by position",
        )
    clean = _probe(model, backbone, a, positions)[0]
    trial = _probe(
        model if comparison is None else comparison,
        backbone if comparison_backbone is None else comparison_backbone,
        b,
        positions,
    )[0]
    report = scan(clean, trial, **settings)
    rows = [
        dict(layer=int(r["name"]), patched_margin=r["patched"], **r)
        for r in report["effects"]
        if r["name"] in report["observations"]
    ]
    ranking = sorted(rows, key=lambda r: abs(r["effect"]), reverse=True)
    if verbose:
        print(f"Reference {report['reference']:+.4f}  trial {report['trial']:+.4f}")
        for r in ranking[:5]:
            print(
                f"Layer {r['layer']}  effect {r['effect']:+.4f}  recovery {r['restoration']}"
            )
    return dict(
        clean_margin=report["reference"],
        corrupt_margin=report["trial"],
        top_layers=ranking[:5],
        per_layer=rows,
        offset=a["offset"],
        prefix=a["prefix"],
        good_id=a["good"],
        bad_id=a["bad"],
        positions=positions,
        controls=report,
    )


@torch.no_grad()
def find_culprit_columns(
    linear_mod, act_bad, act_good, target_dir, top_k=32, *, transpose=False
):
    """Rank signed contributions of input columns to the mean output difference along a direction."""
    w = linear_mod.weight.detach().double()
    require(type(transpose) is bool and w.ndim == 2, "Expected a projection matrix")
    if transpose:
        w = w.T
    d = target_dir.detach().to(w)
    require(
        d.shape == (w.shape[0],) and d.norm() > 0 and torch.isfinite(d).all(),
        "Invalid target direction",
    )

    def mean(x):
        require(
            x.ndim >= 2 and x.shape[-1] == w.shape[1] and x.numel() > 0,
            "Invalid input activations",
        )
        return x.detach().to(w).reshape(-1, w.shape[1]).mean(dim=0)

    blame = (mean(act_bad) - mean(act_good)) * (w.T @ (d / d.norm()))
    require(torch.isfinite(blame).all(), "Nonfinite contributions")
    k = min(as_int(top_k, "top_k", 1), w.shape[1])
    vals, idxs = torch.topk(blame.abs(), k)
    total = blame.abs().sum().item()
    return dict(
        top_k=k,
        in_dim=w.shape[1],
        top_indices=idxs.cpu().tolist(),
        top_scores=[round(blame[i].item(), 5) for i in idxs],
        top_k_blame_share=round(vals.sum().item() / total, 4) if total else 0.0,
        signed_sum=blame.sum().item(),
        total_magnitude=total,
    )
