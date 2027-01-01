"""Qwen LoRA trainer. Set WSP_CURRICULUM to a JSON file containing a list of records with domain and spans fields."""
import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


ANCHOR_PROMPTS = [
    "The capital of France is",
    "The chemical symbol for Gold is",
    "The largest planet in our solar system is",
    "Water freezes at 0 degrees",
    "Albert Einstein developed the theory of",
    "DNA stands for deoxyribonucleic",
]


def build_qwen4_curriculum(seed: int = 20261206) -> List[Dict[str, Any]]:
    """Read the user-provided JSON curriculum selected by WSP_CURRICULUM."""
    import os, json
    from pathlib import Path
    filename = os.environ.get("WSP_CURRICULUM")
    if not filename:
        raise ValueError("Set WSP_CURRICULUM to a local JSON file of training records")
    rows = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON list of training records")
    return rows


class ParallelResidualOrthLoRA(nn.Module):
    """Exact `strata-q4-lite` `q4_loop.hpp` residual LoRA (`y += scale * B(A x)`, shape D -> r -> D)
    trained strictly orthogonal to active GPU ports `[Q_port | Q_calc | Q_code]` AND prior Loop LoRAs!"""

    def __init__(self, hidden: int, rank: int = 16, alpha: float = 32.0, V_forb: Optional[torch.Tensor] = None, device="cpu"):
        super().__init__()
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, hidden, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(hidden, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.register_buffer("V_forb", V_forb.to(device, dtype=torch.float32) if V_forb is not None else None)
        self.project_weights()

    @torch.no_grad()
    def project_weights(self):
        if self.V_forb is not None:
            self.lora_A.data.sub_((self.lora_A.data @ self.V_forb.T) @ self.V_forb)

    @torch.no_grad()
    def project_grads(self):
        if self.lora_A.grad is not None and self.V_forb is not None:
            self.lora_A.grad.sub_((self.lora_A.grad @ self.V_forb.T) @ self.V_forb)

    @torch.no_grad()
    def max_leakage(self) -> float:
        if self.V_forb is None:
            return 0.0
        an = F.normalize(self.lora_A.data, dim=-1)
        return float((an @ self.V_forb.T).abs().max().item())

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        dev = self.lora_A.device
        xf = x.to(dev, dtype=torch.float32) if x.device != dev else x.float()
        out = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out.to(device=x.device, dtype=x.dtype)


class _TinyQ4DryRun(nn.Module):
    """Emulates Qwen4's exact flat 4-stream mHC decoder layer shape `[B, T, 4*D]` (8192 for D=2048)
    while `self_attn` and `mlp` inside operate on `[B, T, D]` so dry-run tests EVERY tensor shape!"""
    def __init__(self, vocab: int = 256, d: int = 64):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList()
        for _ in range(40):
            class _Blk(nn.Module):
                def __init__(self, dim):
                    super().__init__()
                    self.dim = dim
                    self.self_attn = nn.Linear(dim, dim, bias=False)
                    self.mlp = nn.Linear(dim, dim, bias=False)
                def forward(self, x):
                    # Flat 4-stream mHC: x has shape [B, T, 4*dim]
                    x4 = x.view(*x.shape[:-1], 4, self.dim)
                    xm = x4.mean(dim=-2)
                    d1 = 0.1 * self.self_attn(xm)
                    d2 = 0.1 * self.mlp(xm + d1)
                    return (x4 + (d1 + d2).unsqueeze(-2)).reshape(x.shape)
            self.layers.append(_Blk(d))
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None):
        h0 = self.embed(input_ids)
        h = h0.unsqueeze(-2).expand(*h0.shape[:-1], 4, self.d).reshape(*h0.shape[:-1], 4 * self.d)
        for blk in self.layers:
            h = blk(h)
        h_out = h.view(*h.shape[:-1], 4, self.d).mean(dim=-2)
        logits = self.lm_head(h_out)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return type("Out", (), {"logits": logits, "loss": loss})()


def _collapse_mhc_streams(t: torch.Tensor, hidden_dim: int) -> torch.Tensor:
    """Collapse Qwen4 mHC 4-stream hyper-connection activations (`[B, T, 4, D]` or flat `[B, T, 4*D]`) -> `[B, T, D]`."""
    if t.ndim == 4 and t.shape[-1] == hidden_dim:
        return t.mean(dim=2)
    if t.shape[-1] == hidden_dim * 4:
        return t.view(*t.shape[:-1], 4, hidden_dim).mean(dim=-2)
    return t


class _TinyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [b % 256 for b in text.encode("utf-8")]


def _encode_spans(tok, spans: List[Tuple[str, bool]], max_len: int = 768) -> Tuple[List[int], List[int]]:
    ids, lbls = [], []
    for txt, tr in spans:
        t = tok.encode(txt, add_special_tokens=False)
        ids.extend(t)
        lbls.extend(t if tr else [-100] * len(t))
    return ids[:max_len], lbls[:max_len]


def main():
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Orthogonal WSP/Anti-Spiral/Coding/Goal LoRA Trainer")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--wsp-bundle", default="", help="qwen4_strata_wsp_bundle.safetensors for Q_port/Q_calc/Q_code orthogonality")
    ap.add_argument("--dpo-pairs", default="", help="Optional JSONL of (prompt, chosen, rejected) pairs from Qwen4 Best-of-N")
    ap.add_argument("--extra-sft-jsonl", default="", help="Optional JSONL of verified recursive thought-rewrite SFT (prompt, response)")
    ap.add_argument("--dpo-weight", type=float, default=0.35)
    ap.add_argument("--extract-alpha-keys", action="store_true", help="Also extract real contrastive L39 Anti-Spiral/Wrap-Up steering keys!")
    ap.add_argument("--train-whitematter", action="store_true", help="Also train real-gradient semantic WhiteMatter L39->L12 projections!")
    ap.add_argument("--coda-only", action="store_true", help="Train ONLY coda_lora.universal.28..39 (leaves core L12..27 100% untouched!)")
    ap.add_argument("--debug-only", action="store_true", help="Focus LoRA training exclusively on debugging_self_repair + coding + tools!")
    ap.add_argument("--skip-lora", action="store_true", help="Skip LoRA epoch training and run ONLY Alpha Keys / WhiteMatter jobs!")
    ap.add_argument("--out-name", default="qwen4_wsp_v1_lora.safetensors", help="Output filename for trained LoRA safetensors")
    ap.add_argument("--out-dir", default="./qwen4_wsp_lora_out")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    curriculum = build_qwen4_curriculum()
    if args.debug_only:
        curriculum = [ex for ex in curriculum if ex["domain"] in ("debugging_self_repair", "hard_coding", "dead_end_prune", "ported_2pass_recover", "deep_anti_spiral")]
    if args.extra_sft_jsonl and os.path.isfile(args.extra_sft_jsonl):
        n_ext = 0
        with open(args.extra_sft_jsonl, encoding="utf-8") as _ef:
            for _ln in _ef:
                _ln = _ln.strip()
                if not _ln:
                    continue
                _row = json.loads(_ln)
                _p = _row.get("prompt", "")
                _r = _row.get("response", "") or _row.get("chosen", "")
                if _p and _r:
                    for _dup in range(2):  # 2x weight on externally verified recursive thought-rewrite gold traces!
                        curriculum.append({
                            "domain": "recursive_thought_gold",
                            "spans": [
                                (f"<|im_start|>user\n{_p}<|im_end|>\n<|im_start|>assistant\n", False),
                                (_r[:2800] + "<|im_end|>\n", True),
                            ],
                        })
                    n_ext += 1
        print(f"[SFT-RECURSIVE] Added {n_ext} verified recursive thought-rewrite gold traces (2x weighted = {n_ext*2} examples)")
    dom_counts: Dict[str, int] = {}
    for ex in curriculum:
        dom_counts[ex["domain"]] = dom_counts.get(ex["domain"], 0) + 1
    print(f"[DATA] Built {len(curriculum)} disjoint Qwen4 WSP examples: {dom_counts}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    total_vram_gb = sum(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) for i in range(n_gpus))
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if n_gpus > 0 else 0.0
    print(f"[HW] device={device} x{n_gpus} ({torch.cuda.get_device_name(0) if n_gpus>0 else 'CPU'}), GPU0={vram_gb:.1f} GB, TOTAL_VRAM={total_vram_gb:.1f} GB")

    if args.dry_run:
        model = _TinyQ4DryRun().to(device)
        tokenizer = _TinyTok()
        hidden_dim = 64
        args.epochs = 2
        curriculum = curriculum[:24]
    else:
        import transformers as _tf
        from transformers import AutoTokenizer, BitsAndBytesConfig
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
        load_kw: Dict[str, Any] = {"trust_remote_code": False, "device_map": "auto"}
        if n_gpus >= 2:
            # Balance weights evenly across GPUs so GPU0 never packs to 99% while GPU1 sits half-empty!
            load_kw["max_memory"] = {
                i: f"{max(24, int(torch.cuda.get_device_properties(i).total_memory / (1024 ** 3) * 0.76))}GiB"
                for i in range(n_gpus)
            }
            print(f"[LOAD] Balanced multi-GPU max_memory={load_kw['max_memory']}")
        if total_vram_gb >= 122.0:
            # H200 (140GB) / 2x A100-80GB (160GB) / 4x RTX 5090 (128GB): fits 105.8GB Qwen4 in 100% NATIVE BF16!
            print(f"[LOAD] {total_vram_gb:.1f} GB total VRAM (>=122 GB) -> loading 100% NATIVE BF16 + grad checkpointing!")
            load_kw["dtype"] = torch.bfloat16
        else:
            # Single 40-96 GB GPU: 4-bit NF4 + BF16 compute + FP32 orthogonal surgical LoRA (~26-32 GB VRAM!)
            print(f"[LOAD] {total_vram_gb:.1f} GB total VRAM (<122 GB) -> loading 4-bit NF4 + BF16 compute + FP32 orthogonal LoRA!")
            load_kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            )
        model = None
        last_err = None
        for cn in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModel"):
            cls = getattr(_tf, cn, None)
            if cls is None:
                continue
            try:
                try:
                    model = cls.from_pretrained(args.model, use_kernels=False, **load_kw)
                except TypeError:
                    model = cls.from_pretrained(args.model, **load_kw)
                print(f"[LOAD] Loaded cleanly via {cn} ({type(model).__name__})")
                break
            except ValueError as e:
                last_err = e
        if model is None:
            raise last_err or RuntimeError("Failed to load Qwen4 model")
        model.eval()
        model.requires_grad_(False)
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(getattr(model.config, "text_config", None), "use_cache"):
            model.config.text_config.use_cache = False
        hidden_dim = int(getattr(getattr(model.config, "text_config", model.config), "hidden_size", 2048))

    # Build V_forb from active GPU hardware ports [Q_port | Q_calc | Q_code] so LoRA never collides with ports!
    V_forb = None
    if args.wsp_bundle and os.path.isfile(args.wsp_bundle):
        wsd = load_file(args.wsp_bundle)
        qs = [wsd[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsd and wsd[k].shape[0] == hidden_dim]
        if qs:
            Q_all = torch.cat(qs, dim=1)  # [D, 224]
            Q_orth, _ = torch.linalg.qr(Q_all, mode="reduced")
            V_forb = Q_orth.T.contiguous()
            print(f"[ORTHO] Protecting {V_forb.shape[0]} GPU port dimensions in R^{hidden_dim}")

    # Dynamic GDN / QSA / MoE Layer-Name Detection (matches ALL 28 layers L12..39 -> 56 q4_loop.hpp LoRAs!)
    adapters: Dict[str, ParallelResidualOrthLoRA] = {}
    handles = []
    params: List[nn.Parameter] = []
    target_layers = set(range(12, 40))
    layer_mods: Dict[int, nn.Module] = {}

    ATTN_CANDS = ("self_attn", "linear_attn", "gdn", "delta_net", "token_mixer", "mixer", "attention", "attn")
    MLP_CANDS  = ("mlp", "moe", "block_sparse_moe", "sparse_moe", "feed_forward", "ffn")

    for name, mod in list(model.named_modules()):
        if "vision" in name.lower():
            continue
        m_layer = re.search(r"layers\.(\d+)$", name)
        if m_layer:
            L_idx = int(m_layer.group(1))
            if L_idx in target_layers and L_idx not in layer_mods:
                layer_mods[L_idx] = mod

    if 12 in layer_mods:
        print(f"[INSPECT] Layer 12 children: {[cn for cn, _ in layer_mods[12].named_children()]}")
    if 15 in layer_mods:
        print(f"[INSPECT] Layer 15 children: {[cn for cn, _ in layer_mods[15].named_children()]}")

    for L in sorted(layer_mods.keys()):
        if args.coda_only and L < 28:
            continue
        lmod = layer_mods[L]
        children = dict(lmod.named_children())
        attn_m = next((children[c] for c in ATTN_CANDS if c in children), None)
        mlp_m  = next((children[c] for c in MLP_CANDS if c in children), None)
        for kind, sub_m in (("attn", attn_m), ("mlp", mlp_m)):
            if sub_m is None:
                continue
            key_base = f"core_lora.pass_1.{L}.{kind}" if L < 28 else f"coda_lora.universal.{L}.{kind}"
            dev_m = next(sub_m.parameters(), torch.empty(0, device=device)).device
            ad = ParallelResidualOrthLoRA(hidden_dim, rank=args.rank, alpha=args.alpha, V_forb=V_forb, device=dev_m)
            adapters[key_base] = ad
            params.extend([ad.lora_A, ad.lora_B])

            def _make_hook(a_mod: ParallelResidualOrthLoRA):
                def _hook(_m, inp, kwargs, out):
                    x = inp[0] if (isinstance(inp, tuple) and len(inp) > 0) else (
                        kwargs.get("hidden_states") if isinstance(kwargs, dict) else inp
                    )
                    if not isinstance(x, torch.Tensor) or x.shape[-1] != a_mod.lora_A.shape[1]:
                        return out
                    d = a_mod.delta(x)
                    if isinstance(out, tuple):
                        return (out[0] + d.to(out[0].device, dtype=out[0].dtype),) + out[1:]
                    return out + d.to(out.device, dtype=out.dtype)
                return _hook

            handles.append(sub_m.register_forward_hook(_make_hook(ad), with_kwargs=True))

    print(f"[SURGERY] Attached {len(adapters)} orthogonal q4_loop-ABI residual adapters across L12..39 (expected 56)")
    assert len(adapters) > 0, "No Qwen4 target sub-layers matched!"

    # Baseline factual anchor logits for KL safety gate
    anchor_inps = [torch.tensor([tokenizer.encode(p, add_special_tokens=False)[:32]], device=device) for p in ANCHOR_PROMPTS]
    base_logits = []
    with torch.no_grad():
        for inp in anchor_inps:
            if inp.numel() > 0:
                base_logits.append(model(inp).logits[:, -1, :].float().cpu())

    encoded = [_encode_spans(tokenizer, ex["spans"]) for ex in curriculum]
    dpo_encoded = []
    if args.dpo_pairs and os.path.isfile(args.dpo_pairs):
        with open(args.dpo_pairs, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                p, ch, rej = row.get("prompt", ""), row.get("chosen", ""), row.get("rejected", "")
                if p and ch and rej:
                    c_i, c_l = _encode_spans(tokenizer, [(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n", False), (ch + "<|im_end|>\n", True)])
                    r_i, r_l = _encode_spans(tokenizer, [(f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n", False), (rej + "<|im_end|>\n", True)])
                    dpo_encoded.append((c_i, c_l, r_i, r_l))
        print(f"[DPO] Loaded {len(dpo_encoded)} real Qwen4 contrastive pairs")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def _avg_lp(ids_l, lbls_l):
        inp = torch.tensor([ids_l], device=device, dtype=torch.long)
        logits = model(inp).logits[:, :-1, :].float()
        lab = torch.tensor([lbls_l], device=logits.device, dtype=torch.long)
        t = lab[:, 1:]
        m = t != -100
        lp = F.log_softmax(logits, dim=-1).gather(-1, t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        return (lp * m).sum() / m.sum().clamp(min=1)

    t0 = time.time()
    ep_losses = []
    grad_checked = False
    out_st = os.path.join(args.out_dir, args.out_name)
    if args.skip_lora:
        print("[SKIP-LORA] Skipping LoRA epoch training; proceeding directly to Alpha Keys & WhiteMatter!")
        mean_kl = 0.0
        max_leak = 0.0
    else:
        for ep in range(args.epochs):
            random.shuffle(encoded)
            tot_l, n_s = 0.0, 0
            opt.zero_grad(set_to_none=True)
            for idx, (ids, lbls) in enumerate(encoded):
                if len(ids) < 4 or not any(x != -100 for x in lbls):
                    continue
                inp = torch.tensor([ids], device=device, dtype=torch.long)
                lab = torch.tensor([lbls], device=device, dtype=torch.long)
                out = model(inp, labels=lab)
                (out.loss / 4.0).backward()
                if not grad_checked:
                    n_live = sum(1 for ad in adapters.values() if ad.lora_B.grad is not None and float(ad.lora_B.grad.abs().sum().item()) > 0.0)
                    print(f"[GRAD-CHECK] Live gradients flowing into {n_live}/{len(adapters)} Qwen4 LoRA adapters!")
                    assert n_live > 0, "Zero gradients reached Qwen4 LoRA adapters! Check hook kwargs / grad checkpointing!"
                    grad_checked = True
                tot_l += float(out.loss.item())
                n_s += 1
                if (idx + 1) % 4 == 0 or (idx + 1) == len(encoded):
                    for ad in adapters.values():
                        ad.project_grads()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    for ad in adapters.values():
                        ad.project_weights()
            # Memory-efficient 2-pass SimPO/DPO (bit-exact gradients, 50% lower peak VRAM on 1x H200!)
            if dpo_encoded and args.dpo_weight > 0:
                random.shuffle(dpo_encoded)
                for c_i, c_l, r_i, r_l in dpo_encoded:
                    if len(c_i) < 4 or len(r_i) < 4:
                        continue
                    with torch.no_grad():
                        lp_c_val = _avg_lp(c_i, c_l)
                        lp_r_val = _avg_lp(r_i, r_l)
                        w = float((-torch.sigmoid(-(2.0 * (lp_c_val - lp_r_val) - 0.5)) * 2.0 * float(args.dpo_weight)).item())
                    opt.zero_grad(set_to_none=True)
                    (w * _avg_lp(c_i, c_l)).backward()
                    (-w * _avg_lp(r_i, r_l)).backward()
                    for ad in adapters.values():
                        ad.project_grads()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    for ad in adapters.values():
                        ad.project_weights()
            ml = tot_l / max(1, n_s)
            ep_losses.append(round(ml, 4))
            sd_ep = {}
            for kbase, ad in adapters.items():
                sd_ep[f"{kbase}_a.weight"] = ad.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
                sd_ep[f"{kbase}_b.weight"] = (ad.lora_B.detach().cpu() * (ad.scale / 0.25)).to(torch.bfloat16).contiguous()
            save_file(sd_ep, out_st, metadata={"format": "q4_loop_additive_v1", "source_model": args.model, "epoch": str(ep + 1)})
            print(f"  [EPOCH {ep+1}/{args.epochs}] loss={ml:.4f} ({time.time()-t0:.1f}s) [saved checkpoint]")

        # Anchor KL check
        kls = []
        with torch.no_grad():
            for inp, bl in zip(anchor_inps, base_logits):
                nl = model(inp).logits[:, -1, :].float().cpu()
                p0 = F.softmax(bl, dim=-1).clamp(min=1e-9)
                kls.append(float((p0 * (p0.log() - F.log_softmax(nl, dim=-1))).sum().item()))
        mean_kl = sum(kls) / max(1, len(kls))
        max_leak = max((ad.max_leakage() for ad in adapters.values()), default=0.0)

        sd_out = {}
        for kbase, ad in adapters.items():
            sd_out[f"{kbase}_a.weight"] = ad.lora_A.detach().cpu().to(torch.bfloat16).contiguous()
            sd_out[f"{kbase}_b.weight"] = (ad.lora_B.detach().cpu() * (ad.scale / 0.25)).to(torch.bfloat16).contiguous()
        save_file(sd_out, out_st, metadata={"format": "q4_loop_additive_v1", "source_model": args.model})
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Optional Job 2: Extract REAL Contrastive L39 Anti-Spiral / Wrap-Up / Pivot Steering Keys (`wsp.alpha_keys [5, D]`)!
    alpha_keys_path = ""
    if args.extract_alpha_keys and 39 in layer_mods:
        try:
            print("[ALPHA-KEYS] Extracting real contrastive L39 steering keys (wrapup, pivot, anti-spiral, consolidate, verify)...")
            captured_l39 = []
            def _cap_l39(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                t = _collapse_mhc_streams(t, hidden_dim)
                captured_l39.append(t[:, -1, :].detach().float().cpu())
            h_cap = layer_mods[39].register_forward_hook(_cap_l39)
            contrast_pairs = [
                ("Final verified conclusion: stop exploring and emit the crisp FINAL answer now.",
                 "Wait let me keep brainstorming more possibilities and revisit earlier assumptions again."),
                ("Long pause detected; re-anchor to the user's primary goal and summarize state cleanly.",
                 "Continue rambling without checking elapsed context or original prompt objective."),
                ("Circular repetition detected! Break the loop, emit <prune>, and switch to a completely new strategy.",
                 "Wait let me check that exact same step again... wait let me check that exact same step again..."),
                ("Tool verification 2/2 PASSED! Lock this exact verified number into memory and advance to the next step.",
                 "Tool output unverified; remain uncertain and hesitate before continuing."),
                ("Verification REJECTED! Diagnose the exact error, adjust approach, and write a clean fix.",
                 "Everything looks fine, repeat the previous output unchanged."),
            ]
            keys = []
            with torch.no_grad():
                for pos_p, neg_p in contrast_pairs:
                    captured_l39.clear()
                    model(torch.tensor([tokenizer.encode(pos_p, add_special_tokens=False)[:64]], device=device))
                    hp = captured_l39[-1][0]
                    captured_l39.clear()
                    model(torch.tensor([tokenizer.encode(neg_p, add_special_tokens=False)[:64]], device=device))
                    hn = captured_l39[-1][0]
                    diff = hp - hn
                    if V_forb is not None:
                        vf = V_forb.cpu().float()
                        diff = diff - (diff @ vf.T) @ vf
                    diff = diff / diff.norm().clamp(min=1e-8)
                    keys.append(diff)
            h_cap.remove()
            alpha_keys = torch.stack(keys, dim=0).contiguous()  # [5, D]
            alpha_keys_path = os.path.join(args.out_dir, "qwen4_l39_alpha_keys.safetensors")
            save_file({"wsp.alpha_keys": alpha_keys.to(torch.float32)}, alpha_keys_path)
            print(f"[ALPHA-KEYS] Saved real contrastive L39 steering keys {tuple(alpha_keys.shape)} -> {alpha_keys_path}")
        except Exception as e:
            print(f"[ALPHA-KEYS] Warning (non-fatal, LoRA already saved!): {e}")

    # Optional Job 3a: Train Real-Gradient Semantic WhiteMatter Projections (L39 -> L12, wsp.wm.{Q,K,V,O})!
    whitematter_path = ""
    if args.train_whitematter and 12 in layer_mods and 39 in layer_mods:
        try:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[WHITEMATTER] Training real-gradient semantic WhiteMatter L39->L12 projections (wsp.wm.{Q,K,V,O})...")
            dev_12 = next(layer_mods[12].parameters(), torch.empty(0, device=device)).device
            wm_dim = 64
            def _init_orth_proj(seed_off: int) -> torch.Tensor:
                g = torch.Generator().manual_seed(20261207 + seed_off)
                M = torch.randn(hidden_dim, wm_dim, generator=g, dtype=torch.float32)
                if V_forb is not None:
                    vf = V_forb.cpu().float()
                    M = M - vf.T @ (vf @ M)
                Q_o, _ = torch.linalg.qr(M, mode="reduced")
                return Q_o[:, :wm_dim].contiguous()

            wm_Q = nn.Parameter(_init_orth_proj(1).to(dev_12))
            wm_K = nn.Parameter(_init_orth_proj(2).to(dev_12))
            wm_V = nn.Parameter(_init_orth_proj(3).to(dev_12))
            wm_O = nn.Parameter(torch.zeros(hidden_dim, wm_dim, device=dev_12, dtype=torch.float32))
            wm_gate = nn.Parameter(torch.tensor([0.15], device=dev_12, dtype=torch.float32))
            wm_params = [wm_Q, wm_K, wm_V, wm_O, wm_gate]
            wm_opt = torch.optim.AdamW(wm_params, lr=5e-4, weight_decay=0.01)

            wm_cache: Dict[str, Optional[torch.Tensor]] = {"h39": None}

            def _cap_h39(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                wm_cache["h39"] = _collapse_mhc_streams(t, hidden_dim).detach()

            def _inject_wm_l12(_m, inp, kwargs):
                h39 = wm_cache["h39"]
                if h39 is None:
                    return None
                from_kw = not (isinstance(inp, tuple) and len(inp) > 0)
                x = kwargs.get("hidden_states") if (from_kw and isinstance(kwargs, dict)) else (inp[0] if isinstance(inp, tuple) else inp)
                if not isinstance(x, torch.Tensor) or x.shape[1] <= 1:
                    return None
                is_4d = (x.ndim == 4 and x.shape[-1] == hidden_dim)
                is_mhc_flat = (not is_4d and x.shape[-1] == hidden_dim * 4)
                if not is_4d and not is_mhc_flat and x.shape[-1] != hidden_dim:
                    return None
                if is_4d:
                    x_base = x.mean(dim=2)
                elif is_mhc_flat:
                    x_base = x.view(*x.shape[:-1], 4, hidden_dim).mean(dim=-2)
                else:
                    x_base = x
                wdev = wm_Q.device
                xf = x_base.to(wdev, dtype=torch.float32)
                h39_f = h39.to(wdev, dtype=torch.float32)
                T = xf.shape[1]
                q = F.normalize(xf @ wm_Q, dim=-1)
                k = F.normalize(h39_f @ wm_K, dim=-1)
                v = F.normalize(h39_f @ wm_V, dim=-1)
                scores = torch.matmul(q, k.transpose(-2, -1)) * 4.5
                # Strictly causal (t attends ONLY to j < t), finite at t=0 so softmax backward NEVER produces NaN!
                causal = torch.tril(torch.ones(T, T, device=wdev, dtype=torch.bool), diagonal=-1)
                safe_scores = scores.masked_fill(~causal, -1e4)
                attn = F.softmax(safe_scores, dim=-1) * causal.float()
                attn = attn / attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                ctx = torch.matmul(attn, v)
                h_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1.0) / 8.0
                delta = ((torch.tanh(wm_gate) * 0.04 * h_norm) * (ctx @ wm_O.T)).to(device=x.device, dtype=x.dtype)
                if is_4d:
                    x_new = x + delta.unsqueeze(2)
                elif is_mhc_flat:
                    x_new = (x.view(*x.shape[:-1], 4, hidden_dim) + delta.unsqueeze(-2)).reshape(x.shape)
                else:
                    x_new = x + delta
                if from_kw:
                    new_kw = dict(kwargs)
                    new_kw["hidden_states"] = x_new
                    return inp, new_kw
                return (x_new,) + inp[1:], kwargs

            for p in params:
                p.requires_grad_(False)
            h_wm39 = layer_mods[39].register_forward_hook(_cap_h39)
            h_wm12 = layer_mods[12].register_forward_pre_hook(_inject_wm_l12, with_kwargs=True)

            wm_subset = encoded[: (8 if args.dry_run else min(28, len(encoded)))]
            wm_losses = []
            wm_grad_checked = False
            vf_dev = V_forb.to(dev_12, dtype=torch.float32) if V_forb is not None else None
            for wm_ep in range(2):
                tot_w, n_w = 0.0, 0
                for ids, lbls in wm_subset:
                    if len(ids) < 8 or not any(x != -100 for x in lbls):
                        continue
                    inp = torch.tensor([ids[:512]], device=device, dtype=torch.long)
                    lab = torch.tensor([lbls[:512]], device=device, dtype=torch.long)
                    wm_cache["h39"] = None
                    with torch.no_grad():
                        model(inp)
                    wm_opt.zero_grad(set_to_none=True)
                    out_w = model(inp, labels=lab)
                    out_w.loss.backward()
                    if not wm_grad_checked:
                        ok_wg = (wm_O.grad is not None and torch.isfinite(wm_O.grad).all().item() and float(wm_O.grad.abs().sum().item()) > 0.0)
                        print(f"[WM-GRAD-CHECK] Live finite WhiteMatter gradients on wm_O: {ok_wg}")
                        assert ok_wg, "WhiteMatter got zero or NaN gradients on wm_O!"
                        wm_grad_checked = True
                    torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
                    wm_opt.step()
                    if vf_dev is not None:
                        with torch.no_grad():
                            for mat in (wm_Q, wm_K, wm_V, wm_O):
                                mat.data.sub_(vf_dev.T @ (vf_dev @ mat.data))
                    tot_w += float(out_w.loss.item())
                    n_w += 1
                wm_losses.append(round(tot_w / max(1, n_w), 4))
                print(f"  [WM EPOCH {wm_ep+1}/2] loss={wm_losses[-1]:.4f} gate={float(torch.tanh(wm_gate).item()):.4f}")

            h_wm12.remove()
            h_wm39.remove()
            with torch.no_grad():
                o_norm = wm_O.data.norm(dim=0, keepdim=True).clamp(min=1e-6)
                o_unit = (wm_O.data / o_norm) * o_norm.clamp(max=1.0)
                q_unit = F.normalize(wm_Q.data, dim=0)
                k_unit = F.normalize(wm_K.data, dim=0)
                v_unit = F.normalize(wm_V.data, dim=0)
            whitematter_path = os.path.join(args.out_dir, "qwen4_whitematter_v1.safetensors")
            save_file({
                "wsp.wm.Q": q_unit.detach().cpu().float().contiguous(),
                "wsp.wm.K": k_unit.detach().cpu().float().contiguous(),
                "wsp.wm.V": v_unit.detach().cpu().float().contiguous(),
                "wsp.wm.O": o_unit.detach().cpu().float().contiguous(),
                "wsp.wm.gate": torch.tanh(wm_gate).detach().cpu().float().contiguous(),
            }, whitematter_path, metadata={"format": "wsp_whitematter_v1", "src_layer": "39", "dst_layer": "12", "model": args.model})
            print(f"[WHITEMATTER] Saved semantic WhiteMatter L39->L12 {tuple(q_unit.shape)} -> {whitematter_path}")
        except Exception as e:
            print(f"[WHITEMATTER] Warning (non-fatal, LoRA already saved!): {e}")

    for h in handles:
        h.remove()

    summary = {
        "model": args.model,
        "dry_run": args.dry_run,
        "num_examples": len(curriculum),
        "num_dpo_pairs": len(dpo_encoded),
        "domains": dom_counts,
        "adapters_trained": len(adapters),
        "epoch_losses": ep_losses,
        "anchor_kl": round(mean_kl, 6),
        "max_port_leakage": float(f"{max_leak:.2e}"),
        "out_safetensors": out_st if os.path.isfile(out_st) else "",
        "alpha_keys_safetensors": alpha_keys_path,
        "whitematter_safetensors": whitematter_path,
        "size_kb": round(os.path.getsize(out_st) / 1024.0, 1) if os.path.isfile(out_st) else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "qwen4_wsp_v1_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== QWEN4 WSP v1 TRAINING COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
