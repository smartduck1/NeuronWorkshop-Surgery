#!/usr/bin/env python3
"""WhiteMatter Cross-Layer KV-Source Mixing & Top-Down Feedback Adapter (`wsp_whitematter_train.py`)
Implements the core mechanism of WhiteMatter (Zhang & Ren, arXiv:2608.18486, Cy-47/White-Matter)
as a zero-drift, identity-initialized surgical adapter for BOTH `Inkling-2-Mini` and `Qwen4-35B-A3B`:

  - At step 0, router logits initialize to `identity` (`M[l, l] = 1`, `M[l, j!=l] = 0`) so output is
    bit-exact identical to the frozen pretrained backbone (zero initial perplexity spike!).
  - During training (strictly causal cyclic iteration across token chunks!), shallow & mid layers
    learn dynamic top-down cross-layer KV mixing weights `M[l, j]` (`j = 0..L`, including the deepest
    coda output `j = L`!) so lower layers can read past tokens' deep semantic representations.
  - Also exports an orthogonal 64-D `wsp.Q_wm` + `wsp.wm_gate` projection tensor directly consumable
    by our native CUDA WhiteMatter Top-Down Ring Buffer in `strata-q4-lite.exe` and `strata-inkling.exe`!
"""
import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


class WhiteMatterKVSourceMixer(nn.Module):
    """Identity-initialized dynamic cross-layer KV source mixer (arXiv:2608.18486).
    For each target layer `l` in 0..L-1, mixes hidden states from ALL L+1 depths (including
    top coda output `j=L`) using a content-dependent dynamic router whose bias starts at identity."""

    def __init__(self, num_layers: int, hidden_size: int, top_down_rank: int = 32, peak_logit: float = 4.0):
        super().__init__()
        self.num_layers = num_layers
        self.num_sources = num_layers + 1  # L layer inputs + 1 deepest coda output (include_top_output=True)
        self.hidden_size = hidden_size
        # Static identity prior + dynamic low-rank router (tiny parameter footprint, zero step-0 drift!)
        init_bias = torch.zeros(num_layers, self.num_sources)
        for l in range(num_layers):
            init_bias[l, l] = peak_logit
        self.router_bias = nn.Parameter(init_bias)
        self.router_down = nn.Linear(hidden_size, top_down_rank, bias=False)
        self.router_up = nn.Linear(top_down_rank, num_layers * self.num_sources, bias=False)
        nn.init.zeros_(self.router_up.weight)

        # Residual top-down value gate per layer (starts >0 while o_proj=0 -> strictly zero step-0 drift + live step-1 grads!)
        self.top_down_gate = nn.Parameter(torch.full((num_layers,), 0.25))
        self.k_proj = nn.Linear(hidden_size, 64, bias=False)
        self.v_proj = nn.Linear(hidden_size, 64, bias=False)
        self.q_proj = nn.Linear(hidden_size, 64, bias=False)
        self.o_proj = nn.Linear(64, hidden_size, bias=False)
        nn.init.zeros_(self.o_proj.weight)

    def mix_weights(self, h_anchor: torch.Tensor) -> torch.Tensor:
        """h_anchor: [B, T, D] -> normalized cross-layer mixing weights [B, T, L, L+1]."""
        B, T, _ = h_anchor.shape
        dyn = self.router_up(F.silu(self.router_down(h_anchor))).view(B, T, self.num_layers, self.num_sources)
        logits = dyn + self.router_bias.view(1, 1, self.num_layers, self.num_sources)
        return F.softmax(logits, dim=-1)

    def strict_causal_top_down(self, h_layer: torch.Tensor, h_all_depths: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Strict-causal cross-layer attention: token t at layer `layer_idx` reads ONLY past tokens
        0..t-1 from the dynamically mixed all-depth stack `h_all_depths` [B, T, L+1, D] (including deeper layers j > l!)."""
        B, T, D = h_layer.shape
        if T <= 1:
            return h_layer
        w = self.mix_weights(h_layer)[:, :, layer_idx, :]  # [B, T, L+1]
        # Weighted cross-layer source representation at every past position
        src = torch.einsum("bts,btsd->btd", w, h_all_depths)  # [B, T, D]

        q = self.q_proj(h_layer)  # [B, T, 64]
        k = self.k_proj(src)      # [B, T, 64]
        v = self.v_proj(src)      # [B, T, 64]

        # Strict causal mask: token t attends ONLY to j < t (so deeper layers of past tokens are 100% causal!)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(64.0)
        mask = torch.triu(torch.ones(T, T, device=h_layer.device, dtype=torch.bool), diagonal=0)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)  # token 0 has no strictly earlier tokens -> 0 output (use_dummy_token=False!)
        ctx = torch.matmul(attn, v)
        gate = torch.tanh(self.top_down_gate[layer_idx])
        return h_layer + gate * self.o_proj(ctx)


class _TinyWhiteMatterDryRun(nn.Module):
    """Synthetic 6-layer Transformer with cyclic-pass WhiteMatter top-down cross-layer wiring."""

    def __init__(self, vocab: int = 256, d: int = 128, n_layers: int = 6):
        super().__init__()
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(n_layers)])
        for p in self.parameters():
            p.requires_grad_(False)
        self.wm = WhiteMatterKVSourceMixer(n_layers, d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, labels: Optional[torch.Tensor] = None, cyclic_passes: int = 2):
        h0 = self.embed(input_ids)
        B, T, D = h0.shape
        # Initialize depth stack [B, T, L+1, D] via Pass 0 (standard forward)
        depths = [h0]
        h = h0
        for blk in self.blocks:
            h = h + 0.1 * blk(h)
            depths.append(h)
        h_stack = torch.stack(depths, dim=2)  # [B, T, L+1, D]

        # Cyclic WhiteMatter passes: shallow layers now read deep coda states from strictly earlier tokens!
        for _ in range(cyclic_passes):
            new_depths = [h0]
            h = h0
            for l, blk in enumerate(self.blocks):
                h_fb = self.wm.strict_causal_top_down(h, h_stack, l)
                h = h_fb + 0.1 * blk(h_fb)
                new_depths.append(h)
            h_stack = torch.stack(new_depths, dim=2)

        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
        return logits, loss, h_stack


def train_hf_whitematter(args) -> Dict[str, object]:
    """Train real-gradient semantic WhiteMatter L_src -> L_dst projections (`wsp.wm.{Q,K,V,O}`)
    on a live HuggingFace model (e.g. `thinkingmachines/Inkling-2-Mini` L23->L6) strictly
    orthogonal to active GPU ports `[Q_port | Q_calc | Q_code]`!"""
    import re
    import transformers as _tf
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device == "cuda" else 0.0
    print(f"[WM-HF] Loading {args.model} on {device} ({vram_gb:.1f} GB VRAM) for L{args.src_layer}->L{args.dst_layer}...")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    load_kw = {"trust_remote_code": False, "device_map": {"": 0} if vram_gb >= 65.0 else "auto"}
    if vram_gb >= 65.0:
        load_kw["torch_dtype"] = torch.bfloat16
    else:
        from transformers import BitsAndBytesConfig
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
    model = None
    last_err = None
    for cn in ("AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModel"):
        cls = getattr(_tf, cn, None)
        if cls is None:
            continue
        try:
            try:
                model = cls.from_pretrained(args.model, use_kernels=False, **load_kw)
            except TypeError:
                model = cls.from_pretrained(args.model, **load_kw)
            print(f"[WM-HF] Loaded cleanly via {cn} ({type(model).__name__})")
            break
        except ValueError as e:
            last_err = e
    if model is None:
        raise last_err or RuntimeError(f"Failed to load {args.model}")
    model.eval()
    model.requires_grad_(False)

    hidden_dim = int(getattr(getattr(model.config, "text_config", model.config), "hidden_size", 2304))
    layer_mods: Dict[int, nn.Module] = {}
    for name, mod in model.named_modules():
        if "vision" in name.lower():
            continue
        m = re.search(r"layers\.(\d+)$", name)
        if m:
            L = int(m.group(1))
            if L in (args.src_layer, args.dst_layer) and L not in layer_mods:
                layer_mods[L] = mod
    assert args.src_layer in layer_mods and args.dst_layer in layer_mods, (
        f"Missing target layers {args.src_layer}/{args.dst_layer}; found {sorted(layer_mods.keys())}"
    )

    V_forb = None
    if args.wsp_bundle and os.path.isfile(args.wsp_bundle):
        wsd = load_file(args.wsp_bundle)
        qs = [wsd[k].float() for k in ("wsp.Q_port", "wsp.Q_calc", "wsp.Q_code") if k in wsd and wsd[k].shape[0] == hidden_dim]
        if qs:
            Q_orth, _ = torch.linalg.qr(torch.cat(qs, dim=1), mode="reduced")
            V_forb = Q_orth.T.contiguous()
            print(f"[WM-HF] Protecting {V_forb.shape[0]} GPU port dimensions in R^{hidden_dim}")

    dev_dst = next(layer_mods[args.dst_layer].parameters(), torch.empty(0, device=device)).device
    wm_dim = 64

    def _init_orth(seed_off: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(20261207 + seed_off)
        M = torch.randn(hidden_dim, wm_dim, generator=g, dtype=torch.float32)
        if V_forb is not None:
            vf = V_forb.cpu().float()
            M = M - vf.T @ (vf @ M)
        Q_o, _ = torch.linalg.qr(M, mode="reduced")
        return Q_o[:, :wm_dim].contiguous()

    wm_Q = nn.Parameter(_init_orth(11).to(dev_dst))
    wm_K = nn.Parameter(_init_orth(12).to(dev_dst))
    wm_V = nn.Parameter(_init_orth(13).to(dev_dst))
    wm_O = nn.Parameter(torch.zeros(hidden_dim, wm_dim, device=dev_dst, dtype=torch.float32))
    wm_gate = nn.Parameter(torch.tensor([0.15], device=dev_dst, dtype=torch.float32))
    wm_params = [wm_Q, wm_K, wm_V, wm_O, wm_gate]
    opt = torch.optim.AdamW(wm_params, lr=args.lr, weight_decay=0.01)

    cache: Dict[str, Optional[torch.Tensor]] = {"h_src": None}

    def _cap_src(_m, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        cache["h_src"] = t.detach()

    def _inj_dst(_m, inp, kwargs):
        hs = cache["h_src"]
        if hs is None:
            return None
        from_kw = not (isinstance(inp, tuple) and len(inp) > 0)
        x = kwargs.get("hidden_states") if (from_kw and isinstance(kwargs, dict)) else (inp[0] if isinstance(inp, tuple) else inp)
        if not isinstance(x, torch.Tensor) or x.shape[-1] != hidden_dim or x.shape[1] <= 1:
            return None
        wdev = wm_Q.device
        xf = x.to(wdev, dtype=torch.float32)
        hsf = hs.to(wdev, dtype=torch.float32)
        T = xf.shape[1]
        q = F.normalize(xf @ wm_Q, dim=-1)
        k = F.normalize(hsf @ wm_K, dim=-1)
        v = F.normalize(hsf @ wm_V, dim=-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * 4.5
        mask = torch.triu(torch.ones(T, T, device=wdev, dtype=torch.bool), diagonal=0)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.0)
        ctx = torch.matmul(attn, v)
        h_norm = xf.norm(dim=-1, keepdim=True).clamp(min=1.0) / 8.0
        delta = ((torch.tanh(wm_gate) * 0.04 * h_norm) * (ctx @ wm_O.T)).to(device=x.device, dtype=x.dtype)
        x_new = x + delta
        if from_kw:
            new_kw = dict(kwargs)
            new_kw["hidden_states"] = x_new
            return inp, new_kw
        return (x_new,) + inp[1:], kwargs

    h1 = layer_mods[args.src_layer].register_forward_hook(_cap_src)
    h2 = layer_mods[args.dst_layer].register_forward_pre_hook(_inj_dst, with_kwargs=True)

    from wsp_joint_v3_train import build_joint_v3_curriculum, _build_token_ids_and_labels
    cur = build_joint_v3_curriculum()[:36]
    encoded = [_build_token_ids_and_labels(tokenizer, ex["spans"], max_len=512, use_inkling_tokens=True) for ex in cur]

    vf_dev = V_forb.to(dev_dst, dtype=torch.float32) if V_forb is not None else None
    t0 = time.time()
    losses = []
    for ep in range(args.epochs):
        tot, n_s = 0.0, 0
        for ids, lbls in encoded:
            if len(ids) < 8 or not any(x != -100 for x in lbls):
                continue
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            lab = torch.tensor([lbls], device=device, dtype=torch.long)
            cache["h_src"] = None
            with torch.no_grad():
                model(inp)
            opt.zero_grad(set_to_none=True)
            out = model(inp, labels=lab)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 1.0)
            opt.step()
            if vf_dev is not None:
                with torch.no_grad():
                    for mat in (wm_Q, wm_K, wm_V, wm_O):
                        mat.data.sub_(vf_dev.T @ (vf_dev @ mat.data))
            tot += float(out.loss.item())
            n_s += 1
        ml = round(tot / max(1, n_s), 4)
        losses.append(ml)
        print(f"  [WM-HF EPOCH {ep+1}/{args.epochs}] loss={ml:.4f} gate={float(torch.tanh(wm_gate).item()):.4f}")

    h2.remove()
    h1.remove()
    with torch.no_grad():
        o_norm = wm_O.data.norm(dim=0, keepdim=True).clamp(min=1e-6)
        o_unit = (wm_O.data / o_norm) * o_norm.clamp(max=1.0)
        q_unit = F.normalize(wm_Q.data, dim=0)
        k_unit = F.normalize(wm_K.data, dim=0)
        v_unit = F.normalize(wm_V.data, dim=0)

    out_st = os.path.join(args.out_dir, args.out_name)
    save_file({
        "wsp.wm.Q": q_unit.detach().cpu().float().contiguous(),
        "wsp.wm.K": k_unit.detach().cpu().float().contiguous(),
        "wsp.wm.V": v_unit.detach().cpu().float().contiguous(),
        "wsp.wm.O": o_unit.detach().cpu().float().contiguous(),
        "wsp.wm.gate": torch.tanh(wm_gate).detach().cpu().float().contiguous(),
    }, out_st, metadata={"format": "wsp_whitematter_v1", "src_layer": str(args.src_layer), "dst_layer": str(args.dst_layer), "model": args.model})
    return {
        "model": args.model,
        "dry_run": False,
        "src_layer": args.src_layer,
        "dst_layer": args.dst_layer,
        "epoch_losses": losses,
        "gate": round(float(torch.tanh(wm_gate).item()), 4),
        "out_safetensors": out_st,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="WhiteMatter Cross-Layer KV Mixing Trainer (arXiv:2608.18486)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default="", help="Optional HF model ID (e.g. thinkingmachines/Inkling-2-Mini) for real-gradient L_src->L_dst training")
    ap.add_argument("--src-layer", type=int, default=23)
    ap.add_argument("--dst-layer", type=int, default=6)
    ap.add_argument("--wsp-bundle", default="", help="Optional bundle for Q_port/Q_calc/Q_code orthogonality protection")
    ap.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "whitematter_dryrun_out"))
    ap.add_argument("--out-name", default="inkling2_whitematter_v1.safetensors")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.model and not args.dry_run:
        summary = train_hf_whitematter(args)
        with open(os.path.join(args.out_dir, "whitematter_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2))
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _TinyWhiteMatterDryRun().to(device)

    # 1. Verify exact ZERO step-0 drift (identity router + zero-init output projection!)
    test_ids = torch.randint(0, 256, (1, 32), device=device)
    with torch.no_grad():
        lg_p0, _, _ = model(test_ids, cyclic_passes=0)
        lg_p2, _, _ = model(test_ids, cyclic_passes=2)
        init_drift = float((lg_p0 - lg_p2).abs().max().item())
    print(f"[WHITEMATTER] Step-0 zero-drift check: max |logits(p0) - logits(p2)| = {init_drift:.2e}")
    assert init_drift < 1e-6, f"Non-zero init drift: {init_drift}"

    # 2. Train WhiteMatter cross-layer feedback on structured sequence task (verify gradients flow cleanly!)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    from wsp_joint_v3_train import build_joint_v3_curriculum
    cur = build_joint_v3_curriculum()[:24]
    losses = []
    t0 = time.time()
    for ep in range(args.epochs):
        tot = 0.0
        for ex in cur:
            txt = "".join(s for s, _ in ex["spans"])[:256]
            ids = [b % 256 for b in txt.encode("utf-8")]
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            _, loss, _ = model(inp, labels=inp, cyclic_passes=2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        ml = tot / len(cur)
        losses.append(round(ml, 4))
        print(f"  [WM EPOCH {ep+1}/{args.epochs}] loss={ml:.4f} | top_down_gates={[round(float(torch.tanh(g).item()), 4) for g in model.wm.top_down_gate]}")

    # Check learned cross-layer top-down mass (fraction of router weight reading deeper layers j > l!)
    with torch.no_grad():
        mw = F.softmax(model.wm.router_bias, dim=-1)
        top_down_mass = float(sum(mw[l, l + 1 :].sum().item() for l in range(model.n_layers)) / model.n_layers)
    out_st = os.path.join(args.out_dir, "whitematter_adapter.safetensors")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.wm.state_dict().items()}, out_st, metadata={"format": "whitematter_v1", "paper": "arxiv:2608.18486"})
    summary = {
        "dry_run": args.dry_run,
        "init_zero_drift": init_drift,
        "epoch_losses": losses,
        "top_down_mass": round(top_down_mass, 4),
        "out_safetensors": out_st,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
