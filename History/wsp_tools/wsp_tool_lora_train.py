"""Spectral tool-use LoRA trainer. Set WSP_CURRICULUM to a JSON file containing a list of prompt and solution pairs."""
from __future__ import annotations

import argparse
import gc
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_frontier_eval import TOOL_SYSTEM_PROMPT

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Spectral LoRA Wrapper (Zero External Dependency!)
# ---------------------------------------------------------------------------

class SpectralLoRALinear(nn.Module):
    """Wraps a frozen `nn.Linear` with a trainable low-rank residual `alpha/r * B(A(x))`.

    Supports **Connected-Wire Initialization** (`wire_init`: orthonormal basis aligned with
    downstream connected wires & orthogonal to anchor activations) and **Anchor-Nullspace
    Gradient/Weight Projection** (`anchor_basis`: mathematically prevents AdamW updates
    from drifting onto protected factual/coding/MCQ wires!).
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        wire_init: Optional[torch.Tensor] = None,
        anchor_basis: Optional[torch.Tensor] = None,
        wire_col_scale: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        # Keep LoRA params in FP32 for crisp AdamW updates even when base is BF16!
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))

        if wire_init is not None and wire_init.shape == (rank, base.in_features):
            # Scale orthonormal rows to match Kaiming RMS so optimizer LR behaves identically!
            rms_scale = 1.0 / math.sqrt(float(rank))
            with torch.no_grad():
                self.lora_A.copy_(wire_init.to(device=dev, dtype=torch.float32) * rms_scale)
            self.wire_guided = True
        else:
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.wire_guided = False

        if anchor_basis is not None and anchor_basis.shape[1] == base.in_features:
            self.register_buffer("V_anchor", anchor_basis.to(device=dev, dtype=torch.float32).contiguous())
        else:
            self.V_anchor = None

        if wire_col_scale is not None and wire_col_scale.numel() == base.in_features:
            self.register_buffer("wire_col_scale", wire_col_scale.to(device=dev, dtype=torch.float32).contiguous())
        else:
            self.wire_col_scale = None

    @torch.no_grad()
    def project_grad_orthogonal_to_anchors(self) -> None:
        """Project `lora_A.grad` strictly orthogonal to `V_anchor` and boost strongly connected wires."""
        if self.lora_A.grad is None:
            return
        g = self.lora_A.grad
        if self.wire_col_scale is not None:
            g.mul_(self.wire_col_scale.unsqueeze(0))
        if self.V_anchor is not None:
            # g <- g - (g @ V_anchor^T) @ V_anchor
            proj = torch.matmul(torch.matmul(g, self.V_anchor.T), self.V_anchor)
            g.sub_(proj)

    @torch.no_grad()
    def project_weights_orthogonal_to_anchors(self) -> None:
        """Keep `lora_A` rows strictly inside the anchor nullspace after AdamW momentum/decay!"""
        if self.V_anchor is not None:
            proj = torch.matmul(torch.matmul(self.lora_A.data, self.V_anchor.T), self.V_anchor)
            self.lora_A.data.sub_(proj)

    @torch.no_grad()
    def anchor_leakage(self) -> float:
        if self.V_anchor is None:
            return 0.0
        a_norm = F.normalize(self.lora_A.data, dim=-1)
        return float(torch.matmul(a_norm, self.V_anchor.T).abs().max().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Cast through base dtype cleanly
        xf = x.float()
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def find_spectral_lora_targets(
    model: nn.Module,
    target_layers: Sequence[int] = (11, 17, 23),
) -> List[Tuple[str, nn.Linear]]:
    """Locate high-headroom output/gate linear modules inside `target_layers` (excluding vision)."""
    layer_pat = re.compile(r"layers\.(\d+)\.")
    target_set = set(int(i) for i in target_layers)
    good_suffixes = (
        "self_attn.o_proj.linear",
        "self_attn.o_proj.gate_proj",
        "self_attn.o_proj",
        "mlp_message_gate.message_gate_proj",
        "mlp_message_gate.forget_gate_proj",
        "mlp.down_proj",
    )
    to_wrap: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if "vision" in name.lower() or "visual" in name.lower():
            continue
        if not isinstance(mod, nn.Linear) or not mod.weight.is_floating_point():
            continue
        if mod.weight.device.type == "meta":
            continue
        m = layer_pat.search(name)
        if not m or int(m.group(1)) not in target_set:
            continue
        if any(name.endswith(suf) for suf in good_suffixes):
            to_wrap.append((name, mod))
    return to_wrap


def attach_spectral_lora(
    model: nn.Module,
    target_layers: Sequence[int] = (11, 17, 23),
    rank: int = 16,
    alpha: float = 32.0,
    wire_plan: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], List[nn.Parameter], List[SpectralLoRALinear]]:
    """Attach `SpectralLoRALinear` ONLY to high-headroom output/gate projections in `target_layers`.
    When `wire_plan` (from `wsp_wire_tracer.trace_and_build_wire_plan`) is supplied, each LoRA is
    initialized directly onto connected free wires and locked orthogonal to `V_anchor`!
    """
    for p in model.parameters():
        p.requires_grad_(False)

    to_wrap = find_spectral_lora_targets(model, target_layers=target_layers)
    wrapped: List[str] = []
    params: List[nn.Parameter] = []
    lora_mods: List[SpectralLoRALinear] = []
    wp_mods = (wire_plan or {}).get("modules", {})

    for name, mod in to_wrap:
        parent_name, child_name = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        winfo = wp_mods.get(name, {})
        lora_mod = SpectralLoRALinear(
            mod,
            rank=rank,
            alpha=alpha,
            wire_init=winfo.get("V_wire_init"),
            anchor_basis=winfo.get("V_anchor"),
            wire_col_scale=winfo.get("wire_col_scale"),
        )
        setattr(parent, child_name, lora_mod)
        wrapped.append(name)
        lora_mods.append(lora_mod)
        params.extend([lora_mod.lora_A, lora_mod.lora_B])

    return wrapped, params, lora_mods


def save_spectral_lora(model: nn.Module, path: str) -> Dict[str, Any]:
    """Export all `SpectralLoRALinear` weights cleanly to a compact `.safetensors` file."""
    sd: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, SpectralLoRALinear):
            sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float16)
            sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float16)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file(sd, path, metadata={"format": "pt", "kind": "wsp_spectral_tool_lora"})
    return {"tensors": len(sd), "size_kb": round(os.path.getsize(path) / 1024.0, 1)}


# ---------------------------------------------------------------------------
# Training inputs are supplied separately.
# ---------------------------------------------------------------------------

def build_tool_use_curriculum(seed: int = 2026) -> List[Tuple[str, str]]:
    """Read the user-provided JSON curriculum selected by WSP_CURRICULUM."""
    import os, json
    from pathlib import Path
    filename = os.environ.get("WSP_CURRICULUM")
    if not filename:
        raise ValueError("Set WSP_CURRICULUM to a local JSON file of training pairs")
    rows = json.loads(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON list of training pairs")
    return [tuple(r) for r in rows]


# ---------------------------------------------------------------------------
# 3. Masked-Label LoRA Training Loop (Fast, Low-VRAM, Zero Catastrophic Drift!)
# ---------------------------------------------------------------------------

def train_spectral_tool_lora(
    model: nn.Module,
    tok: Any,
    target_layers: Sequence[int] = (11, 17, 23),
    rank: int = 16,
    alpha: float = 32.0,
    epochs: int = 3,
    lr: float = 2e-4,
    out_path: Optional[str] = None,
    use_wire_tracer: bool = True,
    layers: Optional[Sequence[nn.Module]] = None,
    lm_head: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Train a compact Wire-Guided Spectral Tool-Use LoRA on high-headroom layers with
    Connected-Wire Initialization + Anchor-Nullspace Gradient/Weight Protection!
    """
    t0 = time.time()
    wire_plan: Optional[Dict[str, Any]] = None
    wire_summary: Dict[str, Any] = {}

    if use_wire_tracer:
        from wsp_tools.cloud_inkling_run import _find_layers, _find_lm_head
        from wsp_tools.wsp_wire_tracer import trace_and_build_wire_plan

        cand_targets = [n for n, _ in find_spectral_lora_targets(model, target_layers=target_layers)]
        if layers is None:
            layers, _ = _find_layers(model)
        if lm_head is None:
            lm_head = _find_lm_head(model)
        if cand_targets and layers is not None:
            wire_plan = trace_and_build_wire_plan(
                model, tok, layers, lm_head, cand_targets, rank=rank, anchor_energy_keep=0.95, max_anchor_rank=64
            )
            wire_summary = {
                "elapsed_s": wire_plan["elapsed_s"],
                "highways": wire_plan["highways"],
                "modules": {
                    k: {
                        "anchor_rank": v["anchor_rank"],
                        "anchor_orth_err": v["anchor_orth_err"],
                        "highway_align": v["highway_align"],
                        "top_wired_neurons": v["top_wired_neurons"][:6],
                    }
                    for k, v in wire_plan["modules"].items()
                },
            }
            print(f"  [WireTracer] Traced {len(wire_plan['modules'])} connected-wire targets in {wire_plan['elapsed_s']}s | highways={wire_plan['highways']}")

    wrapped, params, lora_mods = attach_spectral_lora(
        model, target_layers=target_layers, rank=rank, alpha=alpha, wire_plan=wire_plan
    )
    if not params:
        raise RuntimeError(f"No matching float Linear modules found in target_layers={target_layers}")

    n_train = sum(p.numel() for p in params)
    n_wired = sum(1 for m in lora_mods if m.wire_guided)
    print(f"  [ToolLoRA] Wrapped {len(wrapped)} modules ({n_wired} wire-guided!) in layers {list(target_layers)} | trainable params = {n_train:,}")

    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    examples = build_tool_use_curriculum(seed=2026)

    # Pre-tokenize with strict masking: loss ONLY on model-generated tokens (NEVER on prompt or <result>...)!
    encoded: List[Tuple[torch.Tensor, torch.Tensor]] = []
    eos_id = tok.eos_token_id
    res_pat = re.compile(r"(<result>.*?</result>)", re.DOTALL)

    for prompt, sol in examples:
        p_ids = tok.encode(prompt, add_special_tokens=True)
        # Split solution around <result>...</result> so tool output tokens are also masked (-100)!
        segs = res_pat.split(sol)
        full_ids = list(p_ids)
        labels = [-100] * len(p_ids)
        for seg in segs:
            if not seg:
                continue
            s_ids = tok.encode(seg, add_special_tokens=False)
            full_ids.extend(s_ids)
            if seg.startswith("<result>") and seg.endswith("</result>"):
                labels.extend([-100] * len(s_ids))
            else:
                labels.extend(s_ids)
        if eos_id is not None:
            full_ids.append(eos_id)
            labels.append(eos_id)
        if len(full_ids) <= 640:
            encoded.append((
                torch.tensor([full_ids], dtype=torch.long, device=dev),
                torch.tensor([labels], dtype=torch.long, device=dev),
            ))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = epochs * len(encoded)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.1)

    model.train()
    epoch_losses: List[float] = []
    grad_accum = 4

    for ep in range(epochs):
        random.Random(2026 + ep).shuffle(encoded)
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step_i, (inp_ids, lbls) in enumerate(encoded):
            out = model(input_ids=inp_ids, labels=lbls)
            loss = out.loss / grad_accum
            loss.backward()
            tot_loss += float(out.loss.item())
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == len(encoded):
                # Connected-Wire Anchor-Nullspace Gradient Projection before every AdamW step!
                for lm_mod in lora_mods:
                    lm_mod.project_grad_orthogonal_to_anchors()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                # Re-project weights strictly inside anchor nullspace after momentum/weight-decay!
                for lm_mod in lora_mods:
                    lm_mod.project_weights_orthogonal_to_anchors()
                sched.step()
                opt.zero_grad(set_to_none=True)
        avg_l = tot_loss / max(1, len(encoded))
        epoch_losses.append(round(avg_l, 4))
        max_leak = max((m.anchor_leakage() for m in lora_mods), default=0.0)
        print(f"    [ToolLoRA] Epoch {ep+1}/{epochs}: avg_loss = {avg_l:.4f} | max_anchor_leak={max_leak:.2e} ({time.time()-t0:.1f}s)")

    model.eval()
    final_max_leak = max((m.anchor_leakage() for m in lora_mods), default=0.0)
    save_info = save_spectral_lora(model, out_path) if out_path else {}
    return {
        "wrapped_modules": wrapped,
        "wire_guided_modules": n_wired,
        "trainable_params": n_train,
        "num_examples": len(encoded),
        "epoch_losses": epoch_losses,
        "final_max_anchor_leak": round(final_max_leak, 7),
        "wire_summary": wire_summary,
        "elapsed_s": round(time.time() - t0, 1),
        "saved": save_info,
    }


def verify_local(model_id: str = "./local-model") -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Spectral-Guided Tool-Use LoRA Trainer Local Verification ({model_id}, {device}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.bfloat16).to(device).eval()

    out_lora = os.path.join(ROOT, "wsp_tools", "local_tool_lora_verify.safetensors")
    res = train_spectral_tool_lora(
        model, tok, target_layers=(11, 17, 23), rank=8, alpha=16.0, epochs=2, lr=3e-4, out_path=out_lora
    )
    # Test whether the model now spontaneously emits a <calc> tag on an unseen math prompt!
    test_p = f"{TOOL_SYSTEM_PROMPT}\nCompute 321 * 456 + 17^2 exactly. End with FINAL: <integer>\nSolution:\n"
    ids = tok(test_p, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=48, do_sample=False, pad_token_id=tok.eos_token_id)
    gen_txt = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True).strip()
    emitted_tag = "<calc>" in gen_txt.lower()
    loss_dropped = res["epoch_losses"][-1] < res["epoch_losses"][0]
    print(f"  Loss trajectory : {res['epoch_losses']} | LoRA={res['saved']}")
    print(f"  Post-LoRA unseen prompt output: {gen_txt[:120]!r} | emitted_<calc>={emitted_tag}")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return loss_dropped and res["saved"].get("size_kb", 0) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify_local(args.model) else 1)


if __name__ == "__main__":
    main()
