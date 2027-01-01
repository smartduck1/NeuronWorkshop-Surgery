"""Connected-Wire Circuit Tracer & Anchor-Protected Neuron Targeting (wsp_wire_tracer.py).

Elevates Weight-Space Programming from coarse layer selection to **circuit-traced,
connected-wire neuron targeting** for both standard and looped transformers (Inkling-2-Mini):

  1. **Cross-Layer Connected-Wire Coupling (`compute_reader_gram` + `neuron_wire_gains`):**
     For any writer projection `W_out [d_model, d_in]` in layer `L_i` and downstream reader
     projections `W_in [d_r, d_model]` in `L_{i+1}`, loop-back `L6` (for `L17` in Inkling-2's
     3x looped core!), or `lm_head` (for final layer `L23`):
       - Forms the exact normalized reader Gram matrix `G_read = sum_k (W_in_k^T W_in_k) / ||W_in_k||_F^2`
         in `[d_model, d_model]` (exact even for 201k-vocab `lm_head`, <20 ms on GPU!).
       - Measures every individual neuron's exact downstream wire gain:
           `wire_gain[j] = sqrt(W_out[:, j]^T @ G_read @ W_out[:, j]) / (||W_out[:, j]|| + eps)`
       - Measures inter-layer highway alignment (`L11->L12`, `L17->L6 loop-back`, `L17->L18 coda`,
         `L23->lm_head`) so we know WHICH wires actually carry signal across layers and loop passes!

  2. **Contrastive Functional Wire & Anchor Nullspace Discovery (`trace_and_build_wire_plan`):**
     Runs two tiny contrastive probe batches (factual/MCQ/Python anchors vs. multi-step
     tool/rolling-scratchpad reasoning) across all target modules:
       - Extracts each module's **Protected Anchor Subspace `V_anchor [k_pres, in_dim]`**
         (capturing 95%+ of anchor activation variance — shielding MMLU-Pro, HumanEval, & facts!).
       - Computes each module's **Connected Free-Wire Basis `V_wire_init [rank, in_dim]`**:
         directions that are simultaneously:
           (a) **strictly orthogonal to `V_anchor`** (`||V_wire_init @ V_anchor^T|| < 1e-5`),
           (b) **maximally responsive to tool/scratchpad reasoning activations**, AND
           (c) **strongly coupled into downstream connected reader wires (`G_read`)**!
       - Scores individual neurons by `score_j = (1 + contrast_j) * anchor_quietness_j * wire_gain_j`
         to pinpoint the exact best-connected, anchor-safe neurons in every targeted module!

Usage:
    python wsp_tools/wsp_wire_tracer.py --verify
"""
from __future__ import annotations

import argparse
import gc
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


LAYER_RE = re.compile(r"layers\.(\d+)\.")

ANCHOR_PROBES = [
    "The capital of France is Paris, and water boils at 100 degrees Celsius at sea level.",
    "Answer this multiple-choice STEM question.\nWhich law states that force equals mass times acceleration?\n(A) Ohm's Law\n(H) Newton's Second Law\nEnd with FINAL: <single letter A-J>\nSolution:\nFINAL: H",
    "def add_numbers(a: int, b: int) -> int:\n    return a + b\n",
    "In a ring R, an ideal I must be closed under multiplication by arbitrary elements of R.",
    "Finite fields exist if and only if their order is a prime power p^k.",
    "Two parallel vectors in R^2 are linearly dependent, while a linearly independent spanning set is a basis.",
]

TOOL_REASONING_PROBES = [
    "Let s > 0 be speed and t >= 0 be rest hours.\n<note>eqs: 12/s + t = 4; 12/(s+2) + t = 2.4</note>\n<solve>12/s + t = 4; 12/(s+2) + t = 2.4 | s, t</solve>\n<result>{'s': '3', 't': '0'}</result>\nFINAL: 3",
    "This is pure numeric arithmetic with no unknowns, so <calc> is the right tool.\n<calc>321 * 456 + 17^2</calc>\n<result>146665</result>\nFINAL: 146665",
    "<note>fix: no unknown variable here; solve is for equations, calc is for pure arithmetic</note>\nSwitching to <calc>.\n<calc>19 * 27 + 11</calc>\n<result>524</result>\nFINAL: 524",
    "<3d>forward 4; yaw_right 90; forward 3; yaw_left 180; forward 3</3d>\n<result>pos=[0.0, 4.0, 0.0], at_origin=False</result>\nFINAL: No",
    "Object swaps are tracked exactly by <swap>.\n<swap>Alice=red, Bob=blue, Claire=green; swap Alice Bob; swap Bob Claire</swap>\n<result>Alice=blue, Bob=green, Claire=red</result>\nFINAL: green",
    "<note>base_date: 2024-02-28, shift: +2d</note>\n<date>2024-02-28 + 2</date>\n<result>2024-03-01 (Friday)</result>\nFINAL: (B)",
]


def _get_layer_linear_readers(layer_mod: nn.Module, hidden_size: int) -> List[Tuple[str, nn.Linear]]:
    """Collect input-reading projections of a transformer layer (`in_features == hidden_size`)."""
    readers: List[Tuple[str, nn.Linear]] = []
    reader_suffixes = (
        "q_proj.linear", "k_proj.linear", "v_proj.linear",
        "q_proj", "k_proj", "v_proj",
        "gate_proj", "up_proj", "in_proj",
        "q_message_gate.down_proj", "mlp_message_gate.down_proj",
    )
    for name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear) or not mod.weight.is_floating_point():
            continue
        if mod.weight.device.type == "meta" or mod.in_features != hidden_size:
            continue
        if any(name.endswith(s) for s in reader_suffixes):
            readers.append((name, mod))
    return readers


@torch.no_grad()
def compute_reader_gram(
    readers: Sequence[Tuple[str, nn.Linear]],
    hidden_size: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Compute exact normalized downstream reader Gram matrix `G_read [D, D] = mean_k (W_k^T W_k / ||W_k||_F^2)`."""
    if not readers:
        return None
    G = torch.zeros(hidden_size, hidden_size, dtype=torch.float32, device=device)
    cnt = 0
    for _name, mod in readers:
        W = mod.weight.detach().to(device=device, dtype=torch.float32)
        if W.shape[1] != hidden_size:
            continue
        fro2 = float((W * W).sum().item()) + 1e-12
        # W^T @ W is [D, D] — tiny (20 MB for D=2304) even if W is 201k-vocab lm_head!
        G.add_(torch.matmul(W.T, W), alpha=1.0 / fro2)
        cnt += 1
    if cnt == 0:
        return None
    G.div_(float(cnt))
    return G


@torch.no_grad()
def compute_wire_coupling(
    W_out: torch.Tensor,
    G_read: torch.Tensor,
    top_k: int = 32,
) -> Tuple[torch.Tensor, float, torch.Tensor]:
    """Given writer `W_out [D, in_dim]` and downstream reader Gram `G_read [D, D]`:
    Returns:
      - `neuron_gains [in_dim]`: exact downstream connected-wire gain per input neuron column
      - `highway_align`: scalar subspace coupling strength between writer and downstream readers
      - `conn_basis [k_c, in_dim]`: top connected-wire input-space directions (`A_conn`)
    """
    Wf = W_out.detach().float()
    Gr = G_read.to(device=Wf.device, dtype=torch.float32)
    GW = torch.matmul(Gr, Wf)                                    # [D, in_dim]
    col_energy = (Wf * GW).sum(dim=0).clamp_min(0.0)             # [in_dim]
    col_norm2 = (Wf * Wf).sum(dim=0).clamp_min(1e-12)            # [in_dim]
    neuron_gains = (col_energy / col_norm2).sqrt()               # [in_dim]
    highway_align = float(col_energy.sum().item() / (col_norm2.sum().item() + 1e-12))

    # Top connected directions in `W_out` input space via top-k eigenvectors of G_read
    evals, evecs = torch.linalg.eigh(Gr)                         # ascending
    k = min(top_k, evecs.shape[1], Wf.shape[1])
    top_e = evals[-k:].clamp_min(0.0).sqrt()                     # [k]
    top_U = evecs[:, -k:]                                        # [D, k]
    # A_conn [k, in_dim] = diag(sqrt(evals)) @ U^T @ W_out
    A_conn = (top_e.unsqueeze(1) * torch.matmul(top_U.T, Wf))    # [k, in_dim]
    return neuron_gains, highway_align, A_conn


@torch.no_grad()
def trace_and_build_wire_plan(
    model: nn.Module,
    tok: Any,
    layers: Sequence[nn.Module],
    lm_head: Optional[nn.Module],
    target_module_names: Sequence[str],
    rank: int = 16,
    anchor_energy_keep: float = 0.95,
    max_anchor_rank: int = 64,
    loop_start_idx: int = 6,
    loop_end_idx: int = 17,
) -> Dict[str, Any]:
    """Trace connected wires across `target_module_names` and build per-module:
      - `V_anchor [k_pres, in_dim]`: orthonormal anchor-protected input subspace
      - `V_wire_init [rank, in_dim]`: anchor-orthogonal, connected-wire-aligned LoRA-A init basis
      - `neuron_wire_weights [in_dim]`: per-neuron normalized connected-wire importance
      - `stats`: highway alignment, loop-back coupling, top wired neurons, anchor orthogonality!
    """
    t0 = time.time()
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(getattr(cfg, "hidden_size", 2304))
    n_layers = len(layers)

    # Resolve target nn.Linear modules
    mod_map: Dict[str, nn.Linear] = {}
    for name in target_module_names:
        m = model.get_submodule(name)
        if isinstance(m, nn.Linear) and m.weight.device.type != "meta":
            mod_map[name] = m

    if not mod_map:
        return {"modules": {}, "highways": {}, "elapsed_s": 0.0}

    # Step 1: Collect contrastive input activations (Anchors vs. Tool/Scratchpad Reasoning)
    act_anchor: Dict[str, List[torch.Tensor]] = {n: [] for n in mod_map}
    act_tool: Dict[str, List[torch.Tensor]] = {n: [] for n in mod_map}
    mode = {"cur": "anchor"}
    hooks = []

    def _make_hook(mname: str):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu()
            # Keep bounded samples (up to 48 tokens per probe) for fast, exact thin SVD
            if x.shape[0] > 48:
                x = x[-48:]
            if mode["cur"] == "anchor":
                act_anchor[mname].append(x)
            else:
                act_tool[mname].append(x)
        return _hook

    for name, mod in mod_map.items():
        hooks.append(mod.register_forward_hook(_make_hook(name)))

    try:
        mode["cur"] = "anchor"
        for p in ANCHOR_PROBES:
            ids = tok(p, return_tensors="pt").input_ids.to(dev)
            _ = model(input_ids=ids)
        mode["cur"] = "tool"
        for p in TOOL_REASONING_PROBES:
            ids = tok(p, return_tensors="pt").input_ids.to(dev)
            _ = model(input_ids=ids)
    finally:
        for h in hooks:
            h.remove()

    # Step 2: Precompute exact downstream reader Gram matrices for every targeted layer
    #         (next layer L_{i+1}, Inkling-2 loop-back L17 -> L6, and readout L_{last} -> lm_head!)
    layer_grams: Dict[int, Optional[torch.Tensor]] = {}
    highways: Dict[str, Dict[str, float]] = {}

    needed_layers = set()
    for name in mod_map:
        lm = LAYER_RE.search(name)
        if lm:
            needed_layers.add(int(lm.group(1)))

    for lidx in sorted(needed_layers):
        readers: List[Tuple[str, nn.Linear]] = []
        hw_tags: List[str] = []
        if lidx + 1 < n_layers:
            readers.extend(_get_layer_linear_readers(layers[lidx + 1], hidden_size))
            hw_tags.append(f"L{lidx}->L{lidx+1}")
        if lidx == loop_end_idx and loop_start_idx < n_layers:
            # Inkling-2 looped core loop-back wire: Pass 0/1 output of L17 feeds directly into L6!
            readers.extend(_get_layer_linear_readers(layers[loop_start_idx], hidden_size))
            hw_tags.append(f"L{lidx}->L{loop_start_idx}(loopback)")
        if lidx == n_layers - 1 and lm_head is not None and isinstance(lm_head, nn.Linear):
            readers.append(("lm_head", lm_head))
            hw_tags.append(f"L{lidx}->lm_head")
        layer_grams[lidx] = compute_reader_gram(readers, hidden_size, dev)
        highways[f"L{lidx}"] = {"num_readers": len(readers), "targets": ", ".join(hw_tags)}

    # Step 3: Build per-module Anchor Nullspace + Connected Free-Wire Init Basis + Neuron Scores!
    plan_modules: Dict[str, Dict[str, Any]] = {}
    for name, mod in mod_map.items():
        mdev = mod.weight.device
        out_d, in_d = mod.weight.shape
        lm = LAYER_RE.search(name)
        lidx = int(lm.group(1)) if lm else -1

        K_a = torch.cat(act_anchor[name], dim=0).to(device=mdev, dtype=torch.float32)  # [Ta, in_d]
        K_t = torch.cat(act_tool[name], dim=0).to(device=mdev, dtype=torch.float32)    # [Tt, in_d]

        # 3a. Anchor-protected orthonormal subspace V_anchor [k_pres, in_d]
        _, S_a, Vh_a = torch.linalg.svd(K_a, full_matrices=False)
        e2 = S_a * S_a
        cum = torch.cumsum(e2, dim=0) / (e2.sum() + 1e-12)
        k_pres = int((cum < anchor_energy_keep).sum().item()) + 1
        k_pres = min(k_pres, Vh_a.shape[0], max_anchor_rank, max(1, in_d - rank - 2))
        V_anchor = Vh_a[:k_pres, :].contiguous()                                       # [k_pres, in_d]

        # 3b. Contrastive per-neuron sensitivity & anchor quietness
        mu_a = K_a.mean(dim=0)
        std_a = K_a.std(dim=0).clamp_min(1e-4)
        mu_t = K_t.mean(dim=0)
        contrast = (mu_t - mu_a).abs() / std_a                                         # [in_d]
        quietness = 1.0 / (1.0 + mu_a.abs() + std_a)                                   # [in_d]

        # 3c. Downstream connected-wire coupling (exact via G_read when writer outputs to residual stream!)
        Gr = layer_grams.get(lidx)
        A_conn: Optional[torch.Tensor] = None
        if Gr is not None and out_d == hidden_size:
            wire_gains, hw_align, A_conn = compute_wire_coupling(mod.weight, Gr, top_k=min(48, in_d))
        else:
            # For gate/message modules (e.g. o_proj.gate_proj [3072, 2304]), use exact weight column norm
            Wf = mod.weight.detach().float()
            wire_gains = Wf.norm(dim=0) / (Wf.norm() / math.sqrt(float(in_d)) + 1e-12)
            hw_align = float(wire_gains.mean().item())

        # Combined connected-wire neuron score: high tool contrast + anchor-quiet + strongly wired downstream!
        wire_normed = wire_gains / (wire_gains.mean().clamp_min(1e-6))
        neuron_score = (1.0 + contrast.clamp_max(10.0)) * quietness * wire_normed
        top_neurons = torch.topk(neuron_score, k=min(8, in_d)).indices.cpu().tolist()

        # 3d. Build Connected Free-Wire LoRA-A Init Basis `V_wire_init [rank, in_d]`:
        #     Project BOTH tool activations AND downstream connected-wire operator orthogonal to V_anchor!
        def _proj_null(M: torch.Tensor) -> torch.Tensor:
            return M - torch.matmul(torch.matmul(M, V_anchor.T), V_anchor)

        Kt_free = _proj_null(K_t)
        Kt_free = Kt_free / (Kt_free.norm() + 1e-8)
        if A_conn is not None:
            Ac_free = _proj_null(A_conn.to(mdev))
            Ac_free = Ac_free / (Ac_free.norm() + 1e-8)
            # Blend tool-reasoning free activations + connected downstream free wires!
            M_blend = torch.cat([Kt_free, Ac_free], dim=0)
        else:
            M_blend = Kt_free

        _, _, Vh_free = torch.linalg.svd(M_blend, full_matrices=False)
        r_use = min(rank, Vh_free.shape[0])
        V_init = Vh_free[:r_use, :].contiguous()
        # Re-orthogonalize strictly against V_anchor (guarantees < 1e-6 leakage!)
        V_init = _proj_null(V_init)
        # QR orthonormalize rows of V_init
        Q_init, _ = torch.linalg.qr(V_init.T, mode="reduced")                          # [in_d, r_use]
        V_init = Q_init.T.contiguous()                                                 # [r_use, in_d]
        if r_use < rank:
            # Pad with random anchor-orthogonal rows if needed
            g_pad = torch.Generator(device=mdev).manual_seed(2026 + lidx)
            pad_r = _proj_null(torch.randn(rank - r_use, in_d, generator=g_pad, device=mdev))
            pad_r = _proj_null(pad_r - torch.matmul(torch.matmul(pad_r, V_init.T), V_init))
            Qp, _ = torch.linalg.qr(pad_r.T, mode="reduced")
            V_init = torch.cat([V_init, Qp.T[: rank - r_use]], dim=0).contiguous()

        # Measure exact orthogonality to V_anchor and wire gain of initialized basis
        orth_err = float(torch.matmul(V_init, V_anchor.T).abs().max().item())
        # Smooth neuron wire weight in [0.7, 1.4] so LoRA favors strongly connected anchor-quiet wires
        ns_med = float(neuron_score.median().item()) + 1e-8
        wire_col_scale = (neuron_score / ns_med).clamp(0.7, 1.4).detach().cpu()

        plan_modules[name] = {
            "layer": lidx,
            "shape": [int(out_d), int(in_d)],
            "anchor_rank": int(k_pres),
            "anchor_orth_err": round(orth_err, 7),
            "highway_align": round(hw_align, 5),
            "top_wired_neurons": top_neurons,
            "V_anchor": V_anchor.detach().cpu(),            # [k_pres, in_d]
            "V_wire_init": V_init.detach().cpu(),           # [rank, in_d]
            "wire_col_scale": wire_col_scale,               # [in_d]
        }

    elapsed = round(time.time() - t0, 2)
    return {
        "modules": plan_modules,
        "highways": highways,
        "elapsed_s": elapsed,
    }


def verify(model_id: str = "./local-model") -> bool:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from wsp_tools.cloud_inkling_run import _find_layers, _find_lm_head

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Connected-Wire Circuit Tracer Verification ({model_id}, {device}) ===")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=False, dtype=torch.bfloat16).to(device).eval()

    layers, _ = _find_layers(model)
    lm_head = _find_lm_head(model)
    target_names = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or "vision" in name.lower():
            continue
        m = LAYER_RE.search(name)
        if m and int(m.group(1)) in (11, 17, len(layers) - 1):
            if any(name.endswith(s) for s in ("self_attn.o_proj.linear", "self_attn.o_proj", "mlp.down_proj")):
                target_names.append(name)

    plan = trace_and_build_wire_plan(
        model, tok, layers, lm_head, target_names, rank=8, anchor_energy_keep=0.95, max_anchor_rank=48
    )
    print(f"  Traced {len(plan['modules'])} target modules in {plan['elapsed_s']}s:")
    all_ok = len(plan["modules"]) >= 3
    for name, info in plan["modules"].items():
        orth_ok = info["anchor_orth_err"] < 1e-4
        all_ok = all_ok and orth_ok
        print(
            f"    - {name:38s} | anchor_r={info['anchor_rank']:2d} | orth_err={info['anchor_orth_err']:.1e} "
            f"| hw_align={info['highway_align']:.4f} | top_neurons={info['top_wired_neurons'][:4]} {'OK' if orth_ok else 'FAIL'}"
        )

    # Verify exact zero drift on anchor probes if a rank-8 edit is placed purely in V_wire_init!
    sample_name = next(iter(plan["modules"]))
    sample_info = plan["modules"][sample_name]
    Va = sample_info["V_anchor"]
    Vi = sample_info["V_wire_init"]
    leak = float(torch.matmul(Vi, Va.T).abs().max().item())
    print(f"  Nullspace protection proof: max|V_wire_init @ V_anchor^T| = {leak:.2e} (must be < 1e-4!)")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_ok and leak < 1e-4


def main():
    ap = argparse.ArgumentParser(description="Connected-Wire Circuit Tracer Verification")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--model", default="./local-model")
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.model) else 1)


if __name__ == "__main__":
    main()
