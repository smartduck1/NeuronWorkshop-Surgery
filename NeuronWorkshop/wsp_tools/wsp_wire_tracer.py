"""Compute reader Grams, cross-layer coupling and space protected by anchor activations."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


from .backbones import LAYER_RE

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


def _get_layer_linear_readers(
    layer_mod: nn.Module, hidden_size: int
) -> List[Tuple[str, nn.Linear]]:
    """Collect input-reading projections of a transformer layer (`in_features == hidden_size`)."""
    readers: List[Tuple[str, nn.Linear]] = []
    reader_suffixes = (
        "q_proj.linear",
        "k_proj.linear",
        "v_proj.linear",
        "q_proj",
        "k_proj",
        "v_proj",
        "gate_proj",
        "up_proj",
        "in_proj","query","key","value","to_q","to_k","to_v","fc1","w1","w3","qkv","qkv_proj","query_key_value","intermediate.dense",
        "q_message_gate.down_proj",
        "mlp_message_gate.down_proj",
    )
    for name, mod in layer_mod.named_modules():
        if not isinstance(mod, nn.Linear) or not mod.weight.is_floating_point():
            continue
        if mod.weight.device.type == "meta" or mod.in_features != hidden_size:
            continue
        if any(name==s or name.endswith("."+s) for s in reader_suffixes):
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
    GW = torch.matmul(Gr, Wf)  # [D, in_dim]
    col_energy = (Wf * GW).sum(dim=0).clamp_min(0.0)  # [in_dim]
    col_norm2 = (Wf * Wf).sum(dim=0).clamp_min(1e-12)  # [in_dim]
    neuron_gains = (col_energy / col_norm2).sqrt()  # [in_dim]
    highway_align = float(col_energy.sum().item() / (col_norm2.sum().item() + 1e-12))

    # Top connected directions in `W_out` input space via top-k eigenvectors of G_read
    evals, evecs = torch.linalg.eigh(Gr)  # ascending
    k = min(top_k, evecs.shape[1], Wf.shape[1])
    top_e = evals[-k:].clamp_min(0.0).sqrt()  # [k]
    top_U = evecs[:, -k:]  # [D, k]
    # A_conn [k, in_dim] = diag(sqrt(evals)) @ U^T @ W_out
    A_conn = top_e.unsqueeze(1) * torch.matmul(top_U.T, Wf)  # [k, in_dim]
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
    loop_start_idx: Optional[int] = None,
    loop_end_idx: Optional[int] = None,
    anchor_inputs=None,
    trial_inputs=None,
    forward=None,
    hidden_width=None,
) -> Dict[str, Any]:
    """Trace connected wires across `target_module_names` and build per-module:
    - `V_anchor [k_pres, in_dim]`: orthonormal anchor-protected input subspace
    - `V_wire_init [rank, in_dim]`: anchor-orthogonal, connected-wire-aligned LoRA-A init basis
    - `neuron_wire_weights [in_dim]`: per-neuron normalized connected-wire importance
    - `stats`: highway alignment, loop-back coupling, top wired neurons, anchor orthogonality!
    """
    t0 = time.time()
    dev = next(p for p in model.parameters() if p.device.type != "meta").device
    cfg=getattr(model, "config", None)
    cfg=getattr(cfg,"text_config",cfg)
    hidden_size=hidden_width or getattr(cfg,"hidden_size",None) or getattr(lm_head,"in_features",None)
    if type(hidden_size)is not int or hidden_size<1:
        raise ValueError("Supply hidden_width or a model exposing hidden_size")
    n_layers = len(layers)
    if (loop_start_idx,loop_end_idx)!=(None,None):
        if not all(type(v)is int and 0<=v<n_layers for v in (loop_start_idx,loop_end_idx)):
            raise ValueError("Provide both loop endpoints within the layer sequence")
    if type(rank)is not int or rank<1 or not 0<anchor_energy_keep<=1 or type(max_anchor_rank)is not int or max_anchor_rank<1:
        raise ValueError("Invalid anchor or rank setting")
    if (anchor_inputs is None)!=(trial_inputs is None):
        raise ValueError("Provide both calibration and protected inputs")
    if anchor_inputs is None:
        if tok is None:
            raise ValueError("Supply actual inputs or a text tokenizer")
        anchor_inputs=ANCHOR_PROBES
        trial_inputs=TOOL_REASONING_PROBES
    if forward is None:
        def forward(net,x):
            if isinstance(x,str):
                return net(input_ids=tok(x, return_tensors="pt").input_ids.to(dev))
            if isinstance(x,dict): return net(**x)
            return net(x)

    # Resolve target nn.Linear modules
    mod_map: Dict[str, nn.Linear] = {}
    for name in target_module_names:
        m = model.get_submodule(name)
        if not isinstance(m,nn.Linear) or m.weight.device.type=="meta" or name in mod_map:
            raise ValueError(f"Invalid or duplicate target {name}")
        mod_map[name]=m

    if not mod_map:
        raise ValueError("Select at least one writer")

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

    modes=[(m,m.training) for m in model.modules()]
    try:
        model.eval()
        for name,mod in mod_map.items():
            hooks.append(mod.register_forward_hook(_make_hook(name)))
        for key,rows in (("anchor",anchor_inputs),("tool",trial_inputs)):
            mode["cur"]=key
            for x in rows:
                forward(model,x)
    finally:
        for h in hooks: h.remove()
        for module,flag in modes: module.training=flag
    if not all(act_anchor[k] and act_tool[k] for k in mod_map):
        raise ValueError("A selected target received no anchor or candidate activation")

    # Step 2: Precompute exact downstream reader Gram matrices for every targeted layer
    # Include an earlier block only for an explicit recurrent connection.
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
            hw_tags.append(f"L{lidx}->L{lidx + 1}")
        if lidx == loop_end_idx and loop_start_idx < n_layers:
            readers.extend(
                _get_layer_linear_readers(layers[loop_start_idx], hidden_size)
            )
            hw_tags.append(f"L{lidx}->L{loop_start_idx}(loopback)")
        if (
            lidx == n_layers - 1
            and lm_head is not None
            and isinstance(lm_head, nn.Linear)
        ):
            readers.append(("lm_head", lm_head))
            hw_tags.append(f"L{lidx}->lm_head")
        layer_grams[lidx] = compute_reader_gram(readers, hidden_size, dev)
        highways[f"L{lidx}"] = {
            "num_readers": len(readers),
            "targets": ", ".join(hw_tags),
        }

    # Step 3: Build per-module Anchor Nullspace + Connected Free-Wire Init Basis + Neuron Scores!
    plan_modules: Dict[str, Dict[str, Any]] = {}
    for name, mod in mod_map.items():
        mdev = mod.weight.device
        out_d, in_d = mod.weight.shape
        lm = LAYER_RE.search(name)
        lidx = int(lm.group(1)) if lm else -1

        if rank>=in_d:
            raise ValueError("Rank must leave space for protected directions at "+name)
        K_a = torch.cat(act_anchor[name], dim=0).to(
            device=mdev, dtype=torch.float32
        )  # [Ta, in_d]
        K_t = torch.cat(act_tool[name], dim=0).to(
            device=mdev, dtype=torch.float32
        )  # [Tt, in_d]

        # 3a. Anchor-protected orthonormal subspace V_anchor [k_pres, in_d]
        _, S_a, Vh_a = torch.linalg.svd(K_a, full_matrices=False)
        e2 = S_a * S_a
        cum = torch.cumsum(e2, dim=0) / (e2.sum() + 1e-12)
        k_pres = int((cum < anchor_energy_keep).sum().item()) + 1
        k_pres = min(k_pres,Vh_a.shape[0],max_anchor_rank,in_d-rank,
                     int((S_a>S_a[0]*1e-6).sum().item()))
        V_anchor = Vh_a[:k_pres, :].contiguous()  # [k_pres, in_d]

        # 3b. Contrastive per-neuron sensitivity & anchor quietness
        mu_a = K_a.mean(dim=0)
        std_a = K_a.std(dim=0,unbiased=False).clamp_min(1e-4)
        mu_t = K_t.mean(dim=0)
        contrast = (mu_t - mu_a).abs() / std_a  # [in_d]
        quietness = 1.0 / (1.0 + mu_a.abs() + std_a)  # [in_d]

        # 3c. Downstream connected-wire coupling (exact via G_read when writer outputs to residual stream!)
        Gr = layer_grams.get(lidx)
        A_conn: Optional[torch.Tensor] = None
        if Gr is not None and out_d == hidden_size:
            wire_gains, hw_align, A_conn = compute_wire_coupling(
                mod.weight, Gr, top_k=min(48, in_d)
            )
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

        # Null singular vectors can be arbitrary. Joint QR places the protected
        # subspace first, so a rank-deficient trial cannot seed an anchor direction.
        _,sf,vf=torch.linalg.svd(M_blend,full_matrices=False)
        strong=min(rank,int((sf>sf[0]*1e-5).sum()))
        generator=torch.Generator(device=mdev).manual_seed(2026+lidx)
        extra=torch.randn(rank-strong,in_d,device=mdev,generator=generator)
        joint=torch.cat([V_anchor,vf[:strong],extra],dim=0)
        q,_=torch.linalg.qr(joint.double().T,mode="reduced")
        V_init=q.T[k_pres:k_pres+rank].float().contiguous()
        orth_err=float((V_init@V_anchor.T).abs().max())if k_pres else 0.
        if orth_err>2e-5 or not torch.isfinite(V_init).all():
            raise ValueError("Could not separate anchor directions")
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
            "V_anchor": V_anchor.detach().cpu(),  # [k_pres, in_d]
            "V_wire_init": V_init.detach().cpu(),  # [rank, in_d]
            "wire_col_scale": wire_col_scale,  # [in_d]
        }

    elapsed = round(time.time() - t0, 2)
    return {
        "modules": plan_modules,
        "highways": highways,
        "elapsed_s": elapsed,
    }
