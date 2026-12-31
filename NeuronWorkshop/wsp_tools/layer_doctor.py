"""Profile quantization sensitivity and choose per-layer precision within a budget."""

from __future__ import annotations

import collections

import dataclasses


import math


import re


import time

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import torch

import torch.nn as nn

import torch.nn.functional as F

MODE_BITS: Dict[str, float] = {
    "q2": 2.5,
    "q3": 3.5,
    "q4": 4.5,
    "q6": 6.5,
    "q8": 8.5,
    "fp16": 16.0,
    "fp32": 32.0,
}

LAYER_PATTERNS = [
    re.compile(
        "(?:^|\\.)((?:encoder|decoder|model|transformer|backbone|loop|core)\\.(?:layers|blocks|h)\\.(\\d+))(?:\\.|$)"
    ),
    re.compile("(?:^|\\.)((?:layers|blocks|h|layer)\\.(\\d+))(?:\\.|$)"),
]


@torch.no_grad()
def block_quant_dequant(weight: torch.Tensor, mode: str, block_size: int = 32) -> torch.Tensor:
    """Simulate block-32 symmetric weight quantization (or FP16/FP32) without mutating input."""
    if mode == "fp32":
        return weight.float()
    if mode == "fp16":
        return weight.half().to(weight.dtype)
    bits_map = {"q2": 2, "q3": 3, "q4": 4, "q6": 6, "q8": 8}
    if mode not in bits_map:
        raise ValueError(f"Unsupported quant mode: {mode}")
    bits = bits_map[mode]
    qmax = (1 << bits - 1) - 1
    qmin = -qmax - 1 if bits >= 3 else -qmax
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.float().reshape(orig_shape[0], -1)
    rows, cols = w.shape
    pad = -cols % block_size
    if pad:
        w = F.pad(w, (0, pad))
    wb = w.view(rows, -1, block_size)
    max_abs = wb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = max_abs / float(qmax)
    q = torch.clamp(torch.round(wb / scale), qmin, qmax)
    dq = (q * scale).view(rows, -1)[:, :cols].reshape(orig_shape)
    return dq.to(orig_dtype)


def is_quantizable_module(mod: nn.Module) -> bool:
    return (
        isinstance(mod, (nn.Linear, nn.Conv1d, nn.Conv2d))
        and hasattr(mod, "weight")
        and isinstance(mod.weight, torch.Tensor)
        and mod.weight.is_floating_point()
    )


def discover_layer_groups(
    model: nn.Module, include_non_blocks: bool = False
) -> List[Tuple[str, Optional[int], List[Tuple[str, nn.Module]]]]:
    """Group all quantizable Linear/Conv modules by transformer/conformer layer index."""
    buckets: Dict[str, List[Tuple[str, nn.Module]]] = collections.defaultdict(list)
    layer_ids: Dict[str, Optional[int]] = {}
    for name, mod in model.named_modules():
        if not is_quantizable_module(mod):
            continue
        matched_key = None
        matched_idx = None
        for pat in LAYER_PATTERNS:
            m = pat.search(name)
            if m:
                matched_key = m.group(1)
                matched_idx = int(m.group(2))
                break
        if matched_key is None:
            if not include_non_blocks:
                continue
            matched_key = "head_or_misc"
            matched_idx = None
        buckets[matched_key].append((name, mod))
        layer_ids[matched_key] = matched_idx

    def sort_key(k: str) -> Tuple[int, int, str]:
        idx = layer_ids[k]
        return (0 if idx is not None else 1, idx if idx is not None else 999999, k)

    return [(k, layer_ids[k], buckets[k]) for k in sorted(buckets.keys(), key=sort_key)]


@dataclasses.dataclass
class LayerQuantStats:
    name: str
    layer_idx: Optional[int]
    param_count: int
    fp16_mb: float
    loop_count: int
    act_rms: float
    act_peak: float
    awq_proxy: Dict[str, float]
    causal_cost: Dict[str, float]
    top1_agree: Dict[str, float]
    bytes_by_mode: Dict[str, float]


class QuantSensitivityProfiler:
    """Measures true causal per-layer quantization damage on a calibration dataset."""

    def __init__(
        self,
        model: nn.Module,
        forward_fn: Callable[[nn.Module, Any], torch.Tensor],
        task_type: str = "logits",
        modes: Sequence[str] = ("q3", "q4", "q6", "q8", "fp16"),
        block_size: int = 32,
        loop_counts: Optional[Dict[int, int]] = None,
        include_non_blocks: bool = False,
    ):
        self.model = model
        self.forward_fn = forward_fn
        self.task_type = task_type
        self.modes = list(modes)
        self.block_size = block_size
        self.loop_counts = loop_counts or {}
        self.groups = discover_layer_groups(model, include_non_blocks=include_non_blocks)

    @torch.no_grad()
    def _measure_distortion(
        self, refs: List[torch.Tensor], cands: List[torch.Tensor]
    ) -> Tuple[float, float]:
        """Returns (distortion_cost_lower_is_better, secondary_fidelity_higher_is_better)."""
        if self.task_type == "logits":
            kl_sum = 0.0
            agree_sum = 0.0
            n_tok = 0
            for r, c in zip(refs, cands):
                rf = r.float().reshape(-1, r.shape[-1])
                cf = c.float().reshape(-1, c.shape[-1])
                log_p = F.log_softmax(rf, dim=-1)
                p = log_p.exp()
                log_q = F.log_softmax(cf, dim=-1)
                kl = (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)
                kl_sum += float(kl.sum().item())
                agree_sum += float((rf.argmax(dim=-1) == cf.argmax(dim=-1)).float().sum().item())
                n_tok += rf.shape[0]
            return (kl_sum / max(1, n_tok), agree_sum / max(1, n_tok))
        else:
            rel_err_sum = 0.0
            snr_sum = 0.0
            for r, c in zip(refs, cands):
                rf = r.float().reshape(-1)
                cf = c.float().reshape(-1)
                diff = rf - cf
                sig_p = float((rf * rf).mean().item()) + 1e-12
                err_p = float((diff * diff).mean().item())
                rel_err_sum += math.sqrt(err_p / sig_p)
                snr_sum += 10.0 * math.log10(sig_p / (err_p + 1e-12))
            n = max(1, len(refs))
            return (rel_err_sum / n, snr_sum / n)

    @torch.no_grad()
    def profile(self, calib_batches: Sequence[Any], verbose: bool = True) -> List[LayerQuantStats]:
        self.model.eval()
        t0 = time.time()
        act_sq_sum: Dict[str, torch.Tensor] = {}
        act_counts: Dict[str, int] = collections.defaultdict(int)
        act_peaks: Dict[str, float] = collections.defaultdict(float)
        hooks = []

        def make_hook(mname: str):

            def hook(_mod, inp, _out):
                x = inp[0].detach().float()
                flat = x.reshape(-1, x.shape[-1])
                sq = (flat * flat).mean(dim=0).cpu()
                if mname not in act_sq_sum:
                    act_sq_sum[mname] = sq
                else:
                    act_sq_sum[mname] += sq
                act_counts[mname] += 1
                pk = float(flat.abs().amax().item())
                if pk > act_peaks[mname]:
                    act_peaks[mname] = pk

            return hook

        for _, _, mods in self.groups:
            for mname, mod in mods:
                hooks.append(mod.register_forward_hook(make_hook(mname)))
        refs = [self.forward_fn(self.model, b).detach() for b in calib_batches]
        for h in hooks:
            h.remove()
        results: List[LayerQuantStats] = []
        for g_idx, (gname, lidx, mods) in enumerate(self.groups):
            pcount = sum((m.weight.numel() for _, m in mods))
            fp16_mb = pcount * 2.0 / (1024 * 1024)
            lcount = self.loop_counts.get(lidx, 1) if lidx is not None else 1
            rms_vals, peak_vals = ([], [])
            for mname, _ in mods:
                if mname in act_sq_sum and act_counts[mname] > 0:
                    mean_sq = act_sq_sum[mname] / act_counts[mname]
                    rms_vals.append(float(mean_sq.mean().sqrt().item()))
                    peak_vals.append(act_peaks[mname])
            act_rms = float(np.mean(rms_vals)) if rms_vals else 0.0
            act_peak = float(np.max(peak_vals)) if peak_vals else 0.0
            awq_proxy: Dict[str, float] = {}
            causal_cost: Dict[str, float] = {}
            top1_agree: Dict[str, float] = {}
            bytes_by_mode: Dict[str, float] = {}
            originals = [(m, m.weight.data.clone()) for _, m in mods]
            for mode in self.modes:
                bytes_by_mode[mode] = pcount * MODE_BITS[mode] / 8.0 / (1024 * 1024)
                if mode == "fp32":
                    causal_cost[mode] = 0.0
                    top1_agree[mode] = 1.0 if self.task_type == "logits" else 99.9
                    awq_proxy[mode] = 0.0
                    continue
                proxy_err = 0.0
                for (mname, mod), (_, orig_w) in zip(mods, originals):
                    qw = block_quant_dequant(orig_w, mode, self.block_size)
                    mod.weight.data.copy_(qw)
                    if mname in act_sq_sum and act_counts[mname] > 0 and (orig_w.ndim == 2):
                        diff2 = (orig_w.float() - qw.float()).pow(2).mean(dim=0).cpu()
                        in_sq = act_sq_sum[mname] / act_counts[mname]
                        if diff2.shape == in_sq.shape:
                            proxy_err += float((diff2 * in_sq).sum().item())
                cands = [self.forward_fn(self.model, b).detach() for b in calib_batches]
                dist, fid = self._measure_distortion(refs, cands)
                causal_cost[mode] = dist
                top1_agree[mode] = fid
                awq_proxy[mode] = proxy_err * lcount
                for mod, orig_w in originals:
                    mod.weight.data.copy_(orig_w)
            stat = LayerQuantStats(
                name=gname,
                layer_idx=lidx,
                param_count=pcount,
                fp16_mb=fp16_mb,
                loop_count=lcount,
                act_rms=act_rms,
                act_peak=act_peak,
                awq_proxy=awq_proxy,
                causal_cost=causal_cost,
                top1_agree=top1_agree,
                bytes_by_mode=bytes_by_mode,
            )
            results.append(stat)
            if verbose:
                q4c = causal_cost.get("q4", 0.0)
                q8c = causal_cost.get("q8", 0.0)
                q4f = top1_agree.get("q4", 0.0)
                metric_lbl = (
                    f"top1={q4f * 100:5.1f}%" if self.task_type == "logits" else f"SNR={q4f:5.1f}dB"
                )
                print(
                    f"  [{g_idx + 1:2d}/{len(self.groups):2d}] {gname:26s} loop={lcount}x  peak={act_peak:6.1f}  Q4_cost={q4c:.5f} ({metric_lbl})  Q8_cost={q8c:.6f}"
                )
        if verbose:
            print(
                f"LayerDoctor causal profile done in {time.time() - t0:.1f}s ({len(results)} layer groups)."
            )
        return results

    @torch.no_grad()
    def evaluate_plan(
        self, plan: Dict[str, str], calib_batches: Sequence[Any]
    ) -> Tuple[float, float, float]:
        """Apply a complete mixed-precision plan jointly and measure true combined distortion & MB."""
        self.model.eval()
        refs = [self.forward_fn(self.model, b).detach() for b in calib_batches]
        backups = []
        total_mb = 0.0
        for gname, _, mods in self.groups:
            mode = plan.get(gname, "fp16")
            for _, mod in mods:
                backups.append((mod, mod.weight.data.clone()))
                total_mb += mod.weight.numel() * MODE_BITS[mode] / 8.0 / (1024 * 1024)
                if mode != "fp32":
                    mod.weight.data.copy_(
                        block_quant_dequant(mod.weight.data, mode, self.block_size)
                    )
        cands = [self.forward_fn(self.model, b).detach() for b in calib_batches]
        dist, fid = self._measure_distortion(refs, cands)
        for mod, orig_w in backups:
            mod.weight.data.copy_(orig_w)
        return (dist, fid, total_mb)


def solve_mixed_quant(
    stats: Sequence[LayerQuantStats],
    budget_mb: float,
    allowed_modes: Sequence[str] = ("q3", "q4", "q6", "q8", "fp16"),
    step_mb: float = 0.25,
) -> Dict[str, Any]:
    """Exact discrete dynamic-programming knapsack solver:
    Pick one mode per layer to minimize sum(causal_cost) subject to sum(bytes_mb) <= budget_mb.
    """
    ordered_modes = [m for m in allowed_modes if m in MODE_BITS]
    ordered_modes.sort(key=lambda m: MODE_BITS[m])
    min_possible = sum((s.bytes_by_mode[ordered_modes[0]] for s in stats))
    max_possible = sum((s.bytes_by_mode[ordered_modes[-1]] for s in stats))
    eff_budget = max(budget_mb, min_possible + 1e-06)
    cap_units = int(math.ceil(eff_budget / step_mb))
    INF = float("inf")
    n = len(stats)
    dp = [INF] * (cap_units + 1)
    dp[0] = 0.0
    choice: List[List[int]] = [[0] * (cap_units + 1) for _ in range(n)]
    prev_u: List[List[int]] = [[-1] * (cap_units + 1) for _ in range(n)]
    for i, s in enumerate(stats):
        new_dp = [INF] * (cap_units + 1)
        opts = [
            (mi, int(math.ceil(s.bytes_by_mode[m] / step_mb)), s.causal_cost.get(m, 0.0))
            for mi, m in enumerate(ordered_modes)
        ]
        for u in range(cap_units + 1):
            if dp[u] == INF:
                continue
            base_c = dp[u]
            for mi, du, dc in opts:
                nu = u + du
                if nu <= cap_units:
                    cand = base_c + dc
                    if cand < new_dp[nu]:
                        new_dp[nu] = cand
                        choice[i][nu] = mi
                        prev_u[i][nu] = u
        dp = new_dp
    best_u = min(range(cap_units + 1), key=lambda u: dp[u])
    plan: Dict[str, str] = {}
    cur_u = best_u
    for i in range(n - 1, -1, -1):
        mi = choice[i][cur_u]
        plan[stats[i].name] = ordered_modes[mi]
        cur_u = prev_u[i][cur_u]
    used_mb = sum((s.bytes_by_mode[plan[s.name]] for s in stats))
    pred_cost = sum((s.causal_cost[plan[s.name]] for s in stats))
    counts = collections.Counter(plan.values())
    gguf_map = {"q3": "q3_K", "q4": "q4_K", "q6": "q6_K", "q8": "q8_0", "fp16": "f16"}
    majority_mode = counts.most_common(1)[0][0]
    llama_overrides = []
    for s in stats:
        m = plan[s.name]
        if m != majority_mode and s.layer_idx is not None:
            llama_overrides.append(f"--tensor-type blk\\.{s.layer_idx}\\..*={gguf_map.get(m, m)}")
    return {
        "budget_mb": round(budget_mb, 2),
        "used_mb": round(used_mb, 2),
        "min_possible_mb": round(min_possible, 2),
        "max_possible_mb": round(max_possible, 2),
        "predicted_cost": pred_cost,
        "mode_counts": dict(counts),
        "plan": plan,
        "llama_quantize_overrides": llama_overrides,
    }


@dataclasses.dataclass
class LayerCookState:
    name: str
    layer_idx: Optional[int]
    param_count: int
    status: str = "COOKING"
    lr_mult: float = 1.0
    grad_snr: float = 1.0
    rel_velocity: float = 0.0
    anchor_fisher: float = 0.0
    stale_windows: int = 0
    frozen_at_step: Optional[int] = None


class LayerChef:
    """Monitors every layer during training, decides which layers are BAKED (lock/freeze)
    vs. STILL COOKING (keep training / boost LR), and evicts Adam states of frozen layers
    to save VRAM and accelerate steps.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        pin_layers: Sequence[int] = (),
        pin_names: Sequence[str] = (),
        check_every: int = 20,
        min_warmup_steps: int = 40,
        snr_bake_thresh: float = 0.28,
        vel_bake_thresh: float = 0.0015,
        stale_patience: int = 2,
        anchor_lock_quantile: float = 0.85,
        simmer_lr_mult: float = 0.35,
        cook_lr_mult: float = 1.0,
        max_freeze_fraction: float = 0.75,
        enable_val_rollback: bool = False,
    ):
        self.model = model
        self.optimizer = optimizer
        self.check_every = check_every
        self.min_warmup_steps = min_warmup_steps
        self.snr_bake_thresh = snr_bake_thresh
        self.vel_bake_thresh = vel_bake_thresh
        self.stale_patience = stale_patience
        self.anchor_lock_quantile = anchor_lock_quantile
        self.simmer_lr_mult = simmer_lr_mult
        self.cook_lr_mult = cook_lr_mult
        self.max_freeze_fraction = max_freeze_fraction
        self.enable_val_rollback = enable_val_rollback
        self.groups = discover_layer_groups(model, include_non_blocks=False)
        self.pin_layers = set(pin_layers)
        self.pin_names = set(pin_names)
        self.states: Dict[str, LayerCookState] = {}
        self._group_params: Dict[str, List[nn.Parameter]] = {}
        self._grad_vec_sum: Dict[str, List[torch.Tensor]] = {}
        self._grad_norm_sum: Dict[str, float] = {}
        self._grad_steps: Dict[str, int] = {}
        self._snapshots: Dict[str, List[torch.Tensor]] = {}
        self.step_count = 0
        self.history: List[Dict[str, Any]] = []
        for gname, lidx, mods in self.groups:
            params = [p for _, m in mods for p in m.parameters() if p.requires_grad]
            if not params:
                continue
            self._group_params[gname] = params
            pcount = sum((p.numel() for p in params))
            st = LayerCookState(name=gname, layer_idx=lidx, param_count=pcount)
            self.states[gname] = st
            self._reset_window(gname)
            if lidx is not None and lidx in self.pin_layers or gname in self.pin_names:
                self._freeze_group(gname, status="LOCKED", step=0)

    def _reset_window(self, gname: str) -> None:
        params = self._group_params[gname]
        self._grad_vec_sum[gname] = [
            torch.zeros_like(p.data, device="cpu", dtype=torch.float32) for p in params
        ]
        self._grad_norm_sum[gname] = 0.0
        self._grad_steps[gname] = 0
        self._snapshots[gname] = [p.data.detach().cpu().float().clone() for p in params]

    def _freeze_group(self, gname: str, status: str, step: int) -> None:
        st = self.states[gname]
        st.status = status
        st.lr_mult = 0.0
        st.frozen_at_step = step
        for p in self._group_params[gname]:
            p.requires_grad_(False)
            p.grad = None
            if self.optimizer is not None and p in self.optimizer.state:
                del self.optimizer.state[p]

    def _thaw_group(self, gname: str) -> None:
        st = self.states[gname]
        st.status = "COOKING"
        st.lr_mult = self.cook_lr_mult
        st.stale_windows = 0
        st.frozen_at_step = None
        for p in self._group_params[gname]:
            p.requires_grad_(True)
        self._reset_window(gname)

    def measure_anchor_fisher(
        self,
        anchor_loss_fn: Callable[[nn.Module], torch.Tensor],
        num_batches: int = 4,
        lock_top_fragile: bool = True,
    ) -> Dict[str, float]:
        """Compute per-layer diagonal Fisher importance on anchor/general data.
        Optionally locks the most forgetting-sensitive core layers as DO NOT TOUCH.
        """
        was_training = self.model.training
        self.model.eval()
        fisher_acc: Dict[str, float] = {g: 0.0 for g in self.states}
        prev_req = {p: p.requires_grad for g in self._group_params.values() for p in g}
        for p in prev_req:
            p.requires_grad_(True)
        for _ in range(num_batches):
            self.model.zero_grad(set_to_none=True)
            loss = anchor_loss_fn(self.model)
            loss.backward()
            for gname, params in self._group_params.items():
                fval = 0.0
                n_el = 0
                for p in params:
                    if p.grad is not None:
                        fval += float((p.grad.detach().float() ** 2).sum().item())
                        n_el += p.numel()
                fisher_acc[gname] += fval / max(1, n_el)
        self.model.zero_grad(set_to_none=True)
        for p, rq in prev_req.items():
            p.requires_grad_(rq)
        if was_training:
            self.model.train()
        for gname in self.states:
            self.states[gname].anchor_fisher = fisher_acc[gname] / max(1, num_batches)
        if lock_top_fragile and self.states:
            vals = np.array([s.anchor_fisher for s in self.states.values()], dtype=np.float64)
            thresh = float(np.quantile(vals, self.anchor_lock_quantile))
            for gname, st in self.states.items():
                if st.status == "COOKING" and st.anchor_fisher >= thresh and (thresh > 0.0):
                    self._freeze_group(gname, status="LOCKED", step=self.step_count)
        return {g: s.anchor_fisher for g, s in self.states.items()}

    @torch.no_grad()
    def before_optimizer_step(self) -> None:
        """Call right after loss.backward() and before optimizer.step().
        Accumulates gradient SNR stats and scales per-layer gradients by lr_mult.
        """
        for gname, st in self.states.items():
            if st.status in ("LOCKED", "BAKED"):
                continue
            params = self._group_params[gname]
            sq_norm = 0.0
            for idx, p in enumerate(params):
                if p.grad is None:
                    continue
                g_cpu = p.grad.detach().cpu().float()
                self._grad_vec_sum[gname][idx].add_(g_cpu)
                sq_norm += float((g_cpu * g_cpu).sum().item())
                if st.lr_mult != 1.0:
                    p.grad.mul_(st.lr_mult)
            if sq_norm > 0.0:
                self._grad_norm_sum[gname] += math.sqrt(sq_norm)
                self._grad_steps[gname] += 1

    @torch.no_grad()
    def after_optimizer_step(
        self, val_loss_fn: Optional[Callable[[nn.Module], float]] = None, verbose: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Call right after optimizer.step(). Periodically evaluates every layer and freezes BAKED ones."""
        self.step_count += 1
        if self.step_count % self.check_every != 0:
            return None
        total_groups = max(1, len(self.states))
        frozen_now = sum((1 for s in self.states.values() if s.status in ("LOCKED", "BAKED")))
        max_frozen = int(math.floor(total_groups * self.max_freeze_fraction))
        base_val = (
            val_loss_fn(self.model)
            if val_loss_fn is not None and self.enable_val_rollback
            else None
        )
        events: List[str] = []
        for gname, st in self.states.items():
            if st.status in ("LOCKED", "BAKED"):
                continue
            steps = self._grad_steps[gname]
            if steps == 0:
                continue
            vec_sq = sum((float((v * v).sum().item()) for v in self._grad_vec_sum[gname]))
            snr = math.sqrt(vec_sq) / (self._grad_norm_sum[gname] + 1e-12)
            st.grad_snr = snr
            delta_sq = 0.0
            base_sq = 0.0
            for p, snap in zip(self._group_params[gname], self._snapshots[gname]):
                cur = p.data.detach().cpu().float()
                d = cur - snap
                delta_sq += float((d * d).sum().item())
                base_sq += float((snap * snap).sum().item())
            rel_vel = math.sqrt(delta_sq) / (math.sqrt(base_sq) + 1e-12)
            st.rel_velocity = rel_vel
            rolled_back = False
            if (
                base_val is not None
                and self.step_count >= self.min_warmup_steps
                and (frozen_now < max_frozen)
            ):
                cur_weights = [p.data.clone() for p in self._group_params[gname]]
                for p, snap in zip(self._group_params[gname], self._snapshots[gname]):
                    p.data.copy_(snap.to(p.device, dtype=p.dtype))
                reverted_val = val_loss_fn(self.model)
                if reverted_val < base_val - 0.0001:
                    self._freeze_group(gname, status="BAKED", step=self.step_count)
                    frozen_now += 1
                    rolled_back = True
                    events.append(f"ROLLBACK+BAKE {gname} (val {base_val:.4f}->{reverted_val:.4f})")
                else:
                    for p, cw in zip(self._group_params[gname], cur_weights):
                        p.data.copy_(cw)
            if not rolled_back:
                is_stale = snr < self.snr_bake_thresh or rel_vel < self.vel_bake_thresh
                if is_stale:
                    st.stale_windows += 1
                else:
                    st.stale_windows = 0
                if (
                    self.step_count >= self.min_warmup_steps
                    and st.stale_windows >= self.stale_patience
                    and (frozen_now < max_frozen)
                ):
                    self._freeze_group(gname, status="BAKED", step=self.step_count)
                    frozen_now += 1
                    events.append(f"BAKED {gname} (snr={snr:.2f}, vel={rel_vel:.2e})")
                elif st.stale_windows == 1 or snr < self.snr_bake_thresh * 1.4:
                    st.status = "SIMMER"
                    st.lr_mult = self.simmer_lr_mult
                else:
                    st.status = "COOKING"
                    st.lr_mult = self.cook_lr_mult
            self._reset_window(gname)
        counts = collections.Counter((s.status for s in self.states.values()))
        trainable_params = sum(
            (s.param_count for s in self.states.values() if s.status not in ("LOCKED", "BAKED"))
        )
        total_params = sum((s.param_count for s in self.states.values()))
        active_pct = 100.0 * trainable_params / max(1, total_params)
        snap_record = {
            "step": self.step_count,
            "counts": dict(counts),
            "active_param_pct": round(active_pct, 1),
            "events": events,
            "layers": {
                g: {
                    "status": s.status,
                    "snr": round(s.grad_snr, 3),
                    "vel": round(s.rel_velocity, 6),
                    "fisher": round(s.anchor_fisher, 8),
                    "lr_mult": s.lr_mult,
                }
                for g, s in self.states.items()
            },
        }
        self.history.append(snap_record)
        if verbose:
            ev_str = " | ".join(events) if events else "steady"
            print(
                f"  [LayerChef step={self.step_count:4d}] COOK={counts['COOKING']} SIMMER={counts['SIMMER']} BAKED={counts['BAKED']} LOCK={counts['LOCKED']} (active={active_pct:5.1f}%) :: {ev_str}"
            )
        return snap_record

    def summary_table(self) -> str:
        lines = [
            f"{'Layer':28s} {'Status':8s} {'LRx':>4s} {'GradSNR':>8s} {'RelVel':>10s} {'AnchorF':>10s} {'Frozen@':>8s}",
            "-" * 82,
        ]
        for s in self.states.values():
            f_step = str(s.frozen_at_step) if s.frozen_at_step is not None else "-"
            lines.append(
                f"{s.name:28s} {s.status:8s} {s.lr_mult:4.2f} {s.grad_snr:8.3f} {s.rel_velocity:10.2e} {s.anchor_fisher:10.2e} {f_step:>8s}"
            )
        return "\n".join(lines)
