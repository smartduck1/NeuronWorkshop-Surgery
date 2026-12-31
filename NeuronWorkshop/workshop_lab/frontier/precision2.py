"""Repair projections onto an orthonormal basis on the actual storage grid. No in-place writes."""
from __future__ import annotations
import torch
from wsp_tools.wsp_factors import orth_error
from wsp_tools.wsp_precision import refine_rows

@torch.inference_mode()
def repair(stored, q, budget=0.0025, steps=256):
    """Solve on nested supports, then greedily polish in the stored dtype."""
    if stored.ndim != 2 or q.ndim != 2 or q.shape[0] != stored.shape[1] or (not q.shape[1]) or (q.shape[1] >= q.shape[0]) or (not len(stored)) or (stored.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)) or (not torch.isfinite(stored).all()) or (not torch.isfinite(q).all()) or (not 0 < budget <= 0.1) or (steps < 0):
        raise ValueError('Need finite compatible rows, tall basis and valid budget')
    if type(steps)is not int:raise ValueError("Provide integer steps")
    dst=stored.device
    if dst.type=="mps":stored=stored.cpu()
    q = q.to(device=stored.device,dtype=torch.double)
    if orth_error(q) > 1e-05:
        raise ValueError('Nonorthogonal ports')
    orig = stored.double()
    n = orig.norm(dim=1).clamp_min(1e-30)

    def peak(x):
        return (x @ q).abs().amax(1) / x.norm(dim=1).clamp_min(1e-30)
    current = orig
    best = refine_rows(stored, q, row_budget=budget).double()
    initial = best.clone()
    low = peak(best)

    def consider(x):
        nonlocal best, low
        score = peak(x)
        use = (score < low) & ((x - orig).norm(dim=1) <= budget * n)
        best = torch.where(use[:, None], x, best)
        low = torch.where(use, score, low)
    width, rank = q.shape
    for m in sorted({max(rank + 1, round(f * width)) for f in (1.0, 0.7, 0.48, 0.33, 0.23, 0.17, 0.145, 0.132, 0.125, 0.12, 0.115)}, reverse=True):
        idx = current.abs().topk(m, dim=1, largest=False).indices
        part = q[idx]
        gram = part.transpose(1, 2) @ part
        gram.diagonal(dim1=-2, dim2=-1).add_(1e-10)
        coeff = torch.cholesky_solve((current @ q).unsqueeze(-1), torch.linalg.cholesky(gram))
        val = (current.gather(1, idx) - (part @ coeff).squeeze(-1)).to(stored.dtype).double()
        trial = current.scatter(1, idx, val)
        current = torch.where(((trial - orig).norm(dim=1) <= budget * n)[:, None], trial, current)
        consider(current)
    coarse = best.clone()
    current = coarse
    diagonal = q.square().sum(1).clamp_min(1e-20)
    for i in range(steps):
        grad = current @ q @ q.T
        delta = (current - grad / diagonal).to(stored.dtype).double() - current
        loss = delta * (2 * grad + delta * diagonal)
        change, index = loss.min(1, keepdim=True)
        if (change >= 0).all():
            break
        d = torch.where(change < 0, delta.gather(1, index), 0.0)
        trial = current.scatter_add(1, index, d)
        current = torch.where(((trial - orig).norm(dim=1) <= budget * n)[:, None], trial, current)
        consider(current)
    rec = {k: float(peak(t).max()) for k, t in [('before', orig), ('feedback', initial), ('multiscale', coarse), ('after', best)]}
    rec['max_row_drift'] = float(((best - orig).norm(dim=1) / n).max())
    return (best.to(device=dst,dtype=stored.dtype).contiguous(), rec)

__all__ = ['repair']
