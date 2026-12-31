"""Combine conditional evidence in a compact causal model."""

from __future__ import annotations

import math


from typing import Dict, List, Optional, Sequence, Tuple

import torch

import torch.nn as nn

from .wsp_fastweights import InLoopFastWeightBlock


class BayesianCausalEngine(nn.Module):
    """Unified Log-Odds Bayesian Belief Network + Structural Causal `do(X=x)` Engine."""

    def __init__(self, hidden_size: int = 2304):
        super().__init__()
        self.belief_fw = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=8)
        self._hypotheses: List[str] = []

    def reset_beliefs(self) -> None:
        self.belief_fw.reset_fast_weights()
        self._hypotheses.clear()

    @torch.no_grad()
    def set_prior(self, name: str, prob: float) -> float:
        """Initialize hypothesis `name` with prior probability `prob in (0, 1)` in log-odds Fast Weights."""
        p = min(1.0 - 1e-12, max(1e-12, float(prob)))
        log_odds = math.log(p / (1.0 - p))
        nm = name.strip().lower()
        k = self.belief_fw._key_for_var(nm)
        v = torch.zeros(8, dtype=torch.float64, device=self.belief_fw.W_fast.device)
        v[0] = log_odds
        v[1] = log_odds
        v[2] = 0.0
        self.belief_fw.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        if nm not in self._hypotheses:
            self._hypotheses.append(nm)
        return p

    @torch.no_grad()
    def update_evidence(
        self, name: str, p_e_given_h: float, p_e_given_not_h: float
    ) -> Dict[str, float]:
        """Exact sequential Bayes update in log-odds space: `lo <- lo + ln(P(E|H) / P(E|~H))`."""
        nm = name.strip().lower()
        k = self.belief_fw._key_for_var(nm)
        v = self.belief_fw.fast_read(k).clone()
        lr = max(1e-12, float(p_e_given_h)) / max(1e-12, float(p_e_given_not_h))
        v[0] = v[0] + math.log(lr)
        v[2] = v[2] + 1.0
        self.belief_fw.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        lo = float(v[0].item())
        post = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lo))))
        return {"posterior": post, "log_odds": lo, "evidence_count": int(round(float(v[2].item())))}

    @torch.no_grad()
    def multi_hypothesis_posterior(
        self, priors: Dict[str, float], likelihoods: Sequence[Dict[str, float]]
    ) -> Dict[str, float]:
        """Exact multi-class Bayesian posterior over mutually exclusive hypotheses."""
        names = list(priors.keys())
        dev = self.belief_fw.W_fast.device
        log_p = torch.tensor(
            [math.log(max(1e-15, priors[n])) for n in names], dtype=torch.float64, device=dev
        )
        for ev in likelihoods:
            ll = torch.tensor(
                [math.log(max(1e-15, ev[n])) for n in names], dtype=torch.float64, device=dev
            )
            log_p = log_p + ll
        probs = torch.softmax(log_p, dim=0)
        return {n: round(float(probs[i].item()), 6) for i, n in enumerate(names)}

    @torch.no_grad()
    def solve_scm(
        self,
        nodes: Sequence[str],
        edges: Sequence[Tuple[str, str, float]],
        exogenous: Dict[str, float],
        interventions: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Exact Structural Causal Model solver with Pearl `do(X = x)` graph surgery!

        `edges`: list of `(parent, child, weight)` defining `X_child = sum(w * X_parent) + U_child`.
        `interventions`: `{node: forced_value}` -> severs all incoming edges to `node` and fixes its value!
        """
        dev = self.belief_fw.W_fast.device
        idx = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)
        B = torch.zeros((N, N), dtype=torch.float64, device=dev)
        U = torch.zeros(N, dtype=torch.float64, device=dev)
        for p, c, w in edges:
            B[idx[c], idx[p]] = float(w)
        for n, uval in exogenous.items():
            U[idx[n]] = float(uval)
        if interventions:
            for n, val in interventions.items():
                j = idx[n]
                B[j, :] = 0.0
                U[j] = float(val)
        X = U.clone()
        for _ in range(N):
            X_next = torch.mv(B, X) + U
            if torch.allclose(X_next, X, atol=1e-12):
                X = X_next
                break
            X = X_next
        return {n: round(float(X[idx[n]].item()), 6) for n in nodes}

    @torch.no_grad()
    def counterfactual(
        self,
        nodes: Sequence[str],
        edges: Sequence[Tuple[str, str, float]],
        observed: Dict[str, float],
        interventions: Dict[str, float],
    ) -> Dict[str, float]:
        """Pearl's 3-Step Counterfactual Engine:
        1. Abduction  : infer exact exogenous noise `U = X_obs - B @ X_obs`
        2. Action     : apply `do(interventions)` graph surgery
        3. Prediction : propagate counterfactual values through the mutilated DAG!
        """
        dev = self.belief_fw.W_fast.device
        idx = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)
        B = torch.zeros((N, N), dtype=torch.float64, device=dev)
        for p, c, w in edges:
            B[idx[c], idx[p]] = float(w)
        X_obs = torch.tensor([float(observed[n]) for n in nodes], dtype=torch.float64, device=dev)
        U_inferred = X_obs - torch.mv(B, X_obs)
        u_dict = {n: float(U_inferred[idx[n]].item()) for n in nodes}
        return self.solve_scm(nodes, edges, exogenous=u_dict, interventions=interventions)
