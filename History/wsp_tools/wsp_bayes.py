"""Bayesian Belief & Causal Intervention Engine in Weight Space (wsp_bayes.py).

Gives Inkling-2-Mini calibrated probabilistic reasoning and causal counterfactuals inside
its 3x inner loop using active Fast Weights (`InLoopFastWeightBlock`) & linear structural
equation matrices:

  1. Exact Log-Odds Bayesian Belief Updater (`BayesianFastWeightBeliefs`):
     - Stores hypotheses in active plastic Fast Weights (`W_fast`) in **log-odds space**:
           log_odds_post = log_odds_prior + sum_i log( P(E_i | H) / P(E_i | ~H) )
     - Because Bayes' rule is EXACT linear addition in log-odds space, sequential evidence
       updates never drift, never overflow, and generalize to arbitrary multi-hypothesis
       soft-normalized posteriors `softmax(log_prior + sum_i log_likelihood_i)`!
  2. Structural Causal DAG & `do(X = x)` Intervention / Counterfactual Engine (`CausalDAGEngine`):
     - Represents a linear/nonlinear Structural Causal Model (SCM) as a strict lower-triangular
       weight matrix `B [N x N]` + exogenous noise `U [N]` (`X = B @ X + U`, solved in
       `<= N` looped matrix passes!).
     - **`do(X_k = val)` Graph Surgery:** zeroes row `k` of `B` (`B_do[k, :] = 0`, severing
       all incoming causal parents!) and clamps `U_do[k] = val` — computing exact interventional
       and Pearl 3-step counterfactual queries (Abduction -> Action -> Prediction)!

Usage:
    python wsp_tools/wsp_bayes.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.wsp_fastweights import InLoopFastWeightBlock

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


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
        v[0] = log_odds          # current log-odds
        v[1] = log_odds          # original prior log-odds
        v[2] = 0.0               # evidence count
        self.belief_fw.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        if nm not in self._hypotheses:
            self._hypotheses.append(nm)
        return p

    @torch.no_grad()
    def update_evidence(self, name: str, p_e_given_h: float, p_e_given_not_h: float) -> Dict[str, float]:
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
        self,
        priors: Dict[str, float],
        likelihoods: Sequence[Dict[str, float]],
    ) -> Dict[str, float]:
        """Exact multi-class Bayesian posterior over mutually exclusive hypotheses."""
        names = list(priors.keys())
        dev = self.belief_fw.W_fast.device
        log_p = torch.tensor([math.log(max(1e-15, priors[n])) for n in names], dtype=torch.float64, device=dev)
        for ev in likelihoods:
            ll = torch.tensor([math.log(max(1e-15, ev[n])) for n in names], dtype=torch.float64, device=dev)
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

        # Pearl do-calculus graph surgery!
        if interventions:
            for n, val in interventions.items():
                j = idx[n]
                B[j, :] = 0.0   # sever ALL incoming causal arrows into intervened node!
                U[j] = float(val)

        # Exact looped propagation `X <- B @ X + U` (converges in <= N steps for any DAG!)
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


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Bayesian Belief & Causal Intervention Engine Verification ({device}) ===")
    eng = BayesianCausalEngine(hidden_size=256).to(device)

    # 1. Classic medical base-rate Bayes test (1% prevalence, 99% sens, 5% false positive -> exact 16.6667%, then 2nd test -> 79.8387%!)
    eng.reset_beliefs()
    eng.set_prior("disease", 0.01)
    r1 = eng.update_evidence("disease", p_e_given_h=0.99, p_e_given_not_h=0.05)
    r2 = eng.update_evidence("disease", p_e_given_h=0.99, p_e_given_not_h=0.05)
    exp1 = (0.01 * 0.99) / (0.01 * 0.99 + 0.99 * 0.05)  # 1/6 = 0.166667
    exp2 = (exp1 * 0.99) / (exp1 * 0.99 + (1 - exp1) * 0.05)  # 0.798387
    ok_b1 = abs(r1["posterior"] - exp1) < 1e-6 and abs(r2["posterior"] - exp2) < 1e-6
    print(f"  [1] Sequential Log-Odds Bayes: 1st test={100*r1['posterior']:.3f}% (exp {100*exp1:.3f}%), "
          f"2nd test={100*r2['posterior']:.3f}% (exp {100*exp2:.3f}%) {'OK' if ok_b1 else 'FAIL'}")

    # 2. Multi-hypothesis posterior (3 urns)
    mp = eng.multi_hypothesis_posterior(
        priors={"A": 0.5, "B": 0.3, "C": 0.2},
        likelihoods=[{"A": 0.2, "B": 0.6, "C": 0.9}, {"A": 0.2, "B": 0.6, "C": 0.9}],
    )
    ok_b2 = abs(sum(mp.values()) - 1.0) < 1e-5 and mp["C"] > mp["B"] > mp["A"]
    print(f"  [2] Multi-Hypothesis Posterior: {mp} {'OK' if ok_b2 else 'FAIL'}")

    # 3. Structural Causal Model + Pearl `do()` + 3-Step Counterfactual!
    # DAG: Rain -> Wet -> Slippery, Rain -> Traffic; observed: Rain=1, Wet=2.5 (U_wet=0.5), Slippery=6.0 (U_slip=1.0), Traffic=3.0 (U_traf=0)
    nodes = ["Rain", "Wet", "Slippery", "Traffic"]
    edges = [("Rain", "Wet", 2.0), ("Wet", "Slippery", 2.0), ("Rain", "Traffic", 3.0)]
    obs = {"Rain": 1.0, "Wet": 2.5, "Slippery": 6.0, "Traffic": 3.0}
    # Counterfactual: "What if we had intervened do(Wet = 0.0) (covered the sidewalk)?"
    # Traffic STILL stays 3.0 (Rain not changed!), while Slippery drops from 6.0 -> 1.0 (only U_slip remains)!
    cf = eng.counterfactual(nodes, edges, observed=obs, interventions={"Wet": 0.0})
    ok_cf = abs(cf["Traffic"] - 3.0) < 1e-6 and abs(cf["Slippery"] - 1.0) < 1e-6 and abs(cf["Rain"] - 1.0) < 1e-6
    print(f"  [3] Pearl Counterfactual do(Wet=0): {cf} (Traffic stays 3.0, Slippery 6.0->1.0) {'OK' if ok_cf else 'FAIL'}")

    return ok_b1 and ok_b2 and ok_cf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
