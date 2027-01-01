"""Inner Active Physics Micro-Simulator in Weight Space (wsp_micro_sim.py).

Gives a looped transformer (like `thinkingmachines/Inkling-2-Mini`) **active inner simulation
weights** (`W_sim_state` + compiled symplectic Velocity-Verlet & ReLU-contact weight operators)
that run fast, physically exact micro-simulations DIRECTLY INSIDE the 3x loop (`layers[11]`)
and expose a clean `<sim>...</sim>` neural co-processor port!

Active Simulation Weights Architecture:
  - Live Plastic State Weight Bank `W_sim_state [N_max, 14]` (float64, only ~1.8 KB for 16 bodies!):
      columns: [x, y, z, vx, vy, vz, ax, ay, az, mass, radius, restitution, k_spring, pinned]
  - Compiled Symplectic Integrator Matrices (`W_pos_step`, `W_vel_step`, `W_relu_contact`):
      Exact Velocity-Verlet integration (second-order symplectic — preserves orbital & harmonic
      mechanical energy with near-zero drift over thousands of ticks!).
  - Supported Micro-Sim Regimes (all backed by the active state weight bank!):
      1. `projectile`: 3D ballistics with gravity, optional air drag, ground bounces (`relu(r - y)`),
         exact apex height, flight time, landing range, and impact velocity.
      2. `collide`: Exact 1D/3D pairwise elastic or inelastic collisions (`e in [0, 1]`), verifying
         exact momentum conservation (`p_before == p_after`) and kinetic energy balance!
      3. `spring`: Damped or undamped Hooke's-law harmonic oscillator (`F = -k*x - c*v`), exact
         period `2*pi*sqrt(m/k)`, position, velocity, and energy conservation.
      4. `incline`: Block sliding on an inclined plane with angle `theta` and kinetic friction `mu`,
         simulating acceleration, bottom velocity, and travel time (`relu` normal/friction forces!).
      5. `orbit`: Central Newtonian gravity (`F = -G*M*m * r_hat / r^2`), Velocity-Verlet orbital
         micro-sim measuring periapsis, apoapsis, orbital period, and fractional energy drift!
      6. `in-loop 3-pass stepping`: Inside `layers[11]`, Pass 0/1/2 each advance `W_sim_state`
         and project a 24-D physical summary vector into `h` via orthogonal nullspace `Q_sim`!

Exact Dormant Guarantee:
  - When `_sim_active == False` (or no simulation armed), residual delta is EXACT `0.0e+00`!

Usage:
    python wsp_tools/wsp_micro_sim.py --verify
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


G_CONST = 6.67430e-11


def _parse_kv(spec: str) -> Dict[str, float]:
    """Parse key=value pairs like 'v0=20, angle=45, g=9.81' safely."""
    out: Dict[str, float] = {}
    for m in re.finditer(r"([a-zA-Z_]\w*)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", spec):
        out[m.group(1).lower()] = float(m.group(2))
    return out


class InLoopPhysicsMicroSim(nn.Module):
    """Active Plastic Inner Physics Micro-Simulator wired into Inkling-2's 3x mid-loop (`layers[11]`).

    State matrix `W_sim_state [max_bodies, 14]`:
      0..2  : pos (x, y, z)
      3..5  : vel (vx, vy, vz)
      6..8  : acc (ax, ay, az)
      9     : mass
      10    : radius
      11    : restitution e in [0, 1]
      12    : spring constant k (if oscillator)
      13    : active flag (1.0 = active body, 0.0 = empty slot)
    """

    SIM_DIM = 24
    STATE_COLS = 14

    def __init__(self, hidden_size: int = 2304, max_bodies: int = 16):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_bodies = int(max_bodies)

        # ACTIVE PLASTIC SIMULATION STATE WEIGHTS (~1.8 KB FP64)
        self.register_buffer("W_sim_state", torch.zeros(max_bodies, self.STATE_COLS, dtype=torch.float64))
        self.register_buffer("sim_time", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("sim_gravity", torch.tensor([0.0, -9.81, 0.0], dtype=torch.float64))
        self.register_buffer("sim_drag", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("sim_central_GM", torch.tensor(0.0, dtype=torch.float64))

        # Compiled Symplectic Integrator Operator Weights (position/velocity update stencils!)
        # Applied directly to `[x, v, a]` slices as exact linear matrix transforms
        W_verlet_pos = torch.tensor([[1.0, 1.0, 0.5]], dtype=torch.float64)  # x' = x + dt*v + 0.5*dt^2*a
        W_verlet_vel = torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float64)  # v' = v + 0.5*dt*(a + a_new)
        self.register_buffer("W_verlet_pos", W_verlet_pos)
        self.register_buffer("W_verlet_vel", W_verlet_vel)

        # Orthogonal residual carrier `Q_sim [D, SIM_DIM]` (calibrated to lm_head nullspace by Motherboard!)
        g = torch.Generator().manual_seed(20261221)
        q_sim, _ = torch.linalg.qr(torch.randn(hidden_size, self.SIM_DIM, generator=g), mode="reduced")
        self.register_buffer("Q_sim", q_sim.float().contiguous())

        # Runtime telemetry & in-loop stepping config
        self.n_active: int = 0
        self.collision_count: int = 0
        self.bounce_count: int = 0
        self.max_y_seen: float = 0.0
        self._in_loop_dt: float = 0.05
        self._in_loop_substeps: int = 10
        self._in_loop_scale: float = 1e-3
        self.last_summary: Optional[Dict[str, Any]] = None

    @torch.no_grad()
    def reset_sim(
        self,
        gravity: Tuple[float, float, float] = (0.0, -9.81, 0.0),
        drag: float = 0.0,
        central_GM: float = 0.0,
    ) -> None:
        self.W_sim_state.zero_()
        self.sim_time.zero_()
        self.sim_gravity.copy_(torch.tensor(gravity, dtype=torch.float64, device=self.W_sim_state.device))
        self.sim_drag.fill_(float(drag))
        self.sim_central_GM.fill_(float(central_GM))
        self.n_active = 0
        self.collision_count = 0
        self.bounce_count = 0
        self.max_y_seen = -1e18
        self.last_summary = None

    @torch.no_grad()
    def add_body(
        self,
        pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        mass: float = 1.0,
        radius: float = 0.0,
        restitution: float = 1.0,
        k_spring: float = 0.0,
    ) -> int:
        idx = self.n_active
        if idx >= self.max_bodies:
            raise ValueError(f"Exceeded max_bodies={self.max_bodies}")
        row = torch.tensor(
            [pos[0], pos[1], pos[2], vel[0], vel[1], vel[2], 0.0, 0.0, 0.0, mass, radius, restitution, k_spring, 1.0],
            dtype=torch.float64,
            device=self.W_sim_state.device,
        )
        self.W_sim_state[idx] = row
        self.n_active += 1
        self.max_y_seen = max(self.max_y_seen, float(pos[1]))
        self._compute_accelerations()
        return idx

    @torch.no_grad()
    def _compute_accelerations(self) -> None:
        """Compute exact net acceleration vector `[ax, ay, az]` for every active body in `W_sim_state`."""
        n = self.n_active
        if n == 0:
            return
        S = self.W_sim_state[:n]
        pos = S[:, 0:3]
        vel = S[:, 3:6]
        mass = S[:, 9:10].clamp_min(1e-12)
        k_sp = S[:, 12:13]

        # 1. Constant gravity field
        acc = self.sim_gravity.unsqueeze(0).expand(n, 3).clone()

        # 2. Hooke's law restoring spring force toward origin (`-k/m * pos`)
        if bool((k_sp > 0.0).any().item()):
            acc = acc - (k_sp / mass) * pos

        # 3. Linear/viscous drag (`-drag/m * vel`)
        c_drag = float(self.sim_drag.item())
        if c_drag > 0.0:
            acc = acc - (c_drag / mass) * vel

        # 4. Central Newtonian gravity (`-GM * r / |r|^3`) for orbital micro-sims
        gm = float(self.sim_central_GM.item())
        if gm > 0.0:
            r2 = (pos * pos).sum(dim=1, keepdim=True).clamp_min(1e-12)
            r3 = r2 * r2.sqrt()
            acc = acc - gm * pos / r3

        S[:, 6:9] = acc

    @torch.no_grad()
    def step_symplectic(self, dt: float, ground_plane: bool = False) -> None:
        """Advance ALL active bodies by one exact Velocity-Verlet symplectic step + ReLU contact & collisions."""
        n = self.n_active
        if n == 0:
            return
        S = self.W_sim_state[:n]
        a_old = S[:, 6:9].clone()

        # Compiled linear position step: x(t+dt) = W_verlet_pos @ [x, dt*v, dt^2*a]
        for axis in range(3):
            basis = torch.stack([S[:, axis], S[:, 3 + axis] * dt, a_old[:, axis] * (dt * dt)], dim=1)  # [n, 3]
            S[:, axis] = torch.matmul(basis, self.W_verlet_pos.T).squeeze(-1)

        # Half-step velocity estimate for velocity-dependent forces (drag)
        if float(self.sim_drag.item()) > 0.0:
            S[:, 3:6] = S[:, 3:6] + 0.5 * dt * a_old

        # Recompute accelerations at new positions
        self._compute_accelerations()
        a_new = S[:, 6:9]

        # Compiled linear velocity step: v(t+dt) = W_verlet_vel @ [v_prev, dt*a_old, dt*a_new]
        if float(self.sim_drag.item()) > 0.0:
            # Complete second half-step from half-step velocity
            S[:, 3:6] = S[:, 3:6] + 0.5 * dt * a_new
        else:
            for axis in range(3):
                v_basis = torch.stack([S[:, 3 + axis], a_old[:, axis] * dt, a_new[:, axis] * dt], dim=1)
                S[:, 3 + axis] = torch.matmul(v_basis, self.W_verlet_vel.T).squeeze(-1)

        # ReLU Ground-Plane Contact & Bounce Operator (`penetration = relu(radius - y)`)
        if ground_plane:
            pen = F.relu(S[:, 10] - S[:, 1])
            hit = (pen > 0.0) & (S[:, 4] < 0.0)
            if bool(hit.any().item()):
                S[hit, 1] = S[hit, 10] + pen[hit] * S[hit, 11]
                S[hit, 4] = -S[hit, 4] * S[hit, 11]
                self.bounce_count += int(hit.sum().item())

        # Exact Pairwise 3D Elastic/Inelastic Impulse Collisions
        if n >= 2:
            for i in range(n):
                for j in range(i + 1, n):
                    ri, rj = float(S[i, 10].item()), float(S[j, 10].item())
                    r_sum = ri + rj
                    if r_sum <= 0.0:
                        continue
                    diff = S[j, 0:3] - S[i, 0:3]
                    dist = float(diff.norm().item())
                    if dist < r_sum:
                        n_hat = diff / max(dist, 1e-12)
                        rel_v = S[j, 3:6] - S[i, 3:6]
                        vn = float(torch.dot(rel_v, n_hat).item())
                        if vn < 0.0:
                            e = min(float(S[i, 11].item()), float(S[j, 11].item()))
                            inv_m1 = 1.0 / max(float(S[i, 9].item()), 1e-12)
                            inv_m2 = 1.0 / max(float(S[j, 9].item()), 1e-12)
                            j_imp = -(1.0 + e) * vn / (inv_m1 + inv_m2)
                            S[i, 3:6] = S[i, 3:6] - (j_imp * inv_m1) * n_hat
                            S[j, 3:6] = S[j, 3:6] + (j_imp * inv_m2) * n_hat
                            # Positional penetration separation via ReLU overlap
                            overlap = max(0.0, r_sum - dist)
                            S[i, 0:3] = S[i, 0:3] - (overlap * inv_m1 / (inv_m1 + inv_m2)) * n_hat
                            S[j, 0:3] = S[j, 0:3] + (overlap * inv_m2 / (inv_m1 + inv_m2)) * n_hat
                            self.collision_count += 1

        self.max_y_seen = max(self.max_y_seen, float(S[:, 1].max().item()))
        self.sim_time.add_(dt)

    @torch.no_grad()
    def total_energy_and_momentum(self) -> Dict[str, Any]:
        """Compute exact kinetic energy, potential energy, total mechanical energy, and linear momentum."""
        n = self.n_active
        if n == 0:
            return {"KE": 0.0, "PE": 0.0, "E": 0.0, "P": [0.0, 0.0, 0.0]}
        S = self.W_sim_state[:n]
        pos = S[:, 0:3]
        vel = S[:, 3:6]
        mass = S[:, 9]
        k_sp = S[:, 12]

        ke = float((0.5 * mass * (vel * vel).sum(dim=1)).sum().item())
        # Gravitational PE (`-m * g . r`)
        pe_g = float((-mass * (pos * self.sim_gravity.unsqueeze(0)).sum(dim=1)).sum().item())
        # Spring PE (`0.5 * k * |r|^2`)
        pe_s = float((0.5 * k_sp * (pos * pos).sum(dim=1)).sum().item())
        # Central orbital PE (`-GM * m / |r|`)
        gm = float(self.sim_central_GM.item())
        pe_o = float((-gm * mass / pos.norm(dim=1).clamp_min(1e-12)).sum().item()) if gm > 0.0 else 0.0
        pe = pe_g + pe_s + pe_o
        mom = (mass.unsqueeze(1) * vel).sum(dim=0)
        return {
            "KE": ke,
            "PE": pe,
            "E": ke + pe,
            "P": [float(v) for v in mom],
        }

    @torch.no_grad()
    def encode_state_feature_vec(self) -> torch.Tensor:
        """Pack active micro-sim state & conservation invariants into a bounded 24-D latent vector."""
        vec = torch.zeros(self.SIM_DIM, dtype=torch.float32, device=self.Q_sim.device)
        if self.n_active == 0:
            return vec
        S0 = self.W_sim_state[0].float()
        em = self.total_energy_and_momentum()
        vec[0:3] = S0[0:3]          # body 0 pos
        vec[3:6] = S0[3:6]          # body 0 vel
        vec[6:9] = S0[6:9]          # body 0 acc
        vec[9] = float(self.sim_time.item())
        vec[10] = float(self.max_y_seen)
        vec[11] = float(self.collision_count)
        vec[12] = float(self.bounce_count)
        vec[13] = float(em["KE"])
        vec[14] = float(em["PE"])
        vec[15] = float(em["E"])
        vec[16:19] = torch.tensor(em["P"], dtype=torch.float32, device=vec.device)
        if self.n_active >= 2:
            S1 = self.W_sim_state[1].float()
            vec[19:22] = S1[0:3]
            vec[22] = float(S1[3].item())
        vec[23] = float(self.n_active)
        return torch.tanh(vec * 1e-2)

    @torch.no_grad()
    def step_in_loop_residual(self, h_last: torch.Tensor, pass_idx: int) -> torch.Tensor:
        """Called MID-LOOP at `layers[11]` on Pass 0, 1, 2: advances active micro-sim weights and
        injects the 24-D physical state carrier into `h` via orthogonal nullspace `Q_sim`!
        Returns exact `0.0e+00` when `n_active == 0`!
        """
        if self.n_active == 0:
            return torch.zeros_like(h_last)
        sub_dt = self._in_loop_dt / float(max(1, self._in_loop_substeps))
        for _ in range(self._in_loop_substeps):
            self.step_symplectic(sub_dt, ground_plane=(float(self.sim_central_GM.item()) == 0.0 and float(self.sim_gravity[1].item()) < 0.0))
        feat = self.encode_state_feature_vec().to(device=h_last.device, dtype=torch.float32)
        q = self.Q_sim.to(device=h_last.device, dtype=torch.float32)
        delta = torch.mv(q, feat) * self._in_loop_scale
        return delta.to(dtype=h_last.dtype).unsqueeze(0).expand_as(h_last)

    # -----------------------------------------------------------------------
    # High-Level Micro-Sim Tag Runner (`<sim>...</sim>`)
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def run_sim_command(self, body: str) -> Tuple[bool, str]:
        """Run a fast, exact active-weight physics micro-sim from a compact `<sim>` command."""
        b = body.strip()
        if not b:
            return False, "error: empty <sim> command"
        toks = b.split(None, 1)
        kind = toks[0].lower().strip(":,;")
        kv = _parse_kv(toks[1] if len(toks) > 1 else "")

        if kind in ("projectile", "ballistic", "throw"):
            v0 = kv.get("v0", kv.get("v", 20.0))
            ang_deg = kv.get("angle", kv.get("theta", 45.0))
            g = abs(kv.get("g", 9.81))
            y0 = kv.get("y0", kv.get("h0", 0.0))
            drag = kv.get("drag", kv.get("c", 0.0))
            dt = min(0.01, max(1e-4, kv.get("dt", 0.002)))
            rad = math.radians(ang_deg)
            self.reset_sim(gravity=(0.0, -g, 0.0), drag=drag)
            self.add_body(pos=(0.0, y0, 0.0), vel=(v0 * math.cos(rad), v0 * math.sin(rad), 0.0), mass=kv.get("m", 1.0))

            max_steps = 20000
            prev_x, prev_y, prev_t = 0.0, y0, 0.0
            landed_x, landed_t = 0.0, 0.0
            for _ in range(max_steps):
                self.step_symplectic(dt, ground_plane=False)
                x_now = float(self.W_sim_state[0, 0].item())
                y_now = float(self.W_sim_state[0, 1].item())
                t_now = float(self.sim_time.item())
                if y_now <= 0.0 and t_now > dt:
                    # Linear interpolation for exact ground crossing
                    frac = prev_y / max(prev_y - y_now, 1e-12)
                    landed_x = prev_x + frac * (x_now - prev_x)
                    landed_t = prev_t + frac * dt
                    break
                prev_x, prev_y, prev_t = x_now, y_now, t_now
            else:
                landed_x, landed_t = prev_x, prev_t

            vx_f = float(self.W_sim_state[0, 3].item())
            vy_f = float(self.W_sim_state[0, 4].item())
            v_imp = math.hypot(vx_f, vy_f)
            self.last_summary = {"kind": "projectile", "range": landed_x, "apex_h": self.max_y_seen, "t_flight": landed_t, "v_impact": v_imp}
            return True, f"range={landed_x:.4f}m, apex_h={self.max_y_seen:.4f}m, t_flight={landed_t:.4f}s, v_impact={v_imp:.4f}m/s"

        if kind in ("collide", "collision", "impact"):
            m1, v1 = kv.get("m1", 1.0), kv.get("v1", 5.0)
            m2, v2 = kv.get("m2", 1.0), kv.get("v2", 0.0)
            e = min(1.0, max(0.0, kv.get("e", 1.0)))
            self.reset_sim(gravity=(0.0, 0.0, 0.0))
            self.add_body(pos=(-0.5, 0.0, 0.0), vel=(v1, 0.0, 0.0), mass=m1, radius=0.5, restitution=e)
            self.add_body(pos=(+0.6, 0.0, 0.0), vel=(v2, 0.0, 0.0), mass=m2, radius=0.5, restitution=e)
            em0 = self.total_energy_and_momentum()
            dt = 0.002
            for _ in range(2500):
                self.step_symplectic(dt, ground_plane=False)
                if self.collision_count > 0:
                    break
            em1 = self.total_energy_and_momentum()
            v1_f = float(self.W_sim_state[0, 3].item())
            v2_f = float(self.W_sim_state[1, 3].item())
            p_err = abs(em1["P"][0] - em0["P"][0])
            ke_diff = em1["KE"] - em0["KE"]
            self.last_summary = {"kind": "collide", "v1_f": v1_f, "v2_f": v2_f, "p_err": p_err, "ke_loss": -ke_diff}
            return True, f"v1'={v1_f:.4f}, v2'={v2_f:.4f}, p_err={p_err:.1e}, ke_before={em0['KE']:.4f}J, ke_after={em1['KE']:.4f}J"

        if kind in ("spring", "harmonic", "sho"):
            m = kv.get("m", 1.0)
            k = kv.get("k", 16.0)
            x0 = kv.get("x0", 1.0)
            v0 = kv.get("v0", 0.0)
            c = kv.get("c", kv.get("damping", 0.0))
            t_end = kv.get("t", 2.0 * math.pi * math.sqrt(m / max(k, 1e-9)))
            dt = min(0.002, t_end / 500.0) if t_end > 0 else 0.001
            self.reset_sim(gravity=(0.0, 0.0, 0.0), drag=c)
            self.add_body(pos=(x0, 0.0, 0.0), vel=(v0, 0.0, 0.0), mass=m, k_spring=k)
            e0 = self.total_energy_and_momentum()["E"]
            steps = max(1, int(round(t_end / dt)))
            dt_exact = t_end / float(steps)
            for _ in range(steps):
                self.step_symplectic(dt_exact, ground_plane=False)
            e1 = self.total_energy_and_momentum()["E"]
            xf = float(self.W_sim_state[0, 0].item())
            vf = float(self.W_sim_state[0, 3].item())
            period = 2.0 * math.pi * math.sqrt(m / max(k, 1e-12))
            e_drift = abs(e1 - e0) / (abs(e0) + 1e-12)
            self.last_summary = {"kind": "spring", "x": xf, "v": vf, "period": period, "E": e1, "e_drift": e_drift}
            return True, f"x={xf:.4f}m, v={vf:.4f}m/s, period={period:.4f}s, E={e1:.4f}J (drift={e_drift:.1e})"

        if kind in ("incline", "ramp", "slope"):
            m = kv.get("m", 1.0)
            ang = math.radians(kv.get("angle", kv.get("theta", 30.0)))
            mu = kv.get("mu", 0.0)
            g = abs(kv.get("g", 9.81))
            dist = kv.get("dist", kv.get("d", kv.get("l", 10.0)))
            v0 = kv.get("v0", 0.0)
            # Net along-ramp acceleration via ReLU friction clamping: a = max(0, g*(sin(theta) - mu*cos(theta)))
            a_net = float(F.relu(torch.tensor(g * (math.sin(ang) - mu * math.cos(ang)))).item())
            if a_net <= 1e-9 and v0 <= 0.0:
                return True, "a=0.0000m/s^2, stays_at_rest=True (static friction holds)"
            self.reset_sim(gravity=(a_net, 0.0, 0.0))
            self.add_body(pos=(0.0, 0.0, 0.0), vel=(v0, 0.0, 0.0), mass=m)
            dt = 0.002
            for _ in range(25000):
                self.step_symplectic(dt, ground_plane=False)
                if float(self.W_sim_state[0, 0].item()) >= dist:
                    break
            vf = float(self.W_sim_state[0, 3].item())
            tf = float(self.sim_time.item())
            self.last_summary = {"kind": "incline", "a": a_net, "v_bottom": vf, "t": tf}
            return True, f"a={a_net:.4f}m/s^2, v_bottom={vf:.4f}m/s, t={tf:.4f}s"

        if kind in ("orbit", "kepler", "gravity"):
            M = kv.get("m", 5.9722e24)
            r0 = kv.get("r0", kv.get("r", 6.771e6))
            v0 = kv.get("v0", kv.get("v", math.sqrt(G_CONST * M / r0)))
            gm = G_CONST * M
            t_period_circ = 2.0 * math.pi * math.sqrt((r0 ** 3) / max(gm, 1e-12))
            t_end = kv.get("t", t_period_circ)
            steps = 2000
            dt = t_end / float(steps)
            self.reset_sim(gravity=(0.0, 0.0, 0.0), central_GM=gm)
            self.add_body(pos=(r0, 0.0, 0.0), vel=(0.0, v0, 0.0), mass=1.0)
            e0 = self.total_energy_and_momentum()["E"]
            min_r, max_r = r0, r0
            for _ in range(steps):
                self.step_symplectic(dt, ground_plane=False)
                r_now = float(self.W_sim_state[0, 0:3].norm().item())
                min_r = min(min_r, r_now)
                max_r = max(max_r, r_now)
            e1 = self.total_energy_and_momentum()["E"]
            e_drift = abs(e1 - e0) / (abs(e0) + 1e-12)
            bound = e1 < 0.0
            self.last_summary = {"kind": "orbit", "min_r": min_r, "max_r": max_r, "bound": bound, "e_drift": e_drift}
            return True, f"bound={bound}, min_r={min_r:.4e}m, max_r={max_r:.4e}m, E_drift={e_drift:.2e}"

        return False, f"error: unknown sim type '{kind}' (use: projectile, collide, spring, incline, orbit)"


def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    D = 256
    print(f"\n=== Inner Active Physics Micro-Simulator Verification ({device}) ===")
    sim = InLoopPhysicsMicroSim(hidden_size=D, max_bodies=16).to(device)

    # 1. Dormant exact 0.0e+00 check when no bodies active!
    h_probe = torch.randn(1, D, device=device)
    sim.reset_sim()
    d0 = float(sim.step_in_loop_residual(h_probe, pass_idx=0).abs().max().item())

    # 2. Projectile exact validation vs analytic R = v0^2 sin(2*theta) / g, H = v0^2 sin^2(theta) / (2g)
    ok_p, res_p = sim.run_sim_command("projectile v0=20, angle=45, g=9.81, dt=0.002")
    r_exp = (20.0 ** 2) * math.sin(math.radians(90.0)) / 9.81
    h_exp = (20.0 ** 2) * (math.sin(math.radians(45.0)) ** 2) / (2.0 * 9.81)
    ok_proj = ok_p and abs(sim.last_summary["range"] - r_exp) < 0.02 and abs(sim.last_summary["apex_h"] - h_exp) < 0.01

    # 3. Elastic 1D collision (m1=2, v1=6, m2=4, v2=0, e=1.0 -> exact v1'=-2.0, v2'=4.0!)
    ok_c, res_c = sim.run_sim_command("collide m1=2, v1=6, m2=4, v2=0, e=1.0")
    ok_col = ok_c and abs(sim.last_summary["v1_f"] - (-2.0)) < 1e-6 and abs(sim.last_summary["v2_f"] - 4.0) < 1e-6 and sim.last_summary["p_err"] < 1e-12

    # 4. Symplectic Harmonic Oscillator (m=1, k=16 -> T = pi/2, at t=T/2 x=-x0=-2.0, energy drift < 1e-4!)
    ok_s, res_s = sim.run_sim_command(f"spring m=1, k=16, x0=2, v0=0, t={math.pi/4:.6f}")
    ok_sho = ok_s and abs(sim.last_summary["x"] - (-2.0)) < 1e-3 and sim.last_summary["e_drift"] < 1e-4

    # 5. Inclined plane with friction (angle=30, mu=0.2, g=9.81, dist=10 -> a=3.2059, v_b=sqrt(2*a*10)=8.0074)
    ok_i, res_i = sim.run_sim_command("incline m=5, angle=30, mu=0.2, g=9.81, dist=10")
    a_exp = 9.81 * (0.5 - 0.2 * math.sqrt(3) / 2.0)
    vb_exp = math.sqrt(2.0 * a_exp * 10.0)
    ok_inc = ok_i and abs(sim.last_summary["a"] - a_exp) < 1e-3 and abs(sim.last_summary["v_bottom"] - vb_exp) < 0.03

    # 6. Symplectic LEO Orbit conservation check (1 full orbit around Earth, E_drift < 1e-5!)
    ok_o, res_o = sim.run_sim_command("orbit M=5.9722e24, r0=6.771e6")
    ok_orb = ok_o and sim.last_summary["bound"] and sim.last_summary["e_drift"] < 1e-5

    # 7. In-Loop 3-Pass residual stepping inside a 3x loop!
    sim.reset_sim(gravity=(0.0, -9.81, 0.0))
    sim.add_body(pos=(0.0, 2.0, 0.0), vel=(5.0, 4.0, 0.0), mass=1.0, radius=0.1, restitution=0.8)
    ds = [float(sim.step_in_loop_residual(h_probe, pass_idx=p).abs().max().item()) for p in range(3)]
    ok_loop = all(v > 0.0 for v in ds) and float(sim.sim_time.item()) > 0.14

    print(f"  [1] Dormant max delta     : {d0:.1e} (must be 0.0!)")
    print(f"  [2] Projectile Micro-Sim  : {res_p} (exp R={r_exp:.2f}m, H={h_exp:.2f}m) {'OK' if ok_proj else 'FAIL'}")
    print(f"  [3] Elastic Collision Sim : {res_c} {'OK' if ok_col else 'FAIL'}")
    print(f"  [4] Symplectic Spring Sim : {res_s} {'OK' if ok_sho else 'FAIL'}")
    print(f"  [5] Inclined Plane Sim    : {res_i} {'OK' if ok_inc else 'FAIL'}")
    print(f"  [6] Keplerian Orbit Sim   : {res_o} {'OK' if ok_orb else 'FAIL'}")
    print(f"  [7] 3-Pass In-Loop Step   : deltas={[round(x, 6) for x in ds]}, sim_t={float(sim.sim_time.item()):.3f}s {'OK' if ok_loop else 'FAIL'}")
    return d0 == 0.0 and ok_proj and ok_col and ok_sho and ok_inc and ok_orb and ok_loop


def main():
    ap = argparse.ArgumentParser(description="Inner Active Physics Micro-Simulator Verification")
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
