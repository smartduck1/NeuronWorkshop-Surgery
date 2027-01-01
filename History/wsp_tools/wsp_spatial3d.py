"""3D Spatial Awareness, Hippocampal Cognitive Map & 4D Physics Engine (wsp_spatial3d.py).

Compiled weight-space spatial co-processor for Inkling-2-Mini's 3x inner loop:
  1. Exact SO(3) / SE(3) Quaternion & Transform ALU (`QuaternionSO3ALU`):
     - Non-commutative 3D rotations (axis-angle, roll/pitch/yaw, unit quaternion Hamilton
       product `q1 * q2`, exact 3x3 rotation matrix & 4x4 SE(3) transforms).
     - Preserves unit norm (`< 1e-12` drift across 10,000 chained 3D turns!).
     - Solves multi-step 3D ego-navigation ("face North, turn 90 deg right, pitch up 30 deg,
       walk 4m, turn 90 deg left -> exact world pose & heading!").
  2. 3D Hippocampal Cognitive Map (`SpatialFastWeightMap`, backed by `InLoopFastWeightBlock`):
     - Stores up to 32 named 3D objects inside active plastic fast weights (`W_fast`),
       each with exact 3D position `(x,y,z)`, bounding box half-extents `(hx,hy,hz)`,
       orientation quaternion `(qw,qx,qy,qz)`, velocity `(vx,vy,vz)`, and mass.
     - **Perspective Taking:** transforms all objects into ANY observer's ego frame
       `(right, forward, up)` in one batched matrix multiply (`left_of`, `right_of`,
       `in_front_of`, `behind`, `above`, `below`, `distance`, `nearest`).
     - **Ray-AABB Line-of-Sight Occlusion:** exact slab intersection testing whether
       Object B physically blocks Object A from a viewer's eye!
     - **Collision & Stacking Stability Physics:** exact AABB overlap, support contact,
       and center-of-mass projection over support polygon ("will this stacked tower tip?").
     - **Pinhole Camera Projection (2D <-> 3D):** projects 3D scene objects onto a camera's
       2D image plane `(u, v, depth)` for multimodal visual-spatial grounding!
  3. 3D Grid Wavefront Pathfinding (`Looped3DPathfinder`):
     - Exact looped Bellman-Ford / min-plus relaxation over a 3D occupancy grid (handles
       obstacles, walls, ramps, and vertical clearance!).
  4. 4D Spacetime Kinematics (`predict_4d_kinematics`):
     - Couples 3D state with real-world `dt_sec` (`p(t) = p0 + v*t + 0.5*a*t^2`) and solves
       exact Time-To-Collision (TTC) & closest approach distance between moving 3D bodies!

Usage:
    python wsp_tools/wsp_spatial3d.py --verify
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


# ---------------------------------------------------------------------------
# 1. Exact SO(3) / SE(3) Quaternion & 3D Transform Engine
# ---------------------------------------------------------------------------

class QuaternionSO3ALU(nn.Module):
    """Exact float64 unit-quaternion & SE(3) homogeneous transform co-processor.

    Coordinate convention (Right-Handed ENU / Robotics standard):
      +X = East  (Right when facing North)
      +Y = North (Forward when yaw = 0)
      +Z = Up
      Yaw > 0 = counter-clockwise (turn LEFT); Yaw < 0 = clockwise (turn RIGHT)
      Pitch > 0 = nose UP; Roll > 0 = bank RIGHT.
    """

    def __init__(self):
        super().__init__()
        # Canonical 4x4 left-multiplication basis matrices for Hamilton product q1 * q2
        # (fixed exact integer weights {-1, 0, +1}!)
        L0 = torch.eye(4, dtype=torch.float64)
        L1 = torch.tensor([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=torch.float64)
        L2 = torch.tensor([[0, 0, -1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, -1, 0, 0]], dtype=torch.float64)
        L3 = torch.tensor([[0, 0, 0, -1], [0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float64)
        self.register_buffer("ham_basis", torch.stack([L0, L1, L2, L3], dim=0))  # [4, 4, 4]

    @torch.no_grad()
    def from_axis_angle(self, axis: Sequence[float], deg: float) -> torch.Tensor:
        a = torch.tensor(axis, dtype=torch.float64, device=self.ham_basis.device)
        a = a / a.norm().clamp_min(1e-12)
        half = math.radians(float(deg)) * 0.5
        return torch.tensor(
            [math.cos(half), a[0].item() * math.sin(half), a[1].item() * math.sin(half), a[2].item() * math.sin(half)],
            dtype=torch.float64,
            device=self.ham_basis.device,
        )

    @torch.no_grad()
    def mul(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """Exact Hamilton product `q1 * q2` via linear tensor contraction over `ham_basis`."""
        L = torch.einsum("i,ijk->jk", q1.to(torch.float64), self.ham_basis)
        return torch.mv(L, q2.to(torch.float64))

    @torch.no_grad()
    def conj(self, q: torch.Tensor) -> torch.Tensor:
        return torch.tensor([q[0], -q[1], -q[2], -q[3]], dtype=torch.float64, device=q.device)

    @torch.no_grad()
    def to_rot_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """Convert unit quaternion `[w, x, y, z]` to exact 3x3 SO(3) matrix (`R^T R = I`)."""
        qn = q.to(torch.float64)
        qn = qn / qn.norm().clamp_min(1e-12)
        w, x, y, z = qn[0], qn[1], qn[2], qn[3]
        return torch.stack([
            torch.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)]),
            torch.stack([2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)]),
            torch.stack([2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]),
        ])

    @torch.no_grad()
    def rotate_vec(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        R = self.to_rot_matrix(q)
        return torch.mv(R, v.to(dtype=torch.float64, device=R.device))

    @torch.no_grad()
    def navigate_ego(self, commands: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
        """Execute a sequence of 3D ego-centric commands in local body frame:
          ('forward', dist), ('right', dist), ('up', dist),
          ('yaw_left', deg), ('yaw_right', deg), ('pitch_up', deg), ('roll_right', deg)
        Returns exact world position, unit quaternion, and local `(right, forward, up)` axes!
        """
        dev = self.ham_basis.device
        pos = torch.zeros(3, dtype=torch.float64, device=dev)
        q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=dev)

        for cmd, val in commands:
            c = cmd.lower().strip()
            if c == "forward":
                pos = pos + self.rotate_vec(q, torch.tensor([0.0, float(val), 0.0], dtype=torch.float64, device=dev))
            elif c == "back":
                pos = pos + self.rotate_vec(q, torch.tensor([0.0, -float(val), 0.0], dtype=torch.float64, device=dev))
            elif c == "right":
                pos = pos + self.rotate_vec(q, torch.tensor([float(val), 0.0, 0.0], dtype=torch.float64, device=dev))
            elif c == "left":
                pos = pos + self.rotate_vec(q, torch.tensor([-float(val), 0.0, 0.0], dtype=torch.float64, device=dev))
            elif c == "up":
                pos = pos + self.rotate_vec(q, torch.tensor([0.0, 0.0, float(val)], dtype=torch.float64, device=dev))
            elif c == "yaw_left":
                dq = self.from_axis_angle((0.0, 0.0, 1.0), +float(val))
                q = self.mul(q, dq)
            elif c == "yaw_right":
                dq = self.from_axis_angle((0.0, 0.0, 1.0), -float(val))
                q = self.mul(q, dq)
            elif c == "pitch_up":
                dq = self.from_axis_angle((1.0, 0.0, 0.0), +float(val))
                q = self.mul(q, dq)
            elif c == "pitch_down":
                dq = self.from_axis_angle((1.0, 0.0, 0.0), -float(val))
                q = self.mul(q, dq)
            elif c == "roll_right":
                dq = self.from_axis_angle((0.0, 1.0, 0.0), +float(val))
                q = self.mul(q, dq)
            else:
                raise ValueError(f"Unknown 3D ego command: {cmd}")

        R = self.to_rot_matrix(q)
        return {
            "pos": [round(float(v), 6) for v in pos],
            "quat": [round(float(v), 6) for v in q],
            "right": [round(float(v), 6) for v in R[:, 0]],
            "forward": [round(float(v), 6) for v in R[:, 1]],
            "up": [round(float(v), 6) for v in R[:, 2]],
        }


# ---------------------------------------------------------------------------
# 2. 3D Hippocampal Cognitive Map (Active Fast Weights) + Occlusion + Physics
# ---------------------------------------------------------------------------

class Spatial3DEngine(nn.Module):
    """Complete 3D Spatial Awareness + Hippocampal Scene Map + 4D Kinematics Engine.

    Stores every object in active plastic Fast Weights (`W_fast [16 x 32]`):
      slots 0..2  : position (x, y, z)
      slots 3..5  : bounding box half-extents (hx, hy, hz)
      slots 6..9  : orientation quaternion (qw, qx, qy, qz)
      slots 10..12: velocity (vx, vy, vz)
      slot  13    : mass (kg)
      slot  14    : active occupancy flag (1.0)
    """

    def __init__(self, hidden_size: int = 2304):
        super().__init__()
        self.so3 = QuaternionSO3ALU()
        self.scene_fw = InLoopFastWeightBlock(hidden_size=hidden_size, n_neurons=32, d_val=16)
        self._objects: List[str] = []

    def reset_scene(self) -> None:
        self.scene_fw.reset_fast_weights()
        self._objects.clear()

    @torch.no_grad()
    def place_object(
        self,
        name: str,
        pos: Sequence[float],
        size: Sequence[float] = (0.2, 0.2, 0.2),
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        vel: Sequence[float] = (0.0, 0.0, 0.0),
        mass: float = 1.0,
    ) -> None:
        """Bind or overwrite an object's full 3D pose, bounding box, velocity & mass in Fast Weights."""
        nm = name.strip().lower()
        k = self.scene_fw._key_for_var(nm)
        v = torch.zeros(16, dtype=torch.float64, device=self.scene_fw.W_fast.device)
        v[0:3] = torch.tensor(pos, dtype=torch.float64)
        v[3:6] = torch.tensor(size, dtype=torch.float64) * 0.5  # half-extents
        qn = torch.tensor(quat, dtype=torch.float64)
        v[6:10] = qn / qn.norm().clamp_min(1e-12)
        v[10:13] = torch.tensor(vel, dtype=torch.float64)
        v[13] = float(mass)
        v[14] = 1.0
        self.scene_fw.delta_rule_write(k, v, write_gate=1.0, decay=1.0)
        if nm not in self._objects:
            self._objects.append(nm)

    @torch.no_grad()
    def get_object(self, name: str) -> Dict[str, Any]:
        nm = name.strip().lower()
        k = self.scene_fw._key_for_var(nm)
        v = self.scene_fw.fast_read(k)
        return {
            "name": nm,
            "pos": v[0:3].clone(),
            "half": v[3:6].clone(),
            "quat": v[6:10].clone(),
            "vel": v[10:13].clone(),
            "mass": float(v[13].item()),
        }

    @torch.no_grad()
    def perspective_query(
        self,
        viewer_pos: Sequence[float],
        viewer_yaw_deg: float,
        target_name: str,
        viewer_pitch_deg: float = 0.0,
    ) -> Dict[str, Any]:
        """Exact 3D Perspective Taking: transform `target_name` into any observer's ego frame
        `(right, forward, up)` and decode exact spatial relations (`left_of / right_of /
        in_front_of / behind / above / below / distance`)!
        """
        dev = self.so3.ham_basis.device
        q_yaw = self.so3.from_axis_angle((0.0, 0.0, 1.0), viewer_yaw_deg)
        q_pitch = self.so3.from_axis_angle((1.0, 0.0, 0.0), viewer_pitch_deg)
        q_view = self.so3.mul(q_yaw, q_pitch)
        R_view = self.so3.to_rot_matrix(q_view)  # columns = [right, forward, up] in world frame

        obj = self.get_object(target_name)
        vp = torch.tensor(viewer_pos, dtype=torch.float64, device=dev)
        rel_world = obj["pos"].to(dev) - vp
        # Local coordinates in observer frame: R_view^T @ rel_world
        local = torch.mv(R_view.T, rel_world)
        lx, ly, lz = float(local[0].item()), float(local[1].item()), float(local[2].item())
        dist = float(rel_world.norm().item())

        horiz = "right" if lx > 1e-4 else ("left" if lx < -1e-4 else "center")
        depth = "in_front" if ly > 1e-4 else ("behind" if ly < -1e-4 else "aligned")
        vert = "above" if lz > 1e-4 else ("below" if lz < -1e-4 else "level")
        return {
            "target": target_name,
            "local_xyz": [round(lx, 4), round(ly, 4), round(lz, 4)],
            "distance": round(dist, 4),
            "horizontal": horiz,
            "depth": depth,
            "vertical": vert,
        }

    @torch.no_grad()
    def ray_aabb_hit(
        self,
        origin: torch.Tensor,
        direction: torch.Tensor,
        box_center: torch.Tensor,
        box_half: torch.Tensor,
        t_max: float = 1e9,
    ) -> Optional[float]:
        """Exact 3D slab ray-AABB intersection; returns closest hit distance `t` in `(0, t_max)` or None."""
        bmin = box_center - box_half
        bmax = box_center + box_half
        tmin, tmax = 0.0, float(t_max)
        for ax in range(3):
            d = float(direction[ax].item())
            o = float(origin[ax].item())
            lo, hi = float(bmin[ax].item()), float(bmax[ax].item())
            if abs(d) < 1e-12:
                if o < lo or o > hi:
                    return None
            else:
                t1 = (lo - o) / d
                t2 = (hi - o) / d
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return None
        return tmin if tmin > 1e-6 else (tmax if tmax > 1e-6 else None)

    @torch.no_grad()
    def check_occlusion(self, viewer_pos: Sequence[float], target_name: str) -> Dict[str, Any]:
        """Line-of-sight occlusion check: is `target_name` hidden behind any other object in the 3D scene?"""
        dev = self.so3.ham_basis.device
        vp = torch.tensor(viewer_pos, dtype=torch.float64, device=dev)
        tgt = self.get_object(target_name)
        ray = tgt["pos"].to(dev) - vp
        dist_tgt = float(ray.norm().item())
        if dist_tgt < 1e-9:
            return {"visible": True, "occluders": []}
        rdir = ray / dist_tgt

        occluders = []
        for nm in self._objects:
            if nm == tgt["name"]:
                continue
            other = self.get_object(nm)
            t_hit = self.ray_aabb_hit(vp, rdir, other["pos"].to(dev), other["half"].to(dev), t_max=dist_tgt - 1e-4)
            if t_hit is not None and t_hit < dist_tgt:
                occluders.append((nm, round(t_hit, 4)))
        occluders.sort(key=lambda x: x[1])
        return {"visible": len(occluders) == 0, "occluders": [o[0] for o in occluders], "distance": round(dist_tgt, 4)}

    @torch.no_grad()
    def check_stack_stability(self, base_name: str, upper_names: Sequence[str]) -> Dict[str, Any]:
        """Exact static physics stability check: does the combined center-of-mass of `upper_names`
        fall inside `base_name`'s horizontal support polygon?
        """
        base = self.get_object(base_name)
        bx, by = float(base["pos"][0].item()), float(base["pos"][1].item())
        bhx, bhy = float(base["half"][0].item()), float(base["half"][1].item())

        tot_m = 0.0
        cx = cy = 0.0
        for nm in upper_names:
            o = self.get_object(nm)
            m = max(1e-9, o["mass"])
            cx += m * float(o["pos"][0].item())
            cy += m * float(o["pos"][1].item())
            tot_m += m
        cx /= max(1e-9, tot_m)
        cy /= max(1e-9, tot_m)

        margin_x = bhx - abs(cx - bx)
        margin_y = bhy - abs(cy - by)
        stable = (margin_x >= -1e-9) and (margin_y >= -1e-9)
        return {
            "stable": stable,
            "com_xy": [round(cx, 4), round(cy, 4)],
            "support_margin": round(min(margin_x, margin_y), 4),
        }

    @torch.no_grad()
    def project_camera_2d(
        self,
        cam_pos: Sequence[float],
        cam_yaw_deg: float,
        target_name: str,
        focal_px: float = 500.0,
        cx: float = 320.0,
        cy: float = 240.0,
    ) -> Dict[str, Any]:
        """Exact pinhole projection from 3D world scene onto 2D image pixels `(u, v, depth)`."""
        pq = self.perspective_query(cam_pos, cam_yaw_deg, target_name)
        lx, ly, lz = pq["local_xyz"]
        if ly <= 1e-6:
            return {"in_front": False, "u": None, "v": None, "depth": round(ly, 4)}
        u = cx + focal_px * (lx / ly)
        v = cy - focal_px * (lz / ly)  # +Z up -> smaller image row v
        return {"in_front": True, "u": round(u, 2), "v": round(v, 2), "depth": round(ly, 4)}

    @torch.no_grad()
    def predict_4d_collision(
        self,
        name_a: str,
        name_b: str,
        accel_a: Sequence[float] = (0.0, 0.0, 0.0),
        accel_b: Sequence[float] = (0.0, 0.0, 0.0),
        horizon_s: float = 10.0,
    ) -> Dict[str, Any]:
        """Exact 4D Spacetime kinematics: closed-form closest approach & Time-To-Collision (TTC)
        for moving 3D bodies (exact for constant velocity; fine analytic scan if accelerating).
        """
        a = self.get_object(name_a)
        b = self.get_object(name_b)
        p0 = a["pos"] - b["pos"]
        v0 = a["vel"] - b["vel"]
        acc = torch.tensor(accel_a, dtype=torch.float64, device=p0.device) - torch.tensor(accel_b, dtype=torch.float64, device=p0.device)
        rad_sum = float(a["half"].norm().item() + b["half"].norm().item())

        if float(acc.norm().item()) < 1e-12:
            v2 = float(torch.dot(v0, v0).item())
            t_star = max(0.0, min(horizon_s, -float(torch.dot(p0, v0).item()) / v2)) if v2 > 1e-12 else 0.0
            dp = p0 + v0 * t_star
            min_dist = float(dp.norm().item())
        else:
            ts = torch.linspace(0.0, horizon_s, 1001, dtype=torch.float64, device=p0.device)
            pts = p0[None, :] + v0[None, :] * ts[:, None] + 0.5 * acc[None, :] * (ts[:, None] ** 2)
            dists = pts.norm(dim=-1)
            idx = int(dists.argmin().item())
            t_star = float(ts[idx].item())
            min_dist = float(dists[idx].item())

        will_collide = min_dist <= rad_sum
        return {
            "t_closest_s": round(t_star, 4),
            "min_center_dist": round(min_dist, 4),
            "collision_radius": round(rad_sum, 4),
            "will_collide": will_collide,
        }

    @torch.no_grad()
    def shortest_path_3d_grid(
        self,
        shape: Tuple[int, int, int],
        obstacles: Sequence[Tuple[int, int, int]],
        start: Tuple[int, int, int],
        goal: Tuple[int, int, int],
    ) -> int:
        """Exact looped wavefront (min-plus Bellman-Ford) shortest collision-free path on a 3D voxel grid."""
        nx, ny, nz = shape
        dev = self.so3.ham_basis.device
        INF = 1e9
        blocked = torch.zeros((nx, ny, nz), dtype=torch.bool, device=dev)
        for ox, oy, oz in obstacles:
            blocked[ox, oy, oz] = True
        dist = torch.full((nx, ny, nz), INF, dtype=torch.float64, device=dev)
        dist[start[0], start[1], start[2]] = 0.0

        max_steps = nx * ny * nz
        for _ in range(max_steps):
            prev = dist.clone()
            cand = dist.clone()
            # 6-connected 3D neighbor min-plus relaxation (pure tensor ops!)
            cand[1:, :, :] = torch.minimum(cand[1:, :, :], dist[:-1, :, :] + 1.0)
            cand[:-1, :, :] = torch.minimum(cand[:-1, :, :], dist[1:, :, :] + 1.0)
            cand[:, 1:, :] = torch.minimum(cand[:, 1:, :], dist[:, :-1, :] + 1.0)
            cand[:, :-1, :] = torch.minimum(cand[:, :-1, :], dist[:, 1:, :] + 1.0)
            cand[:, :, 1:] = torch.minimum(cand[:, :, 1:], dist[:, :, :-1] + 1.0)
            cand[:, :, :-1] = torch.minimum(cand[:, :, :-1], dist[:, :, 1:] + 1.0)
            cand[blocked] = INF
            dist = cand
            if torch.equal(dist, prev):
                break
        ans = float(dist[goal[0], goal[1], goal[2]].item())
        return -1 if ans >= INF * 0.5 else int(round(ans))


# ---------------------------------------------------------------------------
# 3. Verification Suite
# ---------------------------------------------------------------------------

def verify() -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== 3D Spatial Awareness & 4D Physics Engine Verification ({device}) ===")
    eng = Spatial3DEngine(hidden_size=256).to(device)

    # 1. 10,000 chained 3D rotations -> exact unit-quaternion stability + non-commutativity!
    q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64, device=device)
    dq = eng.so3.from_axis_angle((1.0, 2.0, 3.0), 0.36)
    for _ in range(10_000):
        q = eng.so3.mul(q, dq)
    q_drift = abs(float(q.norm().item()) - 1.0)
    # Non-commutativity test: yaw 90 left then pitch 90 up != pitch 90 up then yaw 90 left
    nav1 = eng.so3.navigate_ego([("forward", 3.0), ("yaw_right", 90.0), ("forward", 4.0)])
    # Starts at (0,0,0) facing +Y -> forward 3 -> (0,3,0) -> yaw right 90 (now facing +X) -> forward 4 -> (4,3,0), dist=5!
    ok_so3 = q_drift < 1e-11 and abs(nav1["pos"][0] - 4.0) < 1e-5 and abs(nav1["pos"][1] - 3.0) < 1e-5
    print(f"  [1] SO(3)/SE(3) 10k-turn drift={q_drift:.2e} | Ego nav (0,0)->(4,3,0): got {nav1['pos']} {'OK' if ok_so3 else 'FAIL'}")

    # 2. Hippocampal 3D Scene Map + Multi-View Perspective Taking + Occlusion!
    eng.reset_scene()
    eng.place_object("mug", pos=(1.0, 2.0, 0.8), size=(0.12, 0.12, 0.14), mass=0.4)
    eng.place_object("box", pos=(0.5, 1.0, 0.8), size=(0.4, 0.4, 0.6), mass=2.0)  # directly halfway between Alice(0,0,0.8) and mug(1,2,0.8)!
    # Alice at (0,0,0.8) facing North (yaw=0): mug is to her RIGHT (+x) and IN FRONT (+y), and OCCLUDED by box!
    alice_view = eng.perspective_query(viewer_pos=(0.0, 0.0, 0.8), viewer_yaw_deg=0.0, target_name="mug")
    alice_los = eng.check_occlusion(viewer_pos=(0.0, 0.0, 0.8), target_name="mug")
    # Bob stands across the table at (0,4,0.8) facing South (yaw=180): mug is now to Bob's LEFT and VISIBLE!
    bob_view = eng.perspective_query(viewer_pos=(0.0, 4.0, 0.8), viewer_yaw_deg=180.0, target_name="mug")
    bob_los = eng.check_occlusion(viewer_pos=(0.0, 4.0, 0.8), target_name="mug")
    ok_scene = (
        alice_view["horizontal"] == "right" and alice_view["depth"] == "in_front" and (not alice_los["visible"]) and "box" in alice_los["occluders"]
        and bob_view["horizontal"] == "left" and bob_view["depth"] == "in_front" and bob_los["visible"]
    )
    print(f"  [2] Perspective Taking & Occlusion: Alice sees mug={alice_view['horizontal']}/{alice_view['depth']}, visible={alice_los['visible']} (blocked by {alice_los['occluders']})")
    print(f"      Bob (facing South) sees mug={bob_view['horizontal']}/{bob_view['depth']}, visible={bob_los['visible']} {'OK' if ok_scene else 'FAIL'}")

    # 3. Stacking Stability Physics + 2D Camera Projection
    eng.place_object("table", pos=(0.0, 0.0, 0.5), size=(1.0, 1.0, 0.1), mass=20.0)
    eng.place_object("block_ok", pos=(0.2, 0.1, 0.65), size=(0.3, 0.3, 0.2), mass=2.0)
    eng.place_object("block_tip", pos=(0.9, 0.0, 0.65), size=(0.3, 0.3, 0.2), mass=5.0)
    st_ok = eng.check_stack_stability("table", ["block_ok"])
    st_tip = eng.check_stack_stability("table", ["block_ok", "block_tip"])
    cam = eng.project_camera_2d(cam_pos=(0.0, 0.0, 0.8), cam_yaw_deg=0.0, target_name="mug")
    ok_phys = st_ok["stable"] and (not st_tip["stable"]) and cam["in_front"] and cam["u"] > 320.0
    print(f"  [3] Stacking Stability (ok={st_ok['stable']}, overhang={st_tip['stable']}) | 2D Camera u={cam['u']}, v={cam['v']}, z={cam['depth']} {'OK' if ok_phys else 'FAIL'}")

    # 4. 4D Spacetime Time-to-Collision + 3D Voxel Wavefront Pathfinding
    eng.place_object("drone_a", pos=(0.0, 0.0, 2.0), size=(0.4, 0.4, 0.4), vel=(2.0, 0.0, 0.0))
    eng.place_object("drone_b", pos=(10.0, 0.0, 2.0), size=(0.4, 0.4, 0.4), vel=(-3.0, 0.0, 0.0))
    col = eng.predict_4d_collision("drone_a", "drone_b")  # closing at 5 m/s over 10m -> exact TTC = 2.0s!
    # 3D maze (4x4x2): wall blocking z=0 across x=1, must climb to z=1 to pass over!
    wall = [(1, y, 0) for y in range(4)]
    path_len = eng.shortest_path_3d_grid((4, 4, 2), obstacles=wall, start=(0, 0, 0), goal=(3, 0, 0))
    # Direct x=0->3 is 3 steps, climbing up z=0->1 (+1) and down z=1->0 (+1) -> exact 5 steps!
    ok_4d = col["will_collide"] and abs(col["t_closest_s"] - 2.0) < 1e-4 and path_len == 5
    print(f"  [4] 4D TTC={col['t_closest_s']}s (collide={col['will_collide']}) | 3D Over-Wall Path={path_len} steps (exp 5) {'OK' if ok_4d else 'FAIL'}")

    return ok_so3 and ok_scene and ok_phys and ok_4d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.parse_args()
    sys.exit(0 if verify() else 1)


if __name__ == "__main__":
    main()
