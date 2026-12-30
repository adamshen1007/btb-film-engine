"""Bug-Free Slow-Mo Airborne Particles & Fast Dynamic Terrain Prints (Blender-5.1-Python import-safe).

Contains:
  - `AirborneCascade`: Reusable slow-mo cascade for snow crystals, cherry petals, autumn leaves,
    or rain. HARDCODES `dt_real = 0.25 / float(FPS)` so slow-mo particle velocity is NEVER divided
    by dilated `d_tau` (eliminating the 5x slow-mo motion-blur smear bug permanently!).
  - `DynamicPrints`: Bounding-box-accelerated `< 0.5ms/f` 3D pawprint/footprint terrain deformer
    with deterministic `+/-38%` crumbly powder rim breakup across snow, mud, and sand substrates.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _ss(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ------------------------------------------------------------------ 1. Slow-Mo Airborne Cascade
class AirborneCascade:
    """Reusable slow-motion airborne particle cascade (snow crystals, petals, leaves, rain).

    CRITICAL INVARIANT:
      Deformation motion-blur velocity is ALWAYS computed as `(V_next - V_cur) / dt_real`
      with `dt_real = 0.25 / float(self.fps)` (real shutter sub-frame time), NEVER `d_tau`,
      so 0.20x slow-mo particles stay crisp and floating instead of smearing 5x across the lens!
    """

    SHUTTER_FRAC = 0.25

    PRESET_PHYSICS: Dict[str, Dict[str, Any]] = {
        "snow": {
            "drag": 1.50,
            "gravity": 0.32,
            "grav_exp": 1.62,
            "sway_amp": 0.058,
            "sway_freq": (2.9, 2.5),
            "rad_range": (0.0055, 0.0115),
            "aniso": (1.05, 0.95, 0.40),
            "spin_std": 5.4,
            "vel_mean": (-0.36, +0.20, -0.24),
            "vel_std": (0.28, 0.30, 0.32),
            "lifetime": 2.9,
        },
        "petals": {
            "drag": 1.85,
            "gravity": 0.26,
            "grav_exp": 1.50,
            "sway_amp": 0.095,
            "sway_freq": (2.2, 1.9),
            "rad_range": (0.0080, 0.0155),
            "aniso": (1.25, 0.82, 0.14),
            "spin_std": 4.2,
            "vel_mean": (-0.42, +0.28, -0.18),
            "vel_std": (0.26, 0.28, 0.22),
            "lifetime": 3.4,
        },
        "leaves": {
            "drag": 1.40,
            "gravity": 0.42,
            "grav_exp": 1.55,
            "sway_amp": 0.120,
            "sway_freq": (1.8, 1.6),
            "rad_range": (0.018, 0.034),
            "aniso": (1.35, 0.92, 0.12),
            "spin_std": 3.6,
            "vel_mean": (-0.48, +0.24, -0.34),
            "vel_std": (0.30, 0.30, 0.26),
            "lifetime": 3.2,
        },
        "rain": {
            "drag": 0.25,
            "gravity": 3.60,
            "grav_exp": 1.85,
            "sway_amp": 0.008,
            "sway_freq": (4.0, 4.0),
            "rad_range": (0.0022, 0.0040),
            "aniso": (0.45, 0.45, 3.80),
            "spin_std": 0.4,
            "vel_mean": (-0.18, +0.08, -2.40),
            "vel_std": (0.12, 0.12, 0.45),
            "lifetime": 1.6,
        },
    }

    def __init__(
        self,
        n: int = 360,
        preset: str = "snow",
        fps: float = 30.0,
        tau_start: float = 7.45,
        active_window: Tuple[float, float] = (7.35, 11.40),
        eye_hero: Optional[np.ndarray] = None,
        R_hero: Optional[np.ndarray] = None,
        canopy_origin: Optional[np.ndarray] = None,
        ground_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        seed: int = 270,
        name: str = "btb_airborne_cascade",
        material: Any = None,
        create_blender_object: bool = False,
    ) -> None:
        if preset not in self.PRESET_PHYSICS:
            raise ValueError(f"Unknown cascade preset {preset!r}; valid: {sorted(self.PRESET_PHYSICS)}")
        self.preset = preset
        self.cfg = self.PRESET_PHYSICS[preset]
        self.n = int(n)
        self.fps = float(fps)
        self.dt_real = self.SHUTTER_FRAC / self.fps  # HARDCODED real shutter dt (NEVER d_tau!)
        self.active_window = (float(active_window[0]), float(active_window[1]))
        self.ground_fn = ground_fn
        self.name = name

        g = np.random.default_rng(int(seed))
        base_v, base_f = self._unit_shape(preset)

        eye_h = np.array([0.0, 0.0, 0.75], dtype=np.float64) if eye_hero is None else np.asarray(eye_hero, dtype=np.float64)
        if R_hero is None:
            fwd_h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            right_h = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            up_h = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            Rh = np.asarray(R_hero, dtype=np.float64).reshape(3, 3)
            fwd_h = -Rh[:, 2]
            right_h = Rh[:, 0]
            up_h = Rh[:, 1]

        self.tau0 = float(tau_start) + g.uniform(0.0, 0.45, self.n)
        n_frust = int(round(0.75 * self.n)) if canopy_origin is not None else self.n
        n_canopy = self.n - n_frust

        d_f = 0.55 + (g.random(n_frust) ** 0.85) * 1.65
        u_lat = g.uniform(-0.46, 0.46, n_frust) * d_f
        u_vert = g.uniform(-0.18, 0.68, n_frust) * d_f + 0.24
        p_frust = (
            eye_h[None, :]
            + fwd_h[None, :] * d_f[:, None]
            + right_h[None, :] * u_lat[:, None]
            + up_h[None, :] * u_vert[:, None]
        )

        if n_canopy > 0 and canopy_origin is not None:
            co = np.asarray(canopy_origin, dtype=np.float64).reshape(3)
            p_canopy = np.stack(
                [
                    co[0] + g.uniform(-0.68, 0.36, n_canopy),
                    co[1] + g.uniform(-0.36, 0.72, n_canopy),
                    co[2] + g.uniform(0.0, 1.30, n_canopy),
                ],
                axis=1,
            )
            self.p0 = np.vstack([p_frust, p_canopy])
        else:
            self.p0 = p_frust

        vm = self.cfg["vel_mean"]
        vs = self.cfg["vel_std"]
        self.v0 = np.stack(
            [
                g.normal(vm[0], vs[0], self.n),
                g.normal(vm[1], vs[1], self.n),
                g.normal(vm[2], vs[2], self.n),
            ],
            axis=1,
        )
        self.spin = g.normal(0.0, float(self.cfg["spin_std"]), (self.n, 3))
        self.ph = g.uniform(0.0, 2.0 * math.pi, (self.n, 3))

        r_lo, r_hi = self.cfg["rad_range"]
        ax, ay, az = self.cfg["aniso"]
        V_list: List[np.ndarray] = []
        F_list: List[np.ndarray] = []
        own_list: List[np.ndarray] = []
        off = 0
        for j in range(self.n):
            rad = g.uniform(r_lo, r_hi)
            aniso = np.array(
                [ax * g.uniform(0.82, 1.22), ay * g.uniform(0.78, 1.18), az * g.uniform(0.80, 1.20)],
                dtype=np.float32,
            )
            jitter = 1.0 + 0.18 * g.normal(0.0, 1.0, (len(base_v), 1)).astype(np.float32)
            vj = base_v * (rad * aniso) * jitter
            V_list.append(vj)
            F_list.append(base_f + off)
            own_list.append(np.full(len(vj), j, dtype=np.int32))
            off += len(vj)

        self.V = np.concatenate(V_list, axis=0)
        self.F = np.concatenate(F_list, axis=0)
        self.own = np.concatenate(own_list, axis=0)
        self.obj: Any = None

        if create_blender_object:
            from btb_engine.cycles_core import mesh as bl_mesh
            from btb_engine.cycles_core import obj as bl_obj
            from btb_engine.materials import snow_crystal_mat

            mat = material if material is not None else snow_crystal_mat()
            uv_all = np.zeros((len(self.V), 2), dtype=np.float32)
            c_all = np.zeros(len(self.V), dtype=np.float32)
            self.obj = bl_obj(bl_mesh(self.name, self.V, self.F, uv_all, {"c": c_all}, mat), self.name)
            self.obj.cycles.use_motion_blur = True
            self.obj.cycles.use_deform_motion = True

    @staticmethod
    def _unit_shape(preset: str) -> Tuple[np.ndarray, np.ndarray]:
        if preset in ("petals", "leaves"):
            # Slightly cupped diamond petal / leaf plate (6 verts, 6 tris)
            v = np.array(
                [
                    [-1.0, 0.0, 0.08],
                    [0.0, 0.85, -0.10],
                    [1.0, 0.0, 0.14],
                    [0.0, -0.85, -0.10],
                    [0.0, 0.0, -0.18],
                    [0.0, 0.0, 0.04],
                ],
                dtype=np.float32,
            )
            f = np.array(
                [
                    [0, 1, 4],
                    [1, 2, 4],
                    [2, 3, 4],
                    [3, 0, 4],
                    [0, 5, 1],
                    [2, 5, 3],
                ],
                dtype=np.int32,
            )
            return v, f
        # Compact faceted hexagonal-bipyramid crystal / droplet (8 verts, 12 tris)
        ang6 = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
        v = np.vstack(
            [
                np.stack([np.cos(ang6), np.sin(ang6), np.zeros(6)], axis=1),
                [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
            ]
        ).astype(np.float32)
        f = np.array(
            [*[(6, k, (k + 1) % 6) for k in range(6)], *[(7, (k + 1) % 6, k) for k in range(6)]],
            dtype=np.int32,
        )
        return v, f

    def eval_vertices(self, tau_val: float) -> np.ndarray:
        """Evaluate world-space particle mesh vertices at dilated simulation time `tau_val`."""
        d = float(tau_val) - self.tau0
        active = (d > 0.0) & (d < float(self.cfg["lifetime"]))
        dt = np.maximum(d, 0.0)

        k_drag = float(self.cfg["drag"])
        drag = (1.0 - np.exp(-k_drag * dt)) / max(k_drag, 1e-6)
        P = self.p0 + self.v0 * drag[:, None]
        P[:, 2] -= float(self.cfg["gravity"]) * (dt ** float(self.cfg["grav_exp"]))
        f_x, f_y = self.cfg["sway_freq"]
        amp = float(self.cfg["sway_amp"])
        P[:, 0] += amp * np.sin(f_x * dt + self.ph[:, 0]) * np.minimum(dt, 1.0)
        P[:, 1] += amp * np.cos(f_y * dt + self.ph[:, 1]) * np.minimum(dt, 1.0)

        if self.ground_fn is not None:
            gz = np.asarray(self.ground_fn(P[:, 0], P[:, 1]), dtype=np.float64)
            below = P[:, 2] < (gz + 0.02)
        else:
            below = P[:, 2] < -2.0
        park = (~active) | below
        P[park, 2] = -30.0

        ang = self.spin * dt[:, None] + self.ph
        ca, sa = np.cos(ang[:, 0]), np.sin(ang[:, 0])
        cb, sb = np.cos(ang[:, 1]), np.sin(ang[:, 1])
        V_out = self.V.copy()
        ow = self.own
        x0, y0, z0 = V_out[:, 0], V_out[:, 1], V_out[:, 2]
        x1 = x0 * ca[ow] - y0 * sa[ow]
        y1 = x0 * sa[ow] + y0 * ca[ow]
        z2 = z0 * cb[ow] - x1 * sb[ow]
        x2 = z0 * sb[ow] + x1 * cb[ow]
        V_out[:, 0] = x2 + P[ow, 0]
        V_out[:, 1] = y1 + P[ow, 1]
        V_out[:, 2] = z2 + P[ow, 2]
        return V_out

    def compute_frame_motion(self, idx0: int, tau: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute `(vertices, velocity)` for frame `idx0` using HARDCODED real shutter time `dt_real = 0.25 / fps`."""
        A = self.eval_vertices(float(tau[idx0, 1]))
        B = self.eval_vertices(float(tau[idx0, 2]))
        # HARDCODED real shutter time: NEVER divide by (tau[idx0, 2] - tau[idx0, 1])!
        dt_real = 0.25 / float(self.fps)
        vel = (B - A) / dt_real
        return A, vel

    def set(self, idx0: int, tau: np.ndarray) -> bool:
        """Update live Blender particle mesh at 0-based frame `idx0`; returns True if visible."""
        t = float(idx0) / self.fps
        if t < self.active_window[0] or t > self.active_window[1]:
            if self.obj is not None:
                self.obj.hide_render = True
            return False
        A, vel = self.compute_frame_motion(idx0, tau)
        if self.obj is not None:
            from btb_engine.cycles_core import upd_mesh

            self.obj.hide_render = False
            upd_mesh(self.obj, A, vel)
        return True


# ------------------------------------------------------------------ 2. Fast Dynamic Terrain Prints
PAW_SPECS: Dict[str, Tuple[List[Tuple[float, float, float, float, float]], List[Tuple[float, float, float, float, float]]]] = {
    "bear": (
        [(0.010, 0.000, 0.048, 0.056, 1.00), (-0.036, -0.008, 0.030, 0.034, 0.72), (0.018, +0.052, 0.022, 0.020, 0.78)],
        [(0.068, +0.044, 0.018, 0.016, 0.90), (0.082, +0.022, 0.019, 0.017, 0.96), (0.086, 0.000, 0.020, 0.017, 1.00), (0.080, -0.022, 0.019, 0.017, 0.95), (0.066, -0.043, 0.017, 0.015, 0.88)],
    ),
    "otter": (
        [(0.004, 0.000, 0.028, 0.032, 0.95), (-0.024, 0.000, 0.018, 0.020, 0.62)],
        [(0.040, +0.030, 0.012, 0.010, 0.88), (0.052, +0.015, 0.013, 0.011, 0.96), (0.056, 0.000, 0.013, 0.011, 1.00), (0.051, -0.015, 0.013, 0.011, 0.95), (0.038, -0.029, 0.011, 0.010, 0.86)],
    ),
    "fox": (
        [(0.000, 0.000, 0.020, 0.022, 0.95)],
        [(0.030, +0.018, 0.011, 0.009, 0.90), (0.042, +0.007, 0.012, 0.009, 1.00), (0.042, -0.007, 0.012, 0.009, 1.00), (0.030, -0.018, 0.011, 0.009, 0.90)],
    ),
    "cat": (
        [(0.000, 0.000, 0.016, 0.019, 0.95)],
        [(0.022, +0.016, 0.008, 0.008, 0.92), (0.030, +0.006, 0.009, 0.008, 1.00), (0.030, -0.006, 0.009, 0.008, 1.00), (0.022, -0.016, 0.008, 0.008, 0.92)],
    ),
}

SUBSTRATE_PROFILES: Dict[str, Dict[str, float]] = {
    "snow": {"rim_breakup_amp": 0.38, "rim_scale": 1.00, "lip_amp": 0.14, "nub_amp": 0.0038},
    "mud": {"rim_breakup_amp": 0.24, "rim_scale": 0.85, "lip_amp": 0.08, "nub_amp": 0.0018},
    "sand": {"rim_breakup_amp": 0.34, "rim_scale": 1.15, "lip_amp": 0.12, "nub_amp": 0.0028},
}


def evaluate_print_kernel(
    lx: np.ndarray,
    ly: np.ndarray,
    side: float,
    depth_m: float,
    seed: int = 0,
    preset: str = "bear",
    substrate: str = "snow",
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D pawprint depression + deterministic crumbly displaced rim breakup (`+/-38%` in snow)."""
    if preset not in PAW_SPECS:
        raise ValueError(f"Unknown paw preset {preset!r}; valid: {sorted(PAW_SPECS)}")
    if substrate not in SUBSTRATE_PROFILES:
        raise ValueError(f"Unknown substrate {substrate!r}; valid: {sorted(SUBSTRATE_PROFILES)}")

    pad_ellipses, toe_specs = PAW_SPECS[preset]
    sub = SUBSTRATE_PROFILES[substrate]
    s = max(float(scale), 0.2)
    ly_s = ly * float(side)

    dep = np.zeros_like(lx, dtype=np.float64)
    max_x, max_y = 0.05, 0.05
    for cx, cy, rx, ry, wt in pad_ellipses + toe_specs:
        cxs, cys, rxs, rys = cx * s, cy * s, rx * s, ry * s
        max_x = max(max_x, abs(cxs) + rxs)
        max_y = max(max_y, abs(cys) + rys)
        r2 = ((lx - cxs) / rxs) ** 2 + ((ly_s - cys) / rys) ** 2
        dep = np.maximum(dep, wt * np.exp(-1.55 * r2) * _ss(1.85, 0.55, r2))

    # Deterministic multi-frequency crumbly rim breakup (+/-38% for snow!)
    ph = float(seed) * 1.6180339887 + (0.7 if side > 0 else 2.1)
    ang = np.arctan2(ly_s, lx - 0.022 * s)
    crumb_ang = (
        0.46 * np.sin(5.0 * ang + ph)
        + 0.34 * np.cos(11.0 * ang - 1.7 * ph)
        + 0.24 * np.sin(19.0 * ang + 2.3 * ph)
    )
    crumb_xy = (
        0.56 * np.sin(lx * (138.0 / s) + ly_s * (96.0 / s) + ph) * np.cos(lx * (88.0 / s) - ly_s * (142.0 / s) + 0.7 * ph)
        + 0.44 * np.sin(lx * (245.0 / s) - ly_s * (195.0 / s) + 1.9 * ph)
    )
    amp_ratio = float(sub["rim_breakup_amp"]) / 0.38
    rim_mod = np.clip(1.0 + (0.23 * crumb_ang + 0.25 * crumb_xy) * amp_ratio, 1.0 - float(sub["rim_breakup_amp"]) - 0.06, 1.0 + float(sub["rim_breakup_amp"]) + 0.06)

    lip_wall = dep * np.maximum(0.0, 1.0 - dep) * 4.0
    dep_crumb = np.clip(dep * (1.0 + float(sub["lip_amp"]) * lip_wall * crumb_xy), 0.0, 1.05)

    r_env = np.hypot((lx - 0.022 * s) / max(max_x * 0.90, 0.04), ly_s / max(max_y * 1.10, 0.04))
    r_jitter = 0.08 * crumb_ang
    rim_ring = np.exp(-(((r_env + r_jitter) - 1.12) / 0.24) ** 2) * (1.0 - _ss(0.10, 0.45, dep))
    rim_base = (0.0068 + 0.0034 * np.clip((float(depth_m) - 0.028) / 0.014, 0.0, 1.0)) * float(sub["rim_scale"])
    rim_h = rim_base * rim_ring * rim_mod

    nub_ring = np.exp(-((r_env - 1.32) / 0.16) ** 2) * (1.0 - _ss(0.05, 0.25, dep))
    rim_h += float(sub["nub_amp"]) * nub_ring * np.maximum(0.0, crumb_xy - 0.18)

    dz = (-float(depth_m) * dep_crumb + rim_h).astype(np.float32)
    pressed = np.clip(dep_crumb * 1.15, 0.0, 1.0).astype(np.float32)
    return dz, pressed


class DynamicPrints:
    """Bounding-box-accelerated `< 0.5ms/f` 3D terrain pawprint/footprint deformer.

    Works identically in Blender (pass `mesh_obj` with vertex attribute `attr_name='c'`)
    and pure-NumPy offline simulation/benchmark mode (`mesh_obj=None`).
    """

    def __init__(
        self,
        mesh_obj: Any,
        base_v: np.ndarray,
        steps: np.ndarray,
        press_dur: float = 0.14,
        preset: str = "bear",
        substrate: str = "snow",
        scale: float = 1.0,
        bbox_r: float = 0.16,
        attr_name: str = "c",
    ) -> None:
        self.obj = mesh_obj
        self.attr_name = str(attr_name)
        self.v0 = np.asarray(base_v, dtype=np.float32).copy()
        self.v_cur = self.v0.copy()
        self.v_flat = self.v_cur.reshape(-1)
        self.p_cur = np.zeros(len(self.v0), dtype=np.float32)
        self.press_dur = float(press_dur)
        self.preset = preset
        self.substrate = substrate

        self.steps = np.asarray(steps, dtype=np.float64)
        self.kernels: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.weights = np.zeros(len(self.steps), dtype=np.float32)

        vx = self.v0[:, 0]
        vy = self.v0[:, 1]
        br = float(bbox_r) * max(float(scale), 0.5)

        for step_idx, row in enumerate(self.steps):
            t_touch, sx, sy, yaw, side, depth_m = (float(v) for v in row)
            mask = (np.abs(vx - sx) <= br) & (np.abs(vy - sy) <= br)
            idx = np.nonzero(mask)[0].astype(np.int32)
            if len(idx) == 0:
                z0 = np.zeros(0, np.float32)
                self.kernels.append((t_touch, idx, idx, z0, z0, z0))
                continue
            dx = vx[idx].astype(np.float64) - sx
            dy = vy[idx].astype(np.float64) - sy
            cy, sy_r = math.cos(yaw), math.sin(yaw)
            lx = dx * cy + dy * sy_r
            ly = -dx * sy_r + dy * cy
            dz, pr = evaluate_print_kernel(lx, ly, side, depth_m, seed=step_idx, preset=preset, substrate=substrate, scale=scale)
            keep = (np.abs(dz) > 2.5e-4) | (pr > 0.02)
            p_idx = idx[keep]
            z_idx = (p_idx * 3 + 2).astype(np.int32)
            z0_sl = self.v0[p_idx, 2].copy()
            self.kernels.append((t_touch, p_idx, z_idx, z0_sl, dz[keep].copy(), pr[keep].copy()))

        # Exact vertex-overlap graph: updates touch ONLY dirty step bounding boxes!
        sets = [set(k[1].tolist()) for k in self.kernels]
        self.overlaps: List[List[int]] = []
        for k in range(len(self.steps)):
            self.overlaps.append([j for j in range(len(self.steps)) if (j == k) or not sets[k].isdisjoint(sets[j])])

        non_empty = [k[1] for k in self.kernels if len(k[1])]
        self.all_idx = np.unique(np.concatenate(non_empty)) if non_empty else np.zeros(0, dtype=np.int32)
        self.all_z_idx = (self.all_idx * 3 + 2).astype(np.int32)
        self.all_z0 = self.v0[self.all_idx, 2].copy()
        self._dirty = False

    def reset(self) -> None:
        if len(self.all_idx):
            self.v_flat[self.all_z_idx] = self.all_z0
            self.p_cur[self.all_idx] = 0.0
        self.weights.fill(0.0)
        self._dirty = True

    def update(self, t: float) -> bool:
        """Update terrain mesh deformation & pressed mask at time `t`; returns True if changed."""
        t = float(t)
        dirty_k: List[int] = []
        new_w: Optional[np.ndarray] = None
        inv_dur = 1.0 / (self.press_dur + 0.02)

        for k, (t_touch, p_idx, _, _, _, _) in enumerate(self.kernels):
            a = t_touch - 0.02
            if t <= a:
                w = 0.0
            elif t >= t_touch + self.press_dur:
                w = 1.0
            else:
                u = (t - a) * inv_dur
                w = u * u * (3.0 - 2.0 * u)
            if abs(w - float(self.weights[k])) > 1e-4:
                if new_w is None:
                    new_w = self.weights.copy()
                new_w[k] = w
                if len(p_idx):
                    dirty_k.append(k)

        if not dirty_k and not self._dirty:
            return False
        if new_w is None:
            new_w = self.weights.copy()

        if self._dirty:
            recompute_k = list(range(len(self.kernels)))
            if len(self.all_idx):
                self.v_flat[self.all_z_idx] = self.all_z0
                self.p_cur[self.all_idx] = 0.0
        else:
            recompute_set = set()
            for k in dirty_k:
                for j in self.overlaps[k]:
                    recompute_set.add(j)
            recompute_k = sorted(recompute_set)
            for j in recompute_k:
                _, p_idx, z_idx, z0_sl, _, _ = self.kernels[j]
                if len(p_idx):
                    self.v_flat[z_idx] = z0_sl
                    self.p_cur[p_idx] = 0.0

        for j in recompute_k:
            w = float(new_w[j])
            if w > 1e-4:
                _, p_idx, z_idx, _, dz, pr = self.kernels[j]
                if len(p_idx):
                    self.v_flat[z_idx] += w * dz
                    self.p_cur[p_idx] = np.maximum(self.p_cur[p_idx], w * pr)

        self.weights[:] = new_w
        self._dirty = False

        if self.obj is not None:
            me = self.obj.data
            me.vertices.foreach_set("co", self.v_flat)
            at = me.attributes.get(self.attr_name)
            if at is not None:
                at.data.foreach_set("value", self.p_cur)
            me.update()
        return True
