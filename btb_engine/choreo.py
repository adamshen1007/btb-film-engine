"""POV Choreography Primitives Library (100% pure NumPy — Blender-5.1-Python import-safe).

Provides zero-moonwalk, minimum-jerk saccade, slow-mo clock integration, heading-aligned
waddle gait, natural 180-deg turning, continuous camera-tracked pickup arcs, and automated
loop/moonwalk assertions for procedural 3D first-person micro-films.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]


# ------------------------------------------------------------------ Core Scalar / Vector Math
def ss(a: float, b: float, x: ArrayLike) -> np.ndarray:
    """C1 cubic smoothstep rising from 0 at `a` to 1 at `b`."""
    denom = float(b) - float(a)
    if abs(denom) < 1e-12:
        arr = np.asarray(x, dtype=np.float64)
        return np.where(arr >= float(b), 1.0, 0.0)
    t = np.clip((np.asarray(x, dtype=np.float64) - float(a)) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mj(x: ArrayLike) -> np.ndarray:
    """C2 minimum-jerk smoothstep (`x^3 (10 - 15x + 6x^2)`) for crisp animal head saccades & turns."""
    t = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def bump(t: ArrayLike, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Smooth C1 plateau rising `a -> b` and falling `c -> d`."""
    return ss(a, b, t) * (1.0 - ss(c, d, t))


def leg(t: ArrayLike, t0: float, t1: float, a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Smooth C1 transition from `a` to `b` across `[t0, t1]`."""
    u = ss(t0, t1, t)
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.ndim > 0 and u.ndim > 0 and u.ndim == 1:
        u = u[..., None]
    elif a_arr.ndim > 0 and u.ndim > 1:
        u = u[..., None]
    return a_arr + (b_arr - a_arr) * u


def sacc(T: ArrayLike, keys: Sequence[Tuple[float, float, float]], v0: float = 0.0) -> np.ndarray:
    """Piecewise C2 minimum-jerk saccades.

    Args:
      T    : time array (seconds)
      keys : sequence of `(start_sec, new_val, dur_sec)` — typical animal saccade dur is 0.14-0.24s
      v0   : initial value before first saccade
    """
    arr = np.asarray(T, dtype=np.float64)
    out = np.full_like(arr, float(v0), dtype=np.float64)
    prev = float(v0)
    for t0, val, dur in keys:
        e = mj((arr - float(t0)) / max(float(dur), 1e-4))
        out = out + e * (float(val) - prev)
        prev = float(val)
    return out


def wob(T: ArrayLike, freq: float, seed: int, n: int = 4) -> np.ndarray:
    """Subtle deterministic multi-sine micro-drift so POV cameras never feel tripod-locked."""
    g = np.random.default_rng(int(seed))
    arr = np.asarray(T, dtype=np.float64)
    acc = np.zeros_like(arr, dtype=np.float64)
    for _ in range(int(n)):
        acc += np.sin(2.0 * math.pi * float(freq) * g.uniform(0.65, 1.45) * arr + g.uniform(0.0, 2.0 * math.pi))
    return acc / math.sqrt(max(int(n), 1))


def unit(v: np.ndarray) -> np.ndarray:
    """Normalize vectors safely along the last axis."""
    arr = np.asarray(v, dtype=np.float64)
    return arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-12)


def rotm(ax: np.ndarray, a: float) -> np.ndarray:
    """Rodrigues 3x3 rotation matrix around axis `ax` by angle `a` (radians)."""
    x, y, z = unit(np.asarray(ax, dtype=np.float64))
    c, s = math.cos(float(a)), math.sin(float(a))
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def frame(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Right-handed 3x3 frame (columns) with +X along `x` and +Z close to `z`."""
    xv = unit(np.asarray(x, dtype=np.float64))
    zv = np.asarray(z, dtype=np.float64)
    c = np.cross(zv, xv)
    if float(np.linalg.norm(c)) < 1e-8:
        ref = np.array([0.0, 1.0, 0.0]) if abs(xv[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        c = np.cross(ref, xv)
    yv = unit(c)
    return np.stack([xv, yv, np.cross(xv, yv)], axis=1)


def arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest 3x3 rotation matrix mapping unit vector `a` onto unit vector `b`."""
    av = unit(np.asarray(a, dtype=np.float64))
    bv = unit(np.asarray(b, dtype=np.float64))
    c = np.cross(av, bv)
    k = float(np.linalg.norm(c))
    if k > 1e-6:
        return rotm(c / k, math.atan2(k, float(av @ bv)))
    if float(av @ bv) < 0.0:
        ref = np.array([1.0, 0.0, 0.0]) if abs(av[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        return rotm(unit(np.cross(av, ref)), math.pi)
    return np.eye(3, dtype=np.float64)


def stretch(x: np.ndarray, k: float) -> np.ndarray:
    """Anisotropic 3x3 scale matrix stretching by factor `k` along direction `x`."""
    xv = unit(np.asarray(x, dtype=np.float64))
    return np.eye(3, dtype=np.float64) + (float(k) - 1.0) * np.outer(xv, xv)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a unit Blender quaternion `(w, x, y, z)`."""
    m = np.asarray(R, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (np.linalg.norm(q) + 1e-12)


def continuous_quats(Q: np.ndarray) -> np.ndarray:
    """Flip quaternion signs as needed so consecutive frames stay in the same hemisphere."""
    out = np.asarray(Q, dtype=np.float64).copy()
    flat = out.reshape(-1, 4)
    for i in range(1, len(flat)):
        if float(np.dot(flat[i], flat[i - 1])) < 0.0:
            flat[i] *= -1.0
    return out


def slerp_rot(Ra: np.ndarray, Rb: np.ndarray, u: float) -> np.ndarray:
    """Geodesic SO(3) interpolation between 3x3 rotation matrices `Ra -> Rb`."""
    Ra = np.asarray(Ra, dtype=np.float64)
    Rb = np.asarray(Rb, dtype=np.float64)
    uu = float(np.clip(u, 0.0, 1.0))
    if uu <= 0.0:
        return Ra.copy()
    if uu >= 1.0:
        return Rb.copy()
    dR = Ra.T @ Rb
    tr = float(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))
    ang = math.acos(tr)
    if ang < 1e-6:
        return Ra.copy()
    denom = 2.0 * math.sin(ang)
    if abs(denom) < 1e-6:
        # 180-deg geodesic fallback: extract eigenvector of dR with eigenvalue +1
        vals, vecs = np.linalg.eigh(0.5 * (dR + dR.T))
        ax = vecs[:, int(np.argmax(vals))]
    else:
        ax = np.array(
            [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
            dtype=np.float64,
        ) / denom
    return Ra @ rotm(ax, ang * uu)


def cam_matrix_from_fwd(fwd: np.ndarray, roll: float = 0.0) -> np.ndarray:
    """Blender camera 3x3 world rotation matrix (columns = `[right, up, -fwd]`, `-Z` looks along `fwd`)."""
    fv = unit(np.asarray(fwd, dtype=np.float64))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right_raw = np.cross(fv, world_up)
    if float(np.linalg.norm(right_raw)) < 1e-8:
        right_raw = np.cross(fv, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    right = unit(right_raw)
    up = np.cross(right, fv)
    R = np.stack([right, up, -fv], axis=1)
    if abs(float(roll)) > 1e-9:
        c, s = math.cos(float(roll)), math.sin(float(roll))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = R @ Rz
    return R


def body_basis(eye: np.ndarray, look: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right-handed body/camera basis: `(fwd, left, up)`."""
    fwd = unit(np.asarray(look, dtype=np.float64) - np.asarray(eye, dtype=np.float64))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left_raw = np.cross(world_up, fwd)
    if float(np.linalg.norm(left_raw)) < 1e-8:
        left_raw = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), fwd)
    left = unit(left_raw)
    up = np.cross(fwd, left)
    return fwd, left, up


# ------------------------------------------------------------------ Pure-NumPy Monotone PCHIP Spline
def pchip_interp(t_keys: np.ndarray, y_keys: np.ndarray, t_eval: ArrayLike) -> np.ndarray:
    """Pure-NumPy Fritsch-Carlson monotone cubic Hermite (PCHIP) interpolator (zero SciPy dependency!)."""
    tk = np.asarray(t_keys, dtype=np.float64)
    yk = np.asarray(y_keys, dtype=np.float64)
    was_1d = yk.ndim == 1
    if was_1d:
        yk = yk[:, None]
    n_k, n_d = yk.shape
    if n_k < 2:
        raise ValueError("pchip_interp requires at least 2 keyframes")

    h = np.diff(tk)
    if np.any(h <= 0.0):
        raise ValueError("pchip_interp requires strictly increasing t_keys")

    delta = np.diff(yk, axis=0) / h[:, None]  # (n_k-1, n_d)
    m = np.zeros_like(yk)

    if n_k == 2:
        m[0] = delta[0]
        m[1] = delta[0]
    else:
        # Interior slopes: weighted harmonic mean where adjacent secants share sign
        for i in range(1, n_k - 1):
            d0 = delta[i - 1]
            d1 = delta[i]
            same_sign = (d0 * d1) > 0.0
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = np.where(
                same_sign,
                (w1 + w2) / (w1 / np.where(same_sign, d0, 1.0) + w2 / np.where(same_sign, d1, 1.0)),
                0.0,
            )

        # Endpoint slopes (shape-preserving non-centered 3-point formula)
        def _edge_slope(h0: float, h1: float, d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
            s = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
            s = np.where(np.sign(s) != np.sign(d0), 0.0, s)
            cond = (np.sign(d0) != np.sign(d1)) & (np.abs(s) > 3.0 * np.abs(d0))
            return np.where(cond, 3.0 * d0, s)

        m[0] = _edge_slope(h[0], h[1], delta[0], delta[1])
        m[-1] = _edge_slope(h[-1], h[-2], delta[-1], delta[-2])

    te = np.asarray(t_eval, dtype=np.float64)
    orig_shape = te.shape
    tf = np.clip(te.ravel(), tk[0], tk[-1])
    idx = np.clip(np.searchsorted(tk, tf, side="right") - 1, 0, n_k - 2)
    hi = h[idx]
    u = (tf - tk[idx]) / hi
    u2 = u * u
    u3 = u2 * u

    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2

    val = (
        h00[:, None] * yk[idx]
        + h10[:, None] * (hi[:, None] * m[idx])
        + h01[:, None] * yk[idx + 1]
        + h11[:, None] * (hi[:, None] * m[idx + 1])
    )
    if was_1d:
        out = val[:, 0].reshape(orig_shape)
        return float(out) if np.ndim(t_eval) == 0 else out
    return val.reshape(orig_shape + (n_d,))


# ------------------------------------------------------------------ High-Level POV Choreography Blocks
def build_slowmo_clock(
    dur: float = 30.0,
    fps: int = 30,
    slow_window: Optional[Tuple[float, float]] = (7.9, 9.9),
    slow_factor: float = 0.20,
    dt: float = 1.0 / 480.0,
    ramp_in: float = 0.20,
    ramp_out: float = 0.21,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate a continuous slow-motion simulation clock `tau(t)` at fine step `dt`.

    Returns:
      t_f   : `(NF,)` frame times (seconds)
      t_sub : `(NF, 3)` shutter sub-frame times at `[-0.25, 0.0, +0.25] / fps`
      slow  : `(NF,)` instantaneous time-scale factor (`1.0` real-time, `slow_factor` in window)
      tau   : `(NF, 3)` monotonically increasing dilated simulation time for each shutter sample
    """
    nf = int(round(float(dur) * float(fps)))
    shutter_offs = np.array([-0.25, 0.0, +0.25], dtype=np.float64) / float(fps)

    pad = 0.15
    n_hi = int(round((float(dur) + 2.0 * pad) / float(dt))) + 2
    t_hi = np.arange(n_hi, dtype=np.float64) * float(dt) - pad

    if slow_window is not None:
        t0, t1 = float(slow_window[0]), float(slow_window[1])
        sf = float(np.clip(slow_factor, 0.02, 1.0))
        slow_hi = 1.0 - (1.0 - sf) * bump(t_hi, t0 - float(ramp_in), t0, t1, t1 + float(ramp_out))
    else:
        slow_hi = np.ones_like(t_hi)

    tau_hi = np.cumsum(slow_hi) * float(dt)
    tau_hi -= float(np.interp(0.0, t_hi, tau_hi))

    t_f = np.arange(nf, dtype=np.float64) / float(fps)
    t_sub = t_f[:, None] + shutter_offs[None, :]
    slow = np.interp(t_f, t_hi, slow_hi)
    tau = np.interp(t_sub, t_hi, tau_hi)
    return t_f, t_sub, slow, tau


def build_waddle_walk(
    t_sub: np.ndarray,
    pos_keys: np.ndarray,
    sway_hz: float = 1.9,
    lat_amp: float = 0.032,
    bob_amp: float = 0.018,
    roll_amp: float = 0.028,
    min_speed: float = 0.15,
    ground_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Generate heading-aligned lateral waddle sway + vertical bob + head roll with ZERO sideways drift.

    Args:
      t_sub     : `(NF, 3)` or `(NF,)` time samples in seconds
      pos_keys  : `(K, 4)` keyframes `[t, x, y, eye_h_or_z]`
      sway_hz   : stride cadence frequency (Hz)
      lat_amp   : lateral sway amplitude perpendicular to instantaneous path heading (metres)
      bob_amp   : vertical stride bob amplitude at 2*sway_hz (metres)
      roll_amp  : camera roll amplitude synced to weight shift (radians)
      min_speed : horizontal speed threshold below which gait smoothly fades to 0 (m/s)
      ground_fn : optional `ground_z(x, y)` added to column 3 (eye height above ground)
    """
    keys = np.asarray(pos_keys, dtype=np.float64)
    if keys.ndim != 2 or keys.shape[1] != 4:
        raise ValueError(f"pos_keys must have shape (K, 4) [t, x, y, z_or_h], got {keys.shape}")

    ts = np.asarray(t_sub, dtype=np.float64)
    base = pchip_interp(keys[:, 0], keys[:, 1:], ts)
    if ground_fn is not None:
        gz = np.asarray(ground_fn(base[..., 0], base[..., 1]), dtype=np.float64)
        base_pos = np.stack([base[..., 0], base[..., 1], gz + base[..., 2]], axis=-1)
    else:
        base_pos = base.copy()

    # Smooth central-difference path velocity for exact heading alignment
    dt_eps = 1.0e-3
    p_plus = pchip_interp(keys[:, 0], keys[:, 1:3], np.minimum(ts + dt_eps, keys[-1, 0]))
    p_minus = pchip_interp(keys[:, 0], keys[:, 1:3], np.maximum(ts - dt_eps, keys[0, 0]))
    dt_eff = np.maximum(
        np.minimum(ts + dt_eps, keys[-1, 0]) - np.maximum(ts - dt_eps, keys[0, 0]),
        1e-6,
    )
    v_xy = (p_plus - p_minus) / dt_eff[..., None]
    speed = np.hypot(v_xy[..., 0], v_xy[..., 1])

    # Unwrapped tangent heading with smooth hold when stopped
    raw_yaw = np.arctan2(v_xy[..., 1], v_xy[..., 0])
    flat_spd = speed.ravel()
    flat_yaw = raw_yaw.ravel().copy()
    moving_idx = np.nonzero(flat_spd >= max(float(min_speed) * 0.25, 1e-3))[0]
    if len(moving_idx) > 0:
        first_m = int(moving_idx[0])
        flat_yaw[:first_m] = flat_yaw[first_m]
        last_y = flat_yaw[first_m]
        for i in range(first_m + 1, len(flat_yaw)):
            if flat_spd[i] >= max(float(min_speed) * 0.25, 1e-3):
                last_y = flat_yaw[i]
            else:
                flat_yaw[i] = last_y
    yaw_move = flat_yaw.reshape(ts.shape)

    gait_w = ss(float(min_speed) * 0.5, float(min_speed) + 0.35, speed)
    phase = 2.0 * math.pi * float(sway_hz) * ts
    # Physically bound lateral sway amplitude to forward speed so lateral velocity never exceeds ~0.45x forward speed
    omega = max(2.0 * math.pi * float(sway_hz), 1e-6)
    eff_lat_amp = np.minimum(float(lat_amp), 0.45 * speed / omega)
    lat_off = gait_w * eff_lat_amp * np.sin(phase)
    bob_off = gait_w * float(bob_amp) * (-np.cos(2.0 * phase))
    roll = gait_w * float(roll_amp) * np.sin(phase)

    # Strictly perpendicular to instantaneous heading: left = (-sin(yaw), cos(yaw))
    left_x = -np.sin(yaw_move)
    left_y = np.cos(yaw_move)
    eye = base_pos.copy()
    eye[..., 0] += lat_off * left_x
    eye[..., 1] += lat_off * left_y
    eye[..., 2] += bob_off

    fwd_move = np.stack([np.cos(yaw_move), np.sin(yaw_move), np.zeros_like(yaw_move)], axis=-1)
    return {
        "eye": eye,
        "base_pos": base_pos,
        "yaw_move": yaw_move,
        "fwd_move": fwd_move,
        "speed": speed,
        "roll": roll,
        "gait_weight": gait_w,
    }


def build_turn_180(t: ArrayLike, t0: float, t1: float, yaw_from: float, yaw_to: float) -> ArrayLike:
    """Minimum-jerk natural body turn from `yaw_from` to `yaw_to` across `[t0, t1]`."""
    u = mj((np.asarray(t, dtype=np.float64) - float(t0)) / max(float(t1) - float(t0), 1e-6))
    val = float(yaw_from) + (float(yaw_to) - float(yaw_from)) * u
    return float(val) if np.ndim(t) == 0 else val


def build_tracked_pluck(
    t: ArrayLike,
    t_look: float,
    t_pop: float,
    t_lift_end: float,
    ground_pos: np.ndarray,
    hold_pos: np.ndarray,
    ground_R: np.ndarray,
    hold_R: np.ndarray,
    arc_lift: float = 0.035,
) -> Dict[str, np.ndarray]:
    """Continuous zero-discontinuity camera-tracked pickup arc from ground rest to held pose.

    Guarantees C2 continuity across `t_pop` and `t_lift_end` (zero teleportation or pop-in)
    while producing a smooth `look_weight` and `target_pos` for head/camera tracking.
    """
    gp = np.asarray(ground_pos, dtype=np.float64).reshape(3)
    hp = np.asarray(hold_pos, dtype=np.float64).reshape(3)
    gR = np.asarray(ground_R, dtype=np.float64).reshape(3, 3)
    hR = np.asarray(hold_R, dtype=np.float64).reshape(3, 3)

    is_scalar = np.ndim(t) == 0
    ta = np.asarray(t, dtype=np.float64)
    orig_shape = ta.shape
    tf = ta.ravel()

    lift_u = mj((tf - float(t_pop)) / max(float(t_lift_end) - float(t_pop), 1e-6))
    pos = (1.0 - lift_u[:, None]) * gp[None, :] + lift_u[:, None] * hp[None, :]
    pos[:, 2] += float(arc_lift) * np.sin(math.pi * lift_u)

    R_out = np.empty((len(tf), 3, 3), dtype=np.float64)
    for i, u in enumerate(lift_u):
        R_out[i] = slerp_rot(gR, hR, float(u))

    look_w = ss(float(t_look), float(t_pop), tf) * (1.0 - ss(float(t_lift_end), float(t_lift_end) + 0.35, tf))

    if is_scalar:
        return {
            "pos": pos[0],
            "R": R_out[0],
            "lift_u": float(lift_u[0]),
            "look_weight": float(look_w[0]),
            "target_pos": pos[0],
        }
    return {
        "pos": pos.reshape(orig_shape + (3,)),
        "R": R_out.reshape(orig_shape + (3, 3)),
        "lift_u": lift_u.reshape(orig_shape),
        "look_weight": look_w.reshape(orig_shape),
        "target_pos": pos.reshape(orig_shape + (3,)),
    }


# ------------------------------------------------------------------ Automated Gate Assertions
def _center_shutter(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3 and a.shape[1] == 3 and a.shape[2] == 3:
        return a[:, 1, :]
    if a.ndim == 2 and a.shape[1] == 3:
        return a
    raise ValueError(f"Expected (NF, 3) or (NF, 3, 3) vector array, got shape {a.shape}")


def assert_zero_moonwalk(
    eye: np.ndarray,
    fwd: np.ndarray,
    fps: float = 30.0,
    min_speed: float = 0.25,
    min_dot: float = 0.50,
) -> Dict[str, float]:
    """Assert that on EVERY walking frame (`horiz_speed >= min_speed`), camera looks forward (`dot >= min_dot`).

    Raises `AssertionError` with exact worst frame/time/speed/dot if any moonwalking or crab-walking occurs.
    """
    e = _center_shutter(eye)
    f = _center_shutter(fwd)
    if len(e) != len(f) or len(e) < 2:
        raise ValueError(f"eye ({e.shape}) and fwd ({f.shape}) must match with >= 2 frames")

    v_xy = np.diff(e[:, :2], axis=0) * float(fps)
    spd = np.hypot(v_xy[:, 0], v_xy[:, 1])
    f_mid = 0.5 * (f[:-1, :2] + f[1:, :2])
    f_norm = np.hypot(f_mid[:, 0], f_mid[:, 1]) + 1e-12

    walking = spd >= float(min_speed)
    n_walk = int(np.sum(walking))
    if n_walk == 0:
        return {
            "ok": True,
            "walking_frames": 0,
            "min_dot": 1.0,
            "max_speed": float(spd.max()) if len(spd) else 0.0,
        }

    v_u = v_xy[walking] / spd[walking, None]
    f_u = f_mid[walking] / f_norm[walking, None]
    dots = np.sum(v_u * f_u, axis=1)
    worst_idx_in_walk = int(np.argmin(dots))
    min_dot_val = float(dots[worst_idx_in_walk])
    walk_frames = np.nonzero(walking)[0]
    worst_frame = int(walk_frames[worst_idx_in_walk]) + 1  # 1-indexed frame

    if min_dot_val < float(min_dot):
        t_bad = (worst_frame - 1) / float(fps)
        spd_bad = float(spd[worst_frame - 1])
        raise AssertionError(
            f"Moonwalk detected at f{worst_frame:04d} (t={t_bad:.2f}s): "
            f"dot(vel_xy, fwd_xy)={min_dot_val:.3f} < {float(min_dot):.3f} at speed={spd_bad:.2f} m/s"
        )

    return {
        "ok": True,
        "walking_frames": n_walk,
        "min_dot": round(min_dot_val, 4),
        "max_speed": round(float(spd.max()), 4),
    }


def assert_loop_continuity(
    eye: np.ndarray,
    fwd: np.ndarray,
    lid: np.ndarray,
    max_eye_m: float = 0.015,
    max_fwd_deg: float = 1.5,
    max_lid_diff: float = 0.02,
) -> Dict[str, float]:
    """Assert seamless first-to-last frame loop continuity (`f0001 == f_last`) for eye, gaze, and eyelids."""
    e = _center_shutter(eye)
    f = _center_shutter(fwd)
    l = np.asarray(lid, dtype=np.float64).ravel()

    eye_err = float(np.linalg.norm(e[-1] - e[0]))
    f0 = unit(f[0])
    f1 = unit(f[-1])
    fwd_err_deg = math.degrees(math.acos(float(np.clip(np.dot(f0, f1), -1.0, 1.0))))
    lid_err = abs(float(l[-1] - l[0]))

    issues = []
    if eye_err > float(max_eye_m):
        issues.append(f"eye loop gap {eye_err * 1000.0:.2f}mm > {float(max_eye_m) * 1000.0:.1f}mm")
    if fwd_err_deg > float(max_fwd_deg):
        issues.append(f"fwd loop angle {fwd_err_deg:.2f}deg > {float(max_fwd_deg):.2f}deg")
    if lid_err > float(max_lid_diff):
        issues.append(f"lid loop diff {lid_err:.4f} > {float(max_lid_diff):.4f}")
    if issues:
        raise AssertionError("Loop continuity failed: " + "; ".join(issues))

    return {
        "ok": True,
        "eye_err_m": round(eye_err, 6),
        "fwd_err_deg": round(fwd_err_deg, 4),
        "lid_err": round(lid_err, 5),
    }


# ------------------------------------------------------------------ Bloodshot Timing & Non-Smoothstep Motion Primitives
class BeatGrid:
    """Exact drift-free beat & subdivision clock computed via rational integer nanosecond arithmetic."""

    def __init__(self, bpm: float, fps: float = 30.0) -> None:
        if float(bpm) <= 0.0:
            raise ValueError(f"bpm must be > 0, got {bpm}")
        if float(fps) <= 0.0:
            raise ValueError(f"fps must be > 0, got {fps}")
        self.bpm = float(bpm)
        self.fps = float(fps)

    def beat_ns(self, k: Union[int, float]) -> int:
        """Exact beat timestamp in integer nanoseconds (zero cumulative drift)."""
        return int(round(float(k) * 60_000_000_000.0 / self.bpm))

    def beat_s(self, k: Union[int, float]) -> float:
        """Exact beat timestamp in seconds."""
        return float(k) * 60.0 / self.bpm

    def beat_frame(self, k: Union[int, float]) -> int:
        """Nearest integer video frame for beat `k`."""
        return int(round(self.beat_s(k) * self.fps))

    def sub_s(self, beat: Union[int, float], div: int = 4) -> float:
        """Exact subdivided beat timestamp `(beat / div) * (60 / bpm)` in seconds."""
        if int(div) <= 0:
            raise ValueError(f"div must be > 0, got {div}")
        return (float(beat) / float(div)) * 60.0 / self.bpm


def spring_critically_damped(
    t: ArrayLike,
    duration: float,
    x0: ArrayLike = 0.0,
    x1: ArrayLike = 1.0,
    v0: ArrayLike = 0.0,
) -> ArrayLike:
    """Analytical critically damped spring (`zero overshoot` when `v0=0`, natural frequency `w = 6 / duration`)."""
    w = 6.0 / max(float(duration), 1e-6)
    is_scalar_t = np.ndim(t) == 0
    dt = np.maximum(np.asarray(t, dtype=np.float64), 0.0)
    x0_a = np.asarray(x0, dtype=np.float64)
    x1_a = np.asarray(x1, dtype=np.float64)
    v0_a = np.asarray(v0, dtype=np.float64)
    dx0 = x0_a - x1_a
    c2 = v0_a + w * dx0
    if not is_scalar_t and dx0.ndim > 0:
        dt_b = dt[..., None]
        val = x1_a + (dx0 + c2 * dt_b) * np.exp(-w * dt_b)
    else:
        val = x1_a + (dx0 + c2 * dt) * np.exp(-w * dt)
    if is_scalar_t and x0_a.ndim == 0 and x1_a.ndim == 0 and v0_a.ndim == 0:
        return float(val)
    return val


def spring_settle_frames(
    dist_px: float,
    duration_s: float,
    tol_px: float = 0.5,
    fps: float = 30.0,
) -> int:
    """Exact integer frame count for `spring_critically_damped` to settle within `tol_px` of target."""
    d = abs(float(dist_px))
    tol = max(float(tol_px), 1e-6)
    if d <= tol:
        return 0
    w = 6.0 / max(float(duration_s), 1e-6)
    ratio = tol / d
    # Solve (1 + u) * exp(-u) <= ratio for u = w * t via monotone Newton/bisection
    lo, hi = 0.0, max(12.0, -2.0 * math.log(max(ratio, 1e-12)) + 4.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (1.0 + mid) * math.exp(-mid) > ratio:
            lo = mid
        else:
            hi = mid
    t_settle = hi / w
    return int(math.ceil(t_settle * float(fps)))


def ease_expo_out(u: ArrayLike) -> ArrayLike:
    """Exponential fast-attack ease-out (zero lazy smoothstep S-curve; exact 0->1 endpoints)."""
    is_scalar = np.ndim(u) == 0
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    norm = 1.0 - (2.0 ** -10.0)
    val = (1.0 - (2.0 ** (-10.0 * x))) / norm
    return float(val) if is_scalar else val


def ease_snap(u: ArrayLike) -> ArrayLike:
    """Snappy quartic fast-attack deceleration (`1 - (1 - u)^4`, crisp mechanical/organic stop)."""
    is_scalar = np.ndim(u) == 0
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    val = 1.0 - (1.0 - x) ** 4
    return float(val) if is_scalar else val


def anticipate_and_snap(u: ArrayLike, pullback: float = 0.14) -> ArrayLike:
    """Classic animation anticipation pullback (`0 -> -pullback`) followed by fast-attack snap to `1.0`."""
    is_scalar = np.ndim(u) == 0
    x = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    pb = abs(float(pullback))
    split = 0.22
    # Phase 1 [0..split]: smooth quadratic wind-up to -pb
    u1 = np.clip(x / split, 0.0, 1.0)
    y1 = -pb * np.sin(0.5 * math.pi * u1)
    # Phase 2 [split..1]: exponential-out snap from -pb -> +1.0
    u2 = np.clip((x - split) / (1.0 - split), 0.0, 1.0)
    y2 = -pb + (1.0 + pb) * ease_expo_out(u2)
    val = np.where(x <= split, y1, y2)
    return float(val) if is_scalar else val


class ArcLengthPath:
    """Constant-speed arc-length parameterized smooth path through arbitrary 2D/3D waypoints."""

    def __init__(self, waypoints: Sequence[Sequence[float]], samples_per_seg: int = 32) -> None:
        pts = np.asarray(waypoints, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[0] < 2:
            raise ValueError(f"ArcLengthPath requires (K>=2, D) waypoints, got {pts.shape}")
        self.waypoints = pts
        self.dim = int(pts.shape[1])

        # Parameterize raw chord knots via pure-NumPy PCHIP spline for smooth overshoot-free path
        seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        seg_lens = np.maximum(seg_lens, 1e-6)
        t_knots = np.concatenate([[0.0], np.cumsum(seg_lens)])
        n_dense = max(16, (len(pts) - 1) * max(8, int(samples_per_seg))) + 1
        t_dense = np.linspace(0.0, t_knots[-1], n_dense, dtype=np.float64)
        self._dense_pts = pchip_interp(t_knots, pts, t_dense)
        ds = np.linalg.norm(np.diff(self._dense_pts, axis=0), axis=1)
        self._s_grid = np.concatenate([[0.0], np.cumsum(ds)])
        self.length = float(self._s_grid[-1])

    def eval_s(self, s: ArrayLike) -> np.ndarray:
        """Evaluate path position at arc distance `s in [0, self.length]` (constant speed!)."""
        is_scalar = np.ndim(s) == 0
        sq = np.clip(np.asarray(s, dtype=np.float64), 0.0, self.length)
        flat = sq.ravel()
        cols = [np.interp(flat, self._s_grid, self._dense_pts[:, d]) for d in range(self.dim)]
        out = np.stack(cols, axis=1)
        if is_scalar:
            return out[0]
        return out.reshape(sq.shape + (self.dim,))

    def eval_u(self, u: ArrayLike) -> np.ndarray:
        """Evaluate path position at normalized arc fraction `u in [0, 1]`."""
        return self.eval_s(np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0) * self.length)

    def tangent_u(self, u: ArrayLike) -> np.ndarray:
        """Unit tangent vector at normalized arc fraction `u in [0, 1]`."""
        is_scalar = np.ndim(u) == 0
        ua = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        eps = 1.0e-4
        u_lo = np.maximum(0.0, ua - eps)
        u_hi = np.minimum(1.0, ua + eps)
        p_lo = self.eval_u(u_lo)
        p_hi = self.eval_u(u_hi)
        tan = unit(p_hi - p_lo)
        return tan if not is_scalar else tan.reshape(self.dim)
