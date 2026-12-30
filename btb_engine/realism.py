"""Hyper-Realism Procedural Primitives for Blender 5.1 Cycles POV Micro-Films.

Strictly Blender-5.1-Python import-safe:
  - ZERO top-level `bpy`, `mathutils`, `PIL`, `scipy`, `cv2`, `skimage`, `numba`, or `OpenEXR` imports!
  - All Blender scene bindings lazy-import `bpy` only when invoked inside Blender.
  - ZERO ambient-occlusion shader nodes and `emission_sampling = 'NONE'` enforced everywhere.

Four pillars matching & surpassing the Opus 5.6 Squirrel photorealism bar:
  1. `ShadowBody`        : Mandatory self-shadowing animal silhouette mesh + furry shadow curves.
  2. `MicroEcology`      : 5-layer micro-ecology gate, organic flared root collars, Opus `in_wedge`
                           sun-shaft gap carver, and ground-hugging curled litter sampler.
  3. `CinematicLighting` : Authentic shallow macro DOF optical profile + Blender 5.1 backlit
                           `MULTIPLE_SCATTERING`/`NISHITA` sky with aerosol haze & high clouds.
  4. `ClumpedFur`        : 2-layer dense curly undercoat (70%) + tapered clumped guard hairs (30%).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from btb_engine.choreo import continuous_quats, mat_to_quat, rotm, unit
from btb_engine.cycles_core import disable_emission_mis, enforce_no_emission_sampling

# ------------------------------------------------------------------ 1. ShadowBody
# Ellipsoid tuples: (center_xyz, radii_xyz, roll_x_rad, fur_len_m, n_hairs)
# Local POV frame: +x ahead, +y left, +z up, eye at origin (0, 0, 0).
SPECIES_SHADOW_PRESETS: Dict[str, Dict[str, Any]] = {
    "squirrel": {
        "fur_radius_m": 0.000045,
        "ellipsoids": [
            ((-0.012, 0.0, -0.004), (0.024, 0.0165, 0.017), 0.0, 0.0045, 700),     # cranium
            ((+0.008, 0.0, -0.010), (0.013, 0.0090, 0.009), 0.0, 0.0020, 200),     # snout
            ((-0.085, 0.0, -0.030), (0.070, 0.0270, 0.030), 0.0, 0.0090, 2200),    # trunk
            ((-0.135, 0.0, -0.034), (0.040, 0.0340, 0.034), 0.0, 0.0100, 1400),    # haunches
            ((-0.225, 0.0, -0.020), (0.085, 0.0160, 0.018), 0.0, 0.0340, 4400),    # bushy tail
            ((-0.028, +0.0125, +0.024), (0.0050, 0.0062, 0.0145), +0.22, 0.0022, 240),  # left ear
            ((-0.028, -0.0125, +0.024), (0.0050, 0.0062, 0.0145), -0.22, 0.0022, 240),  # right ear
        ],
        "ear_tufts": [
            ((-0.028, +0.0155, +0.036), (0.0014, 0.0018, 0.0016), (-0.25, +0.16, 1.0), (0.010, 0.019), 140),
            ((-0.028, -0.0155, +0.036), (0.0014, 0.0018, 0.0016), (-0.25, -0.16, 1.0), (0.010, 0.019), 140),
        ],
    },
    "otter": {
        "fur_radius_m": 0.000075,
        "ellipsoids": [
            ((-0.024, 0.0, -0.008), (0.056, 0.046, 0.036), 0.0, 0.008, 800),       # flat sleek skull
            ((+0.024, 0.0, -0.018), (0.028, 0.024, 0.020), 0.0, 0.005, 300),       # broad whiskered snout
            ((-0.195, 0.0, -0.046), (0.175, 0.072, 0.068), 0.0, 0.014, 2400),      # streamlined long torso
            ((-0.345, 0.0, -0.058), (0.095, 0.078, 0.072), 0.0, 0.014, 1500),      # muscular haunches
            ((-0.550, 0.0, -0.072), (0.190, 0.038, 0.032), 0.0, 0.012, 2400),      # tapered rudder tail
            ((-0.046, +0.042, +0.014), (0.011, 0.008, 0.012), +0.35, 0.004, 180),  # compact round left ear
            ((-0.046, -0.042, +0.014), (0.011, 0.008, 0.012), -0.35, 0.004, 180),  # compact round right ear
        ],
        "ear_tufts": [],
    },
    "fox": {
        "fur_radius_m": 0.000090,
        "ellipsoids": [
            ((-0.032, 0.0, -0.006), (0.065, 0.048, 0.046), 0.0, 0.014, 900),       # vulpine cranium
            ((+0.040, 0.0, -0.022), (0.052, 0.022, 0.020), 0.0, 0.006, 300),       # narrow pointed muzzle
            ((-0.240, 0.0, -0.075), (0.195, 0.088, 0.096), 0.0, 0.026, 2400),      # lithe torso
            ((-0.410, 0.0, -0.088), (0.105, 0.094, 0.098), 0.0, 0.028, 1500),      # agile haunches
            ((-0.650, 0.0, -0.105), (0.215, 0.062, 0.066), 0.0, 0.062, 3800),      # signature mega-brush tail
            ((-0.058, +0.038, +0.068), (0.018, 0.016, 0.048), +0.18, 0.008, 320),  # tall triangular left ear
            ((-0.058, -0.038, +0.068), (0.018, 0.016, 0.048), -0.18, 0.008, 320),  # tall triangular right ear
        ],
        "ear_tufts": [
            ((-0.062, +0.044, +0.110), (0.004, 0.004, 0.005), (-0.18, +0.12, 1.0), (0.012, 0.024), 120),
            ((-0.062, -0.044, +0.110), (0.004, 0.004, 0.005), (-0.18, -0.12, 1.0), (0.012, 0.024), 120),
        ],
    },
    "red_panda": {
        "fur_radius_m": 0.000085,
        "ellipsoids": [
            ((-0.026, 0.0, -0.006), (0.058, 0.054, 0.048), 0.0, 0.018, 900),       # broad fluffy round head
            ((+0.024, 0.0, -0.020), (0.026, 0.024, 0.020), 0.0, 0.006, 250),       # short blunt snout
            ((-0.205, 0.0, -0.060), (0.165, 0.092, 0.088), 0.0, 0.028, 2300),      # arched plush torso
            ((-0.345, 0.0, -0.072), (0.098, 0.096, 0.092), 0.0, 0.028, 1500),      # plump haunches
            ((-0.575, 0.0, -0.065), (0.205, 0.058, 0.060), 0.0, 0.052, 3600),      # iconic thick ringed tail
            ((-0.046, +0.044, +0.054), (0.016, 0.015, 0.032), +0.26, 0.010, 280),  # fluffy pointed left ear
            ((-0.046, -0.044, +0.054), (0.016, 0.015, 0.032), -0.26, 0.010, 280),  # fluffy pointed right ear
        ],
        "ear_tufts": [
            ((-0.048, +0.052, +0.082), (0.004, 0.004, 0.004), (-0.15, +0.22, 1.0), (0.014, 0.026), 130),
            ((-0.048, -0.052, +0.082), (0.004, 0.004, 0.004), (-0.15, -0.22, 1.0), (0.014, 0.026), 130),
        ],
    },
    "panda": {
        "fur_radius_m": 0.000140,
        "ellipsoids": [
            ((-0.070, 0.0, -0.012), (0.145, 0.148, 0.132), 0.0, 0.036, 1500),      # iconic big round bear skull
            ((+0.065, 0.0, -0.058), (0.068, 0.062, 0.054), 0.0, 0.014, 450),       # blunt bear muzzle
            ((-0.420, 0.0, -0.210), (0.340, 0.255, 0.265), 0.0, 0.052, 3200),      # heavy barrel torso
            ((-0.730, 0.0, -0.240), (0.215, 0.245, 0.245), 0.0, 0.050, 2100),      # broad haunches
            ((-0.945, 0.0, -0.220), (0.075, 0.062, 0.065), 0.0, 0.042, 750),       # short fluffy pom-pom tail
            ((-0.095, +0.118, +0.128), (0.038, 0.034, 0.048), +0.28, 0.018, 450),  # round bear left ear
            ((-0.095, -0.118, +0.128), (0.038, 0.034, 0.048), -0.28, 0.018, 450),  # round bear right ear
        ],
        "ear_tufts": [],
    },
}


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ellipsoid_tris(n_lat: int, n_lon: int) -> np.ndarray:
    tris: List[Tuple[int, int, int]] = []
    for i in range(n_lat - 1):
        row0 = i * n_lon
        row1 = (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = row0 + j, row0 + jn, row1 + jn, row1 + j
            tris.append((a, b, c))
            tris.append((a, c, d))
    return np.asarray(tris, dtype=np.int32)


def build_shadow_body_mesh(
    species: str = "otter",
    custom_spec: Optional[Dict[str, Any]] = None,
    seed: int = 4,
    k_pts: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate pure-NumPy shadow-caster animal body mesh + furry silhouette curves in POV frame.

    Local POV frame: `+x` ahead, `+y` left, `+z` up, eye at origin `(0, 0, 0)`.

    Returns:
      V         : `(M, 3)` float32 body vertices
      F         : `(T, 3)` int32 triangle indices
      fur_pts   : `(N, K, 3)` float32 shadow silhouette curves (~6k-12k curves)
      fur_radii : `(N, K)` float32 tapered strand radii (metres)
    """
    if custom_spec is not None:
        spec = custom_spec
    else:
        key = species.strip().lower()
        if key not in SPECIES_SHADOW_PRESETS:
            raise ValueError(f"Unknown shadow species {species!r}; valid: {sorted(SPECIES_SHADOW_PRESETS)}")
        spec = SPECIES_SHADOW_PRESETS[key]

    g = np.random.default_rng(int(seed))
    n_lon = 22
    n_lat = 13
    a = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    b = np.linspace(1e-3, math.pi - 1e-3, n_lat)
    # Unit sphere points (n_lat * n_lon, 3)
    S = np.stack(
        [
            np.cos(b)[:, None] * np.ones_like(a)[None, :],
            np.sin(b)[:, None] * np.cos(a)[None, :],
            np.sin(b)[:, None] * np.sin(a)[None, :],
        ],
        axis=-1,
    ).reshape(-1, 3)
    base_f = _ellipsoid_tris(n_lat, n_lon)

    V_parts: List[np.ndarray] = []
    F_parts: List[np.ndarray] = []
    H_roots: List[np.ndarray] = []
    H_dirs: List[np.ndarray] = []
    H_lens: List[np.ndarray] = []
    v_off = 0

    for center, radii, tilt_x, fur_len, n_hairs in spec["ellipsoids"]:
        c_arr = np.asarray(center, dtype=np.float64)
        r_arr = np.asarray(radii, dtype=np.float64)
        T = _rx(-float(tilt_x))
        v_e = (S * r_arr) @ T.T + c_arr
        V_parts.append(v_e)
        F_parts.append(base_f + v_off)
        v_off += len(v_e)

        nh = int(n_hairs)
        d = g.normal(size=(nh, 3))
        d = unit(d)
        p = (d * r_arr) @ T.T + c_arr
        # True outward ellipsoid normal, blended gently with trailing airflow (-x) & organic scatter
        n_out = unit((d / np.maximum(r_arr, 1e-6)) @ T.T)
        q = unit(n_out + np.array([-0.55, 0.0, 0.05], dtype=np.float64) + g.normal(0.0, 0.18, (nh, 3)))
        # Guarantee every shadow curve projects strictly outward from its ellipsoid surface!
        dot_out = np.sum(q * n_out, axis=1, keepdims=True)
        q = unit(np.where(dot_out < 0.15, q + (0.35 - dot_out) * n_out, q))
        H_roots.append(p)
        H_dirs.append(q)
        H_lens.append(float(fur_len) * g.uniform(0.65, 1.18, nh))

    for center, spread, direction, len_range, n_tuft in spec.get("ear_tufts", ()):
        nt = int(n_tuft)
        p = np.asarray(center, dtype=np.float64) + g.normal(0.0, np.asarray(spread, dtype=np.float64), (nt, 3))
        q = unit(np.asarray(direction, dtype=np.float64) + g.normal(0.0, 0.13, (nt, 3)))
        H_roots.append(p)
        H_dirs.append(q)
        H_lens.append(g.uniform(float(len_range[0]), float(len_range[1]), nt))

    V = np.concatenate(V_parts, axis=0).astype(np.float32)
    F = np.concatenate(F_parts, axis=0).astype(np.int32)

    roots_all = np.concatenate(H_roots, axis=0)
    dirs_all = np.concatenate(H_dirs, axis=0)
    lens_all = np.concatenate(H_lens, axis=0)
    n_total = len(roots_all)
    K = max(3, int(k_pts))
    w = np.linspace(0.0, 1.0, K, dtype=np.float64)

    pts = roots_all[:, None, :] + dirs_all[:, None, :] * (w[None, :] * lens_all[:, None])[..., None]
    pts[..., 2] -= 0.18 * lens_all[:, None] * (w[None, :] ** 2)

    taper = np.interp(w, [0.0, 0.33, 0.67, 1.0], [1.0, 0.90, 0.60, 0.12])
    base_rad = float(spec.get("fur_radius_m", 0.00008))
    radii_out = (taper[None, :] * np.full((n_total, 1), base_rad, dtype=np.float64)).astype(np.float32)
    return V, F, pts.astype(np.float32), radii_out


def _animate_blender_slot(o: Any, path: str, frames: np.ndarray, vals: np.ndarray) -> None:
    import bpy
    from bpy_extras import anim_utils

    ad = o.animation_data or o.animation_data_create()
    if not ad.action:
        act = bpy.data.actions.new(o.name)
        slot = act.slots.new(id_type="OBJECT", name=o.name)
        ad.action = act
        ad.action_slot = slot
    cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)
    vals_2d = np.asarray(vals, dtype=np.float64).reshape(len(frames), -1)
    for k in range(vals_2d.shape[1]):
        fc = cb.fcurves.new(path, index=k)
        fc.keyframe_points.add(len(frames))
        fc.keyframe_points.foreach_set("co", np.stack([frames, vals_2d[:, k]], axis=1).ravel())
        fc.keyframe_points.foreach_set("interpolation", np.full(len(frames), 1, dtype=np.int32))
        fc.extrapolation = "CONSTANT"
        fc.update()


def attach_shadow_body(
    track_eye: np.ndarray,
    track_fwd: np.ndarray,
    track_up: np.ndarray,
    fps: float = 30.0,
    species: str = "otter",
    active_mask: Optional[np.ndarray] = None,
    custom_spec: Optional[Dict[str, Any]] = None,
    seed: int = 4,
    name_prefix: str = "btb_shadow_body",
) -> Tuple[Any, Any]:
    """Create Cycles `shadow_only` animal body mesh + furry shadow curves driven along the POV track.

    Strictly sets `visible_camera = visible_diffuse = visible_glossy = visible_transmission =
    visible_volume_scatter = False` and `visible_shadow = True` so the animal casts authentic
    furry self-shadows onto terrain, water, snow, and trunks without ever blocking the POV camera!
    """
    import bpy
    from btb_engine.cycles_core import material as bl_material
    from btb_engine.cycles_core import mesh as bl_mesh
    from btb_engine.cycles_core import obj as bl_obj

    _ = float(fps)  # preserved for API parity / caller timing diagnostics
    V, F, fur_pts, fur_radii = build_shadow_body_mesh(species=species, custom_spec=custom_spec, seed=seed)

    # Dark matte Cycles shadow-body shader (ZERO AO, ZERO Emission MIS!)
    mat, t = bl_material(f"{name_prefix}_mat")
    if t is not None:
        t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeBsdfDiffuse", {0: (0.03, 0.015, 0.008, 1.0)})})
        disable_emission_mis(mat)

    body_obj = bl_obj(bl_mesh(f"{name_prefix}_mesh", V, F, mat=mat), f"{name_prefix}_mesh")

    # Build Blender 5.1 Curves datablock for soft furry silhouette shadow edges
    n_curves, k_pts, _ = fur_pts.shape
    cu = bpy.data.hair_curves.new(f"{name_prefix}_fur")
    cu.add_curves([k_pts] * n_curves)
    cu.attributes["position"].data.foreach_set("vector", fur_pts.ravel())
    rad_attr = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
    rad_attr.data.foreach_set("value", fur_radii.ravel())
    cu.materials.append(mat)
    cu.update_tag()
    fur_obj = bl_obj(cu, f"{name_prefix}_fur")

    # Normalize track arrays to flat sub-frame stream (NF*3, 3) or (NF, 3)
    eye_a = np.asarray(track_eye, dtype=np.float64)
    fwd_a = np.asarray(track_fwd, dtype=np.float64)
    up_a = np.asarray(track_up, dtype=np.float64)
    if eye_a.ndim == 3 and eye_a.shape[1] == 3:
        nf = eye_a.shape[0]
        frames = (np.arange(nf, dtype=np.float64)[:, None] + np.array([-0.25, 0.0, +0.25], dtype=np.float64)).ravel()
        loc = eye_a.reshape(-1, 3).copy()
        fv = unit(fwd_a.reshape(-1, 3))
        uv = unit(up_a.reshape(-1, 3))
    else:
        nf = eye_a.shape[0]
        frames = np.arange(nf, dtype=np.float64)
        loc = eye_a.reshape(-1, 3).copy()
        fv = unit(fwd_a.reshape(-1, 3))
        uv = unit(up_a.reshape(-1, 3))

    if active_mask is not None:
        mask = np.asarray(active_mask, dtype=bool).ravel()
        if len(mask) == nf and len(loc) == nf * 3:
            mask = np.repeat(mask, 3)
        loc[~mask] = np.array([0.0, 0.0, -25.0], dtype=np.float64)

    lv = unit(np.cross(uv, fv))
    uv_orth = np.cross(fv, lv)
    quats = np.empty((len(loc), 4), dtype=np.float64)
    for i in range(len(loc)):
        R_i = np.stack([fv[i], lv[i], uv_orth[i]], axis=1)
        quats[i] = mat_to_quat(R_i)
    quats = continuous_quats(quats)

    for ob in (body_obj, fur_obj):
        ob.visible_camera = False
        ob.visible_diffuse = False
        ob.visible_glossy = False
        ob.visible_transmission = False
        ob.visible_volume_scatter = False
        ob.visible_shadow = True
        ob.rotation_mode = "QUATERNION"
        _animate_blender_slot(ob, "location", frames, loc)
        _animate_blender_slot(ob, "rotation_quaternion", frames, quats)
        ob.cycles.use_motion_blur = True

    return body_obj, fur_obj


class ShadowBody:
    """Namespace wrapper for mandatory self-shadowing POV animal silhouettes."""

    SPECIES_SHADOW_PRESETS = SPECIES_SHADOW_PRESETS
    build_shadow_body_mesh = staticmethod(build_shadow_body_mesh)
    attach_shadow_body = staticmethod(attach_shadow_body)


# ------------------------------------------------------------------ 2. MicroEcology
REQUIRED_ECOLOGY_LAYERS: Tuple[str, ...] = (
    "ground_base",
    "moss_or_gravel",
    "curled_litter",
    "vertical_understory",
    "surface_imperfections",
)


def root_flare_collar(
    base_xy: Sequence[float],
    base_z: float,
    radius: float,
    flare_mult: float = 1.55,
    height: float = 0.22,
    n_seg: int = 20,
    n_ring: int = 8,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate an organic buttress-flared root collar mesh grounding any trunk cleanly into terrain.

    Eliminates unnatural straight cylinders poking abruptly into flat ground by burying a
    multi-lobed root skirt (`-0.035m`) and tapering smoothly up into the trunk shaft at `+height`.

    Returns:
      V  : `(n_ring * n_seg, 3)` float32 vertices
      F  : `(T, 3)` int32 triangle faces
      uv : `(n_ring * n_seg, 2)` float32 cylindrical UVs
      c  : `(n_ring * n_seg,)` float32 blend mask (`0.0` mossy root base -> `1.0` upper trunk bark)
    """
    bx, by = float(base_xy[0]), float(base_xy[1])
    bz = float(base_z)
    r0 = max(float(radius), 0.005)
    fm = max(float(flare_mult), 1.05)
    h = max(float(height), 0.02)
    ns = max(6, int(n_seg))
    nr = max(3, int(n_ring))

    g = np.random.default_rng(int(seed))
    n_lobes = int(g.integers(3, 6))
    ph1 = float(g.uniform(0.0, 2.0 * math.pi))
    ph2 = float(g.uniform(0.0, 2.0 * math.pi))
    lobe_amp = float(g.uniform(0.14, 0.26))
    sub_amp = float(g.uniform(0.05, 0.11))

    # Vertical parameter v in [0..1] maps from buried skirt (bz - 0.035) to top of flare (bz + h)
    v_lin = np.linspace(0.0, 1.0, nr, dtype=np.float64)
    z_rings = (bz - 0.035) + (h + 0.035) * v_lin
    # Smooth exponential-power flare decay from ground up to trunk
    flare_prof = (1.0 - v_lin) ** 2.15

    theta = np.linspace(0.0, 2.0 * math.pi, ns, endpoint=False, dtype=np.float64)
    lobe_mod = 1.0 + lobe_amp * np.cos(n_lobes * theta + ph1) + sub_amp * np.sin((n_lobes * 2 - 1) * theta + ph2)

    verts = np.empty((nr, ns, 3), dtype=np.float64)
    uvs = np.empty((nr, ns, 2), dtype=np.float64)
    c_mask = np.empty((nr, ns), dtype=np.float64)

    for i in range(nr):
        fp = float(flare_prof[i])
        r_ring = r0 * (1.0 + (fm - 1.0) * fp * lobe_mod)
        # Subtle organic root-ridge height undulation near base
        z_und = 0.012 * fp * np.cos(n_lobes * theta + ph1)
        verts[i, :, 0] = bx + r_ring * np.cos(theta)
        verts[i, :, 1] = by + r_ring * np.sin(theta)
        verts[i, :, 2] = z_rings[i] + z_und
        uvs[i, :, 0] = theta / (2.0 * math.pi)
        uvs[i, :, 1] = v_lin[i]
        c_mask[i, :] = v_lin[i]

    F = _ellipsoid_tris(nr, ns)
    return (
        verts.reshape(-1, 3).astype(np.float32),
        F,
        uvs.reshape(-1, 2).astype(np.float32),
        c_mask.ravel().astype(np.float32),
    )


def carve_sun_gap(
    xy: np.ndarray,
    origin: Tuple[float, float] = (0.0, 0.0),
    sun_az: float = 0.61,
    half_angle: float = 0.22,
    rmax: float = 24.0,
) -> Union[bool, np.ndarray]:
    """Exact Opus 5.6 `in_wedge` sunlight-shaft carver returning True for points inside the sun gap.

    Scatterers keep trees/canopy outside the wedge (`keep = ~carve_sun_gap(xy, ...)`) so warm
    golden sunlight streams unobstructed onto the hero trail and foraging clearing!
    """
    arr = np.asarray(xy, dtype=np.float64)
    was_single = arr.ndim == 1
    pts = arr.reshape(1, 2) if was_single else arr
    dx = pts[:, 0] - float(origin[0])
    dy = pts[:, 1] - float(origin[1])
    dist = np.hypot(dx, dy)
    ang_diff = (np.arctan2(dy, dx) - float(sun_az) + math.pi) % (2.0 * math.pi) - math.pi
    inside = (dist < float(rmax)) & (np.abs(ang_diff) < float(half_angle))
    return bool(inside[0]) if was_single else inside


def sample_curled_litter_transforms(
    n: int,
    bounds_xy: Sequence[Any],
    ground_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    seed: int = 7,
    n_variants: int = 24,
    slope_eps: float = 0.04,
) -> Dict[str, np.ndarray]:
    """Sample ground-hugging, terrain-aligned poses for curled leaves, petals, needles, and twigs.

    Guarantees ZERO floating litter: every instance aligns to the local ground slope normal
    with a small organic resting clearance (`+2..10mm`) and varied curl roll/pitch/scale.
    """
    g = np.random.default_rng(int(seed))
    count = int(n)
    if len(bounds_xy) == 2 and hasattr(bounds_xy[0], "__len__"):
        x_lo, x_hi = float(bounds_xy[0][0]), float(bounds_xy[0][1])
        y_lo, y_hi = float(bounds_xy[1][0]), float(bounds_xy[1][1])
    elif len(bounds_xy) == 4:
        x_lo, x_hi, y_lo, y_hi = (float(v) for v in bounds_xy)
    else:
        raise ValueError("bounds_xy must be ((xmin, xmax), (ymin, ymax)) or (xmin, xmax, ymin, ymax)")

    xs = g.uniform(x_lo, x_hi, count)
    ys = g.uniform(y_lo, y_hi, count)
    zs = np.asarray(ground_fn(xs, ys), dtype=np.float64)

    # Local terrain slope via central finite differences so every leaf hugs slopes cleanly
    eps = float(slope_eps)
    dz_dx = (np.asarray(ground_fn(xs + eps, ys), dtype=np.float64) - np.asarray(ground_fn(xs - eps, ys), dtype=np.float64)) / (2.0 * eps)
    dz_dy = (np.asarray(ground_fn(xs, ys + eps), dtype=np.float64) - np.asarray(ground_fn(xs, ys - eps), dtype=np.float64)) / (2.0 * eps)

    # Align XYZ Euler angles to terrain slope + gentle organic curled-leaf tilt (<= 14 deg)
    slope_rx = np.arctan(dz_dy)
    slope_ry = -np.arctan(dz_dx)
    rx = slope_rx + g.normal(0.0, 0.14, count)
    ry = slope_ry + g.normal(0.0, 0.14, count)
    rz = g.uniform(0.0, 2.0 * math.pi, count)

    # Ground-hugging vertical lift (2mm..10mm for organic layering without ever floating)
    lift = g.uniform(0.002, 0.010, count)
    pos = np.stack([xs, ys, zs + lift], axis=1).astype(np.float32)
    eul = np.stack([rx, ry, rz], axis=1).astype(np.float32)

    s_base = g.uniform(0.72, 1.38, count)
    scl = np.stack(
        [
            s_base * g.uniform(0.88, 1.15, count),
            s_base * g.uniform(0.85, 1.15, count),
            s_base * g.uniform(0.80, 1.25, count),
        ],
        axis=1,
    ).astype(np.float32)
    variant_idx = g.integers(0, max(20, int(n_variants)), size=count, dtype=np.int32)
    return {"pos": pos, "eul": eul, "scl": scl, "variant_idx": variant_idx}


def verify_ecology_layers(
    manifest_dict: Dict[str, Any],
    min_near_density_per_m2: float = 25.0,
) -> Dict[str, Any]:
    """L1 Micro-Ecology assertion gate: fails M1 if any of the 5 layers is missing/empty or too sparse."""
    layers = manifest_dict.get("layers", manifest_dict)
    missing: List[str] = []
    empty: List[str] = []
    issues: List[str] = []

    for layer in REQUIRED_ECOLOGY_LAYERS:
        if layer not in layers:
            missing.append(layer)
            issues.append(f"Missing required micro-ecology layer: {layer!r}")
            continue
        entry = layers[layer]
        if isinstance(entry, bool):
            ok_entry = entry
        elif isinstance(entry, (int, float)):
            ok_entry = entry > 0
        elif isinstance(entry, dict):
            enabled = entry.get("enabled", True)
            cnt = entry.get("count", entry.get("instances", 1))
            ok_entry = bool(enabled) and (float(cnt) > 0)
        elif isinstance(entry, (list, tuple, set)):
            ok_entry = len(entry) > 0
        else:
            ok_entry = bool(entry)
        if not ok_entry:
            empty.append(layer)
            issues.append(f"Micro-ecology layer {layer!r} is disabled or has 0 instances")

    density_raw = manifest_dict.get("near_density_per_m2")
    if density_raw is None:
        near_cnt = manifest_dict.get("near_instance_count")
        near_area = manifest_dict.get("near_area_m2")
        if near_cnt is not None and near_area and float(near_area) > 0.0:
            near_density = float(near_cnt) / float(near_area)
        else:
            near_density = 0.0
    else:
        near_density = float(density_raw)

    if near_density < float(min_near_density_per_m2):
        issues.append(
            f"Near-ground micro-ecology density {near_density:.1f}/m^2 < minimum {float(min_near_density_per_m2):.1f}/m^2"
        )

    return {
        "ok": len(issues) == 0,
        "required_layers": list(REQUIRED_ECOLOGY_LAYERS),
        "missing_layers": missing,
        "empty_layers": empty,
        "near_density_per_m2": round(near_density, 2),
        "min_near_density_per_m2": float(min_near_density_per_m2),
        "issues": issues,
    }


class MicroEcology:
    """Namespace wrapper for the 5-Layer Micro-Ecology Law and organic terrain/canopy helpers."""

    REQUIRED_ECOLOGY_LAYERS = REQUIRED_ECOLOGY_LAYERS
    root_flare_collar = staticmethod(root_flare_collar)
    carve_sun_gap = staticmethod(carve_sun_gap)
    sample_curled_litter_transforms = staticmethod(sample_curled_litter_transforms)
    verify_ecology_layers = staticmethod(verify_ecology_layers)


# ------------------------------------------------------------------ 3. CinematicLighting & Macro Shallow DOF
def macro_dof_profile(eye_height_m: float) -> Tuple[float, float, float, str]:
    """Recommend optical shallow macro DOF `(fstop_walk, fstop_hero, focus_hero_m, notes)` by eye height.

    Enforces authentic shallow macro bokeh (`f/2.2-f/3.5` for 0.06-0.35m eye height,
    `f/2.8-f/4.2` for larger subjects) instead of flat deep-focus smartphone f/8 looks!
    """
    h = max(0.03, float(eye_height_m))
    if h <= 0.18:
        return (
            2.6,
            2.2,
            0.18,
            f"Ultra-macro eye_h={h:.2f}m: creamy f/2.2 hero bokeh @ 18cm focus, f/2.6 travel DOF",
        )
    if h <= 0.35:
        return (
            3.2,
            2.6,
            0.25,
            f"Small-animal macro eye_h={h:.2f}m: crisp paws @ 25cm with f/2.6 bokeh separation, f/3.2 walk",
        )
    if h <= 0.65:
        return (
            3.8,
            3.0,
            0.31,
            f"Mid-sized POV eye_h={h:.2f}m: f/3.0 hero foraging shallow DOF @ 31cm, f/3.8 walk",
        )
    return (
        4.2,
        3.4,
        0.35,
        f"Large-animal POV eye_h={h:.2f}m: f/3.4 hero shallow DOF @ 35cm, f/4.2 walk",
    )


def setup_backlit_sky_and_sun(
    sun_az_deg: float = 35.0,
    sun_el_deg: float = 24.0,
    sun_energy: float = 5.2,
    sky_strength: float = 0.18,
    aerosol_density: float = 2.2,
    sun_color: Tuple[float, float, float] = (1.0, 0.86, 0.68),
    altitude: float = 200.0,
    air_density: float = 1.0,
    cloud_mix: float = 0.62,
    sc: Any = None,
) -> Tuple[Any, Any]:
    """Configure Blender 5.1 backlit `MULTIPLE_SCATTERING`/`NISHITA` sky + high clouds + warm sun disc.

    Strictly ZERO ambient-occlusion shader nodes and `emission_sampling = 'NONE'` enforced!
    Returns `(sun_obj, world)`.
    """
    import bpy
    from mathutils import Vector
    from btb_engine.cycles_core import NT, obj as bl_obj

    scene = sc if sc is not None else bpy.context.scene
    az = math.radians(float(sun_az_deg))
    el = math.radians(float(sun_el_deg))
    sun_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)

    sun_light = bpy.data.lights.new("btb_sun", "SUN")
    sun_light.energy = float(sun_energy)
    sun_light.angle = 0.0093  # real 0.53-deg solar disc angular diameter
    sun_light.color = tuple(float(c) for c in sun_color)
    sun_obj = bl_obj(sun_light, "btb_sun")
    sun_obj.rotation_mode = "QUATERNION"
    sun_obj.rotation_quaternion = Vector(sun_dir.tolist()).to_track_quat("Z", "Y")

    world = bpy.data.worlds.new("btb_backlit_sky")
    scene.world = world
    world.use_nodes = True
    t = NT(world.node_tree, clear=True)
    sky = t.n("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except (TypeError, ValueError):
        sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = el
    sky.sun_rotation = math.pi * 0.5 - az
    sky.altitude = float(altitude)
    sky.air_density = float(air_density)
    if hasattr(sky, "aerosol_density"):
        sky.aerosol_density = float(aerosol_density)
    elif hasattr(sky, "dust_density"):
        sky.dust_density = float(aerosol_density)

    # Procedural high-altitude streaked cirrus clouds for rich specular sky reflections & gentle bounce
    dv = t.n("ShaderNodeSeparateXYZ", {0: t.n("ShaderNodeTexCoord").outputs["Generated"]}).outputs
    zz = t.m("MAXIMUM", dv[2], 0.06)
    q = t.n(
        "ShaderNodeCombineXYZ",
        {0: t.m("DIVIDE", dv[0], zz), 1: t.m("MULTIPLY", t.m("DIVIDE", dv[1], zz), 2.6), 2: 3.7},
    )
    cl = t.rng(t.noise(q, 1.15, 7.0, 0.62, 0.90), 0.47, 0.78, 0.0, float(cloud_mix), True)
    col_sky = t.mix(cl, sky, (6.6, 6.8, 7.1, 1.0))
    t.n("ShaderNodeOutputWorld", {0: t.n("ShaderNodeBackground", {0: col_sky, 1: float(sky_strength)})})
    if hasattr(world, "cycles"):
        world.cycles.sampling_method = "MANUAL"
        world.cycles.sample_map_resolution = 512

    enforce_no_emission_sampling()
    return sun_obj, world


def configure_subpixel_fur_denoising(
    sc: Any,
    samples: Optional[int] = None,
    prefilter: str = "ACCURATE",
    trace_detail_scale: float = 1.0,
) -> Dict[str, Any]:
    """Configure Blender 5.1 Cycles OIDN (`ALBEDO_NORMAL` + `ACCURATE` prefilter) to preserve <1px fur tips.

    Prevents plastic OIDN fur-tip smearing on macro close-ups and optionally scales render resolution
    percentage by `trace_detail_scale` for supersampled sub-pixel strand clarity.
    """
    pf = str(prefilter).strip().upper()
    if pf not in ("ACCURATE", "FAST", "NONE"):
        raise ValueError(f"prefilter must be 'ACCURATE', 'FAST', or 'NONE', got {prefilter!r}")
    scale = float(trace_detail_scale)
    if scale <= 0.0:
        raise ValueError(f"trace_detail_scale must be > 0, got {trace_detail_scale}")

    c = sc.cycles
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(c, "denoising_prefilter"):
        c.denoising_prefilter = pf
    if samples is not None:
        c.samples = int(samples)

    r = sc.render
    base_pct = int(getattr(r, "resolution_percentage", 100) or 100)
    new_pct = max(10, int(round(base_pct * scale))) if abs(scale - 1.0) > 1e-6 else base_pct
    if hasattr(r, "resolution_percentage"):
        r.resolution_percentage = new_pct

    return {
        "denoiser": "OPENIMAGEDENOISE",
        "denoising_input_passes": "RGB_ALBEDO_NORMAL",
        "denoising_prefilter": pf,
        "samples": int(getattr(c, "samples", 0)),
        "trace_detail_scale": round(scale, 4),
        "resolution_percentage": new_pct,
    }


class CinematicLighting:
    """Namespace wrapper for shallow macro DOF profiles, backlit Nishita sky, & sub-pixel fur OIDN."""

    macro_dof_profile = staticmethod(macro_dof_profile)
    setup_backlit_sky_and_sun = staticmethod(setup_backlit_sky_and_sun)
    configure_subpixel_fur_denoising = staticmethod(configure_subpixel_fur_denoising)


# ------------------------------------------------------------------ 4. ClumpedFur
def generate_clumped_fur_curves(
    roots: np.ndarray,
    normals: np.ndarray,
    tangents: np.ndarray,
    length: Union[float, np.ndarray],
    base_radius: Union[float, np.ndarray],
    clump_count: int = 64,
    undercoat_ratio: float = 0.70,
    curl_amp: float = 0.22,
    seed: int = 42,
    k_pts: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate authentic 2-layer undercoat + clumped guard-hair curves (pure NumPy, zero plastic brush spikes!).

    Produces:
      - Dense soft curly undercoat (`layer_id == 0`, default 70% of strands): shorter, finer, lofty,
        with organic sinusoidal crimp perpendicular to flow.
      - Tapered clumped guard hairs (`layer_id == 1`, default 30% of strands): longer, sleeker,
        smoothly drawn toward deterministic clump tip anchors (`clump_count` tufts).

    Returns:
      pts      : `(N, K, 3)` float32 world/local curve control points
      radii    : `(N, K)` float32 per-point strand radii
      layer_id : `(N,)` int32 (`0` = undercoat, `1` = guard hair)
      hue      : `(N,)` float32 natural multi-tone fur hue variation in `[0, 1]`
    """
    R_arr = np.asarray(roots, dtype=np.float64).reshape(-1, 3)
    N_arr = unit(np.asarray(normals, dtype=np.float64).reshape(-1, 3))
    T_raw = np.asarray(tangents, dtype=np.float64).reshape(-1, 3)
    # Gram-Schmidt orthogonalize tangents against surface normals
    T_proj = T_raw - np.sum(T_raw * N_arr, axis=1, keepdims=True) * N_arr
    t_norm = np.linalg.norm(T_proj, axis=1, keepdims=True)
    fallback = np.cross(N_arr, np.where(np.abs(N_arr[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])))
    T_arr = unit(np.where(t_norm > 1e-6, T_proj, fallback))
    B_arr = unit(np.cross(N_arr, T_arr))

    n_strands = len(R_arr)
    if n_strands == 0:
        K = max(3, int(k_pts))
        return (
            np.zeros((0, K, 3), dtype=np.float32),
            np.zeros((0, K), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
        )

    len_arr = np.broadcast_to(np.asarray(length, dtype=np.float64), (n_strands,)).copy()
    rad_arr = np.broadcast_to(np.asarray(base_radius, dtype=np.float64), (n_strands,)).copy()

    g = np.random.default_rng(int(seed))
    K = max(3, int(k_pts))
    w = np.linspace(0.0, 1.0, K, dtype=np.float64)

    # 1. Assign 2-layer masks: undercoat (0) vs guard hair (1)
    uc_ratio = float(np.clip(undercoat_ratio, 0.0, 1.0))
    n_under = int(round(uc_ratio * n_strands))
    perm = g.permutation(n_strands)
    layer_id = np.ones(n_strands, dtype=np.int32)
    layer_id[perm[:n_under]] = 0
    is_under = layer_id == 0
    is_guard = ~is_under

    # 2. Build deterministic clump anchors and nearest-clump assignment (chunked for low RAM!)
    n_clumps = max(1, min(int(clump_count), n_strands))
    clump_idx = g.choice(n_strands, size=n_clumps, replace=False)
    clump_roots = R_arr[clump_idx]
    clump_dirs = unit(0.32 * N_arr[clump_idx] + 0.88 * T_arr[clump_idx] + g.normal(0.0, 0.14, (n_clumps, 3)))
    clump_lens = len_arr[clump_idx] * g.uniform(0.95, 1.20, n_clumps)
    clump_tips = clump_roots + clump_dirs * clump_lens[:, None]
    clump_hues = g.uniform(0.15, 0.85, n_clumps)

    clump_owner = np.empty(n_strands, dtype=np.int32)
    chunk = 4096
    for s0 in range(0, n_strands, chunk):
        s1 = min(n_strands, s0 + chunk)
        diff = R_arr[s0:s1, None, :] - clump_roots[None, :, :]
        d2 = np.einsum("nci,nci->nc", diff, diff)
        clump_owner[s0:s1] = np.argmin(d2, axis=1)

    # 3. Synthesize organic base curves along flow + loft
    strand_len = np.where(
        is_under,
        len_arr * g.uniform(0.58, 0.78, n_strands),
        len_arr * g.uniform(0.96, 1.24, n_strands),
    )
    dir0 = np.where(
        is_under[:, None],
        unit(0.58 * N_arr + 0.68 * T_arr + g.normal(0.0, 0.18, (n_strands, 3))),
        unit(0.36 * N_arr + 0.88 * T_arr + g.normal(0.0, 0.10, (n_strands, 3))),
    )
    # Natural arched flow curve: rises along dir0 near root, lays along tangent + gentle gravity droop toward tip
    dir1 = unit(0.15 * N_arr + 0.96 * T_arr + np.array([0.0, 0.0, -0.14]) + g.normal(0.0, 0.12, (n_strands, 3)))

    pts = np.empty((n_strands, K, 3), dtype=np.float64)
    for k_i, wk in enumerate(w):
        # Smooth quadratic Bezier-like spine from root along dir0 -> dir1
        vec = (1.0 - 0.5 * wk) * dir0 + (0.5 * wk) * dir1
        pts[:, k_i, :] = R_arr + vec * (strand_len * wk)[:, None]

    # 4. Undercoat sinusoidal crimp/curl perpendicular to strand flow (soft plush volume!)
    if np.any(is_under) and float(curl_amp) > 0.0:
        ph_u = g.uniform(0.0, 2.0 * math.pi, n_strands)
        freq_u = g.uniform(1.6, 2.8, n_strands)
        curl_mag = float(curl_amp) * strand_len * is_under.astype(np.float64)
        for k_i, wk in enumerate(w):
            if wk <= 1e-6:
                continue
            env = wk * (1.0 - 0.25 * wk)
            c_b = np.sin(2.0 * math.pi * freq_u * wk + ph_u) * curl_mag * env
            c_n = np.cos(2.0 * math.pi * freq_u * wk + ph_u) * (0.45 * curl_mag * env)
            pts[:, k_i, :] += B_arr * c_b[:, None] + N_arr * c_n[:, None]

    # 5. Guard-hair clumping: pull guard hairs smoothly toward their assigned clump tips along w^1.35!
    if np.any(is_guard):
        own_tips = clump_tips[clump_owner]
        own_roots = clump_roots[clump_owner]
        pull_str = g.uniform(0.38, 0.65, n_strands) * is_guard.astype(np.float64)
        for k_i, wk in enumerate(w):
            if wk <= 1e-6:
                continue
            # Target point along the clump spine at fraction wk
            clump_pt = own_roots * (1.0 - wk) + own_tips * wk
            blend = (wk ** 1.35) * pull_str
            pts[:, k_i, :] = pts[:, k_i, :] * (1.0 - blend[:, None]) + clump_pt * blend[:, None]

    # 6. Tapered per-layer radii + clump-correlated multi-tone hue
    taper_under = np.interp(w, [0.0, 0.35, 0.70, 1.0], [1.0, 0.85, 0.52, 0.14])
    taper_guard = np.interp(w, [0.0, 0.30, 0.65, 1.0], [1.0, 0.88, 0.55, 0.06])
    r_base = np.where(
        is_under,
        rad_arr * g.uniform(0.55, 0.72, n_strands),
        rad_arr * g.uniform(0.95, 1.20, n_strands),
    )
    radii_out = np.where(
        is_under[:, None],
        r_base[:, None] * taper_under[None, :],
        r_base[:, None] * taper_guard[None, :],
    ).astype(np.float32)

    hue = np.clip(clump_hues[clump_owner] + g.normal(0.0, 0.09, n_strands) + np.where(is_guard, 0.06, -0.05), 0.0, 1.0).astype(
        np.float32
    )
    return pts.astype(np.float32), radii_out, layer_id, hue


class ClumpedFur:
    """Namespace wrapper for 2-layer undercoat + clumped guard-hair curve generation."""

    generate_clumped_fur_curves = staticmethod(generate_clumped_fur_curves)


__all__ = [
    "SPECIES_SHADOW_PRESETS",
    "build_shadow_body_mesh",
    "attach_shadow_body",
    "ShadowBody",
    "REQUIRED_ECOLOGY_LAYERS",
    "root_flare_collar",
    "carve_sun_gap",
    "sample_curled_litter_transforms",
    "verify_ecology_layers",
    "MicroEcology",
    "macro_dof_profile",
    "setup_backlit_sky_and_sun",
    "configure_subpixel_fur_denoising",
    "CinematicLighting",
    "generate_clumped_fur_curves",
    "ClumpedFur",
]
