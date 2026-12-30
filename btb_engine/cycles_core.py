"""Blender 5.1 Cycles Guardrails, Camera Profiles, & Mesh/Node Helpers.

Strictly Blender-5.1-Python import-safe:
  - ZERO top-level `bpy` import (lazy-imported only inside Blender scene functions), so pure-Python
    scripts and unit tests can import `PROFILES`, `QUALITY_PRESETS`, `equisolid_k`,
    `project_equisolid`, and `audit_materials` without Blender installed.
  - ZERO top-level `PIL`, `scipy`, `cv2`, `skimage`, `numba`, or `OpenEXR` imports.
  - Hard-blocks ANY `ShaderNodeAmbientOcclusion` and enforces `emission_sampling == 'NONE'`
    on every emissive material via `enforce_no_emission_sampling()` & `audit_materials()`.
"""
from __future__ import annotations

import math
import os
import platform
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from btb_engine.choreo import body_basis

ACTIVE_BACKEND = "CPU"

# Standard Cycles FISHEYE_EQUISOLID profiles (isotropic square pixels: sw/sh == w/h)
PROFILES: Dict[str, Dict[str, Any]] = {
    "landscape": {
        "name": "landscape",
        "w": 1920,
        "h": 1080,
        "sensor_width": 36.0,
        "sensor_height": 20.25,
        "sensor_fit": "HORIZONTAL",
        "fisheye_lens": 21.0,
        "fisheye_fov": math.pi,
        "fps": 30,
        "total_frames": 900,
        "description": "16:9 1080p landscape (HFOV ~101.5 deg, VFOV ~55.8 deg)",
    },
    "xhs_9x16": {
        "name": "xhs_9x16",
        "w": 1080,
        "h": 1920,
        "sensor_width": 20.25,
        "sensor_height": 36.0,
        "sensor_fit": "VERTICAL",
        "fisheye_lens": 19.0,
        "fisheye_fov": math.pi,
        "fps": 30,
        "total_frames": 900,
        "description": "Xiaohongshu/Douyin 9:16 vertical full-screen (HFOV ~61.8 deg, VFOV ~113.1 deg)",
    },
    "xhs_cover_3x4": {
        "name": "xhs_cover_3x4",
        "w": 1080,
        "h": 1440,
        "sensor_width": 27.0,
        "sensor_height": 36.0,
        "sensor_fit": "VERTICAL",
        "fisheye_lens": 19.5,
        "fisheye_fov": math.pi,
        "fps": 30,
        "total_frames": 900,
        "description": "Xiaohongshu 3:4 cover & Lookdev stills (HFOV ~81.0 deg, VFOV ~109.9 deg)",
    },
}

QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "final": {
        "res_scale": 1.0,
        "spp_scale": 1.0,
        "spp_clay": 16,
        "spp_wireframe": 16,
        "max_bounces": 7,
        "diffuse_bounces": 3,
        "glossy_bounces": 2,
        "transmission_bounces": 5,
        "transparent_max_bounces": 6,
        "use_adaptive_sampling": False,
        "adaptive_threshold": 0.02,
        "hair_stride": 1,
        "curve_subdivisions": 2,
    },
    "preview": {
        "res_scale": 0.5,
        "spp_scale": 0.35,
        "spp_clay": 8,
        "spp_wireframe": 8,
        "max_bounces": 3,
        "diffuse_bounces": 2,
        "glossy_bounces": 1,
        "transmission_bounces": 2,
        "transparent_max_bounces": 4,
        "use_adaptive_sampling": True,
        "adaptive_threshold": 0.05,
        "hair_stride": 4,
        "curve_subdivisions": 1,
    },
}


def _bpy():
    import bpy  # lazy import so pure-Python tools never require Blender!

    return bpy


def get_profile(profile: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(profile, dict):
        return profile
    if profile not in PROFILES:
        raise ValueError(f"Unknown camera profile {profile!r}; valid: {sorted(PROFILES)}")
    return PROFILES[profile]


def get_quality(quality: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(quality, dict):
        return quality
    if quality not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality preset {quality!r}; valid: {sorted(QUALITY_PRESETS)}")
    return QUALITY_PRESETS[quality]


def profile_dims(profile: Union[str, Dict[str, Any]], quality: Union[str, Dict[str, Any]] = "final") -> Tuple[int, int]:
    p = get_profile(profile)
    q = get_quality(quality)
    s = float(q["res_scale"])
    w = max(2, int(round(int(p["w"]) * s)) // 2 * 2)
    h = max(2, int(round(int(p["h"]) * s)) // 2 * 2)
    return w, h


def equisolid_k(profile: Union[str, Dict[str, Any]] = "xhs_cover_3x4", width_px: Optional[float] = None) -> float:
    """Exact Cycles `FISHEYE_EQUISOLID` focal constant `K` in pixels (`r_px = K * sin(theta / 2)`)."""
    p = get_profile(profile)
    w = float(p["w"]) if width_px is None else float(width_px)
    h = w * (float(p["h"]) / float(p["w"]))
    f_mm = float(p["fisheye_lens"])
    fit = str(p.get("sensor_fit", "HORIZONTAL")).upper()
    if fit == "VERTICAL":
        s_mm = float(p["sensor_height"])
        ref_px = h
    else:
        s_mm = float(p["sensor_width"])
        ref_px = w
    return 2.0 * (f_mm / s_mm) * ref_px


def project_equisolid(
    pts: np.ndarray,
    eye: np.ndarray,
    look: np.ndarray,
    profile: Union[str, Dict[str, Any]] = "xhs_cover_3x4",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project world-space points through exact Cycles `FISHEYE_EQUISOLID` camera.

    Returns `(nx, ny, u, v, dist, in_frame)` where:
      - `nx in [-1, +1]` left..right, `ny in [-1, +1]` bottom..top (`ny < -1.0` strictly below frame!)
      - `u in [0, 1]` left..right, `v in [0, 1]` top..bottom
    """
    p = get_profile(profile)
    W, H = float(p["w"]), float(p["h"])
    K = equisolid_k(p, W)
    fwd, left, up = body_basis(eye, look)
    right = -left

    d = np.asarray(pts, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    dist = np.linalg.norm(d, axis=-1) + 1e-12
    z = d @ fwd
    x = d @ right
    y = d @ up
    th = np.arccos(np.clip(z / dist, -1.0, 1.0))
    rr = np.hypot(x, y) + 1e-12
    rp = K * np.sin(th * 0.5)
    px = W * 0.5 + rp * (x / rr)
    py = H * 0.5 - rp * (y / rr)
    u = px / W
    v = py / H
    nx = 2.0 * u - 1.0
    ny = 1.0 - 2.0 * v
    in_frame = (z > 0.0) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    return nx, ny, u, v, dist, in_frame


# ------------------------------------------------------------------ Blender Scene & Shader Helpers
class NT:
    """Compact Cycles / Geometry NodeTree builder."""

    def __init__(self, nt: Any, clear: bool = True, tex_dir: str = "") -> None:
        self.nt = nt
        self.tex_dir = tex_dir
        if clear:
            nt.nodes.clear()

    def n(self, bl_idname: str, inputs: Optional[Dict[Any, Any]] = None, **props: Any) -> Any:
        if bl_idname == "ShaderNodeAmbientOcclusion":
            raise RuntimeError(
                "Forbidden ShaderNodeAmbientOcclusion blocked by btb_engine.cycles_core.NT! "
                "Use geometric masks / Principled BSDF / normal detail instead."
            )
        node = self.nt.nodes.new(bl_idname)
        for k, v in props.items():
            setattr(node, k, v)
        for k, v in (inputs or {}).items():
            self.put(node.inputs[k], v)
        return node

    def put(self, sock: Any, val: Any) -> None:
        try:
            bpy = _bpy()
            if isinstance(val, bpy.types.Node):
                val = val.outputs[0]
            is_sock = isinstance(val, bpy.types.NodeSocket)
        except ImportError:
            if hasattr(val, "outputs") and hasattr(val, "inputs"):
                val = val.outputs[0]
            is_sock = hasattr(val, "is_linked") or bool(getattr(val, "_is_socket", False))
        if is_sock:
            self.nt.links.new(val, sock)
        else:
            sock.default_value = val

    def m(self, op: str, a: Any, b: Any = 0.0, c: Any = 0.0, clamp: bool = False) -> Any:
        return self.n("ShaderNodeMath", {0: a, 1: b, 2: c}, operation=op, use_clamp=clamp).outputs[0]

    def mix(self, fac: Any, a: Any, b: Any, blend_type: str = "MIX") -> Any:
        d = self.nt.nodes.new("ShaderNodeMix")
        d.data_type = "RGBA"
        d.blend_type = blend_type
        self.put(d.inputs[0], fac)
        self.put(d.inputs[6], a)
        self.put(d.inputs[7], b)
        return d.outputs[2]

    def ramp(self, val: Any, stops: Iterable[Tuple[float, Sequence[float]]], interp: str = "LINEAR") -> Any:
        stops_list = list(stops)
        d = self.n("ShaderNodeValToRGB", {0: val})
        e = d.color_ramp
        e.interpolation = interp
        while len(e.elements) < len(stops_list):
            e.elements.new(0.5)
        for q, (pos, col) in zip(e.elements, stops_list):
            q.position = pos
            q.color = (*col, 1.0) if len(col) == 3 else tuple(col)
        return d.outputs[0]

    def rng(self, val: Any, a: float, b: float, c: float = 0.0, d: float = 1.0, smooth: bool = False) -> Any:
        return self.n(
            "ShaderNodeMapRange",
            {0: val, 1: a, 2: b, 3: c, 4: d},
            interpolation_type="SMOOTHSTEP" if smooth else "LINEAR",
        ).outputs[0]

    def attr(self, key: str) -> Any:
        return self.n("ShaderNodeAttribute", attribute_name=key).outputs["Fac"]

    def img(self, filename: str, uv: Any, cs: str = "sRGB", interp: str = "Linear", ext: str = "REPEAT") -> Any:
        bpy = _bpy()
        path = filename if os.path.isabs(filename) else os.path.join(self.tex_dir, filename)
        im = bpy.data.images.get(os.path.basename(filename)) or bpy.data.images.load(path)
        im.colorspace_settings.name = cs
        return self.n("ShaderNodeTexImage", {0: uv}, image=im, interpolation=interp, extension=ext).outputs[0]

    def noise(self, vec: Any, scale: float, detail: float = 3.0, rough: float = 0.55, dist: float = 0.0, dim: str = "3D") -> Any:
        return self.n(
            "ShaderNodeTexNoise",
            {"Vector": vec, "Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": dist},
            noise_dimensions=dim,
        ).outputs[0]

    def scl(self, vec: Any, k: Any) -> Any:
        return self.n("ShaderNodeVectorMath", {0: vec, 1: k}, operation="MULTIPLY").outputs[0]

    def hsv(self, col: Any, h: Any = 0.5, sa: Any = 1.0, v: Any = 1.0) -> Any:
        return self.n("ShaderNodeHueSaturation", {"Hue": h, "Saturation": sa, "Value": v, "Color": col}).outputs[0]

    def bump(self, height: Any, dist: float, strength: Any = 1.0, normal: Any = None) -> Any:
        inputs: Dict[str, Any] = {"Height": height, "Distance": dist, "Strength": strength}
        if normal is not None:
            inputs["Normal"] = normal
        return self.n("ShaderNodeBump", inputs).outputs[0]


def disable_emission_mis(mat: Any) -> None:
    """Disable Cycles MIS light-tree sampling on an emissive material."""
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"


def material(name: str, tex_dir: str = "") -> Tuple[Any, Optional[NT]]:
    """Get existing Blender material or create a fresh node-based material with `NT` builder."""
    bpy = _bpy()
    m = bpy.data.materials.get(name)
    if m is not None:
        return m, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    disable_emission_mis(m)
    return m, NT(m.node_tree, clear=True, tex_dir=tex_dir)


def mesh(
    name: str,
    v: np.ndarray,
    f: np.ndarray,
    uv: Optional[np.ndarray] = None,
    attrs: Optional[Dict[str, np.ndarray]] = None,
    mat: Any = None,
    seam: bool = False,
    smooth: bool = True,
) -> Any:
    """Build a Blender Mesh fast via `foreach_set` with optional UV seam repair and vertex attributes."""
    bpy = _bpy()
    v_arr = np.asarray(v, dtype=np.float32)
    f_arr = np.asarray(f, dtype=np.int32)
    n_corners = f_arr.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v_arr))
    me.vertices.foreach_set("co", v_arr.ravel())
    me.loops.add(f_arr.size)
    me.loops.foreach_set("vertex_index", f_arr.ravel())
    me.polygons.add(len(f_arr))
    me.polygons.foreach_set("loop_start", np.arange(0, f_arr.size, n_corners, dtype=np.int32))
    if uv is not None:
        q = np.asarray(uv, dtype=np.float32)[f_arr]
        if seam:
            rg = q[..., 0].max(1) - q[..., 0].min(1)
            bad = rg > 0.5
            per = np.where(rg > 1.0, 2.0, 1.0)
            lo = (q[..., 0].max(1, keepdims=True) - q[..., 0]) > 0.5
            q[..., 0] += (lo & bad[:, None]) * per[:, None]
        uv_layer = me.uv_layers.new(name="UVMap")
        uv_layer.uv.foreach_set("vector", q.reshape(-1))
    for k, a in (attrs or {}).items():
        arr = np.asarray(a, dtype=np.float32)
        dtype = "FLOAT" if arr.ndim == 1 else "FLOAT_VECTOR"
        at = me.attributes.new(k, dtype, "POINT")
        at.data.foreach_set("value" if arr.ndim == 1 else "vector", arr.ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(f_arr), bool(smooth), dtype=bool))
    me.update()
    if mat is not None:
        me.materials.append(mat)
    return me


def obj(me: Any, name: Optional[str] = None, M: Any = None, coll: Any = None) -> Any:
    """Create and link a Blender Object from mesh/light/camera datablock `me`."""
    bpy = _bpy()
    o = bpy.data.objects.new(name or me.name, me)
    (coll or bpy.context.scene.collection).objects.link(o)
    if M is not None:
        o.matrix_world = M
    return o


def upd_mesh(o: Any, V: np.ndarray, vel: Optional[np.ndarray] = None) -> None:
    """Fast per-frame Blender mesh vertex + Cycles deformation-motion-blur velocity update."""
    me = o.data
    v_arr = np.asarray(V, dtype=np.float32)
    me.vertices.foreach_set("co", v_arr.ravel())
    if vel is not None:
        vel_arr = np.asarray(vel, dtype=np.float32)
        at = me.attributes.get("velocity") or me.attributes.new("velocity", "FLOAT_VECTOR", "POINT")
        at.data.foreach_set("vector", vel_arr.ravel())
    me.update()


def select_cycles_device(requested: Optional[str] = None) -> Tuple[str, List[str]]:
    """Configure Cycles compute backend with `OPTIX -> CUDA -> METAL -> CPU` auto-detection."""
    global ACTIVE_BACKEND
    bpy = _bpy()
    req = (requested or os.environ.get("CYCLES_DEVICE", "auto")).strip().upper()
    if req in ("", "AUTO"):
        req = "AUTO"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    def _clear_cpu() -> None:
        try:
            prefs.compute_device_type = "NONE"
        except Exception:
            pass
        try:
            prefs.get_devices()
            for d in prefs.devices:
                d.use = False
        except Exception:
            pass

    if req == "CPU":
        _clear_cpu()
        ACTIVE_BACKEND = "CPU"
        return "CPU", []

    if req == "AUTO":
        if sys.platform == "darwin" and platform.machine() == "x86_64":
            candidates: Tuple[str, ...] = ("OPTIX", "CUDA")
        else:
            candidates = ("OPTIX", "CUDA", "METAL")
    else:
        candidates = (req,)

    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except (TypeError, ValueError, RuntimeError):
            continue
        matching = [d for d in prefs.devices if d.type == backend]
        if matching:
            for d in prefs.devices:
                d.use = d.type == backend
            ACTIVE_BACKEND = backend
            return backend, [d.name for d in matching]

    _clear_cpu()
    ACTIVE_BACKEND = "CPU"
    return "CPU", []


def device(
    spp: int = 32,
    denoise: bool = True,
    w: Optional[int] = None,
    h: Optional[int] = None,
    profile: Optional[Union[str, Dict[str, Any]]] = None,
    quality: Optional[Union[str, Dict[str, Any]]] = None,
    dev: Optional[str] = None,
) -> Any:
    """Configure Blender 5.1 Cycles engine, GPU backend, OIDN denoiser, bounces, and resolution."""
    bpy = _bpy()
    prof = profile or os.environ.get("BTB_PROFILE", "xhs_9x16")
    qual = quality or os.environ.get("BTB_QUALITY", "final")
    qp = get_quality(qual)
    if w is None or h is None:
        pw, ph = profile_dims(prof, qual)
        w = pw if w is None else int(w)
        h = ph if h is None else int(h)

    backend, gpus = select_cycles_device(dev)
    sc = bpy.context.scene
    r = sc.render
    r.engine = "CYCLES"
    c = sc.cycles
    c.device = "GPU" if backend != "CPU" else "CPU"
    c.samples = int(spp)
    c.use_adaptive_sampling = bool(qp["use_adaptive_sampling"])
    if hasattr(c, "adaptive_threshold"):
        c.adaptive_threshold = float(qp["adaptive_threshold"])
    c.use_denoising = bool(denoise)
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(c, "denoising_use_gpu"):
        if denoise and backend != "CPU":
            try:
                c.denoising_use_gpu = True
            except Exception:
                c.denoising_use_gpu = False
        else:
            c.denoising_use_gpu = False

    c.max_bounces = int(qp["max_bounces"])
    c.diffuse_bounces = int(qp["diffuse_bounces"])
    c.glossy_bounces = int(qp["glossy_bounces"])
    c.transmission_bounces = int(qp["transmission_bounces"])
    c.transparent_max_bounces = int(qp["transparent_max_bounces"])
    c.volume_bounces = 0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0
    c.blur_glossy = 0.5
    c.use_light_tree = False

    r.resolution_x = int(w)
    r.resolution_y = int(h)
    r.resolution_percentage = 100
    r.use_persistent_data = True
    r.film_transparent = False
    print(
        f"@@ cycles device={c.device} backend={backend} gpus={gpus} "
        f"res={w}x{h} spp={spp} denoise_gpu={getattr(c, 'denoising_use_gpu', False)}",
        flush=True,
    )
    return sc


def apply_camera_profile(
    sc: Any,
    cam: Any,
    profile: Union[str, Dict[str, Any]] = "xhs_cover_3x4",
    quality: Union[str, Dict[str, Any]] = "final",
) -> Tuple[int, int]:
    """Configure a Blender camera for exact Cycles `FISHEYE_EQUISOLID` framing and scene resolution."""
    p = get_profile(profile)
    w, h = profile_dims(p, quality)
    c = cam.data
    c.type = "PANO"
    c.panorama_type = "FISHEYE_EQUISOLID"
    c.fisheye_lens = float(p["fisheye_lens"])
    c.fisheye_fov = float(p["fisheye_fov"])
    c.sensor_width = float(p["sensor_width"])
    c.sensor_height = float(p["sensor_height"])
    c.sensor_fit = str(p["sensor_fit"])
    sc.render.resolution_x = int(w)
    sc.render.resolution_y = int(h)
    sc.render.resolution_percentage = 100
    return w, h


# ------------------------------------------------------------------ Material Guardrails
def _tree_has_emission(nt: Any) -> bool:
    if nt is None:
        return False
    for node in getattr(nt, "nodes", ()):
        bid = getattr(node, "bl_idname", "")
        if bid == "ShaderNodeEmission":
            return True
        if bid == "ShaderNodeGroup" and getattr(node, "node_tree", None) is not None:
            if _tree_has_emission(node.node_tree):
                return True
    return False


def enforce_no_emission_sampling(materials: Optional[Iterable[Any]] = None) -> int:
    """Force `cycles.emission_sampling = 'NONE'` on every material containing `ShaderNodeEmission`.

    Returns the count of emissive materials enforced.
    """
    if materials is None:
        bpy = _bpy()
        materials = bpy.data.materials
    enforced = 0
    for m in materials:
        if _tree_has_emission(getattr(m, "node_tree", None)):
            disable_emission_mis(m)
            enforced += 1
    return enforced


def audit_materials(
    materials: Optional[Iterable[Any]] = None,
    strict: bool = False,
) -> Tuple[bool, bool, List[str]]:
    """Audit materials for Cycles 5.1 guardrails.

    Hard-blocks:
      1. ANY `ShaderNodeAmbientOcclusion` node anywhere (including nested `ShaderNodeGroup`s)
      2. ANY material containing `ShaderNodeEmission` without `cycles.emission_sampling == 'NONE'`

    Returns `(emission_sampling_none_ok, zero_ao_ok, issues)`.
    If `strict=True` and any violation is found, raises `RuntimeError`.
    """
    if materials is None:
        bpy = _bpy()
        materials = bpy.data.materials

    issues: List[str] = []
    em_ok = True
    ao_ok = True

    def _walk(nt: Any, mname: str) -> bool:
        nonlocal ao_ok
        has_em = False
        if nt is None:
            return False
        for node in getattr(nt, "nodes", ()):
            bid = getattr(node, "bl_idname", "")
            if bid == "ShaderNodeAmbientOcclusion":
                ao_ok = False
                issues.append(f"Forbidden ShaderNodeAmbientOcclusion in material {mname}")
            if bid == "ShaderNodeEmission":
                has_em = True
            if bid == "ShaderNodeGroup" and getattr(node, "node_tree", None) is not None:
                if _walk(node.node_tree, mname):
                    has_em = True
        return has_em

    for m in materials:
        mname = getattr(m, "name", "<unnamed>")
        has_em = _walk(getattr(m, "node_tree", None), mname)
        if has_em and hasattr(m, "cycles") and hasattr(m.cycles, "emission_sampling"):
            if m.cycles.emission_sampling != "NONE":
                em_ok = False
                issues.append(
                    f"Material {mname} has emission_sampling={m.cycles.emission_sampling!r} (must be 'NONE')"
                )

    if strict and issues:
        raise RuntimeError("Cycles material guardrail audit failed: " + "; ".join(issues))
    return em_ok, ao_ok, issues
