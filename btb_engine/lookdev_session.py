"""Interactive Lookdev Daemon, Typed FilmParams Registry, Pixel Ray Picker & Border Render Adapter.

Strictly Blender-5.1-Python import-safe:
  - ZERO top-level `bpy`, `mathutils`, `PIL`, `scipy`, `cv2`, `skimage`, `numba`, `OpenEXR`, or `yaml` imports!
  - Blender scene raycasting & border rendering lazy-import `bpy`/`mathutils` only inside Blender calls.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from btb_engine.choreo import unit
from btb_engine.cycles_core import equisolid_k

VALID_PARAM_TYPES = ("float", "int", "bool", "str", "choice", "vec3")


# ------------------------------------------------------------------ 1. Typed Parameter Registry
class FilmParams:
    """Typed parameter registry with bounds, env/JSON/CLI overrides, 64-deep undo stack, and JSON receipts.

    Precedence in `apply_overrides` / `parse_cli`:
      defaults < `BTB_PARAMS_JSON` env < `--params-json` (file or inline JSON) < repeatable `--set k=v`
      (supporting relative `+delta` / `-delta` strings on numeric parameters).
    """

    MAX_UNDO = 64

    def __init__(self, specs: Optional[Sequence[Dict[str, Any]]] = None) -> None:
        self._specs: Dict[str, Dict[str, Any]] = {}
        self._values: Dict[str, Any] = {}
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=self.MAX_UNDO)
        self._revision: int = 0
        for sp in specs or ():
            self.register(
                name=sp["name"],
                param_type=sp["type"],
                default=sp["default"],
                min_val=sp.get("min", sp.get("min_val")),
                max_val=sp.get("max", sp.get("max_val")),
                choices=sp.get("choices"),
                description=sp.get("description", ""),
            )

    def register(
        self,
        name: str,
        param_type: str,
        default: Any,
        *,
        min_val: Optional[float] = None,
        max_val: Optional[float] = None,
        choices: Optional[Sequence[Any]] = None,
        description: str = "",
    ) -> "FilmParams":
        ptype = str(param_type).strip().lower()
        if ptype not in VALID_PARAM_TYPES:
            raise ValueError(f"Unsupported param type {param_type!r}; valid: {VALID_PARAM_TYPES}")
        if ptype == "choice" and not choices:
            raise ValueError(f"Param {name!r} of type 'choice' requires non-empty choices")
        spec = {
            "name": str(name),
            "type": ptype,
            "min": min_val,
            "max": max_val,
            "choices": list(choices) if choices is not None else None,
            "description": str(description),
        }
        val = self._coerce(spec, default, current=None, allow_relative=False)
        spec["default"] = val
        self._specs[spec["name"]] = spec
        self._values[spec["name"]] = val
        return self

    @staticmethod
    def _coerce(
        spec: Dict[str, Any],
        raw: Any,
        *,
        current: Any = None,
        allow_relative: bool = False,
    ) -> Any:
        name = spec["name"]
        ptype = spec["type"]
        min_v = spec["min"]
        max_v = spec["max"]

        if ptype in ("float", "int"):
            if isinstance(raw, bool):
                raise ValueError(f"Param {name!r} expects {ptype}, got bool")
            is_rel = False
            s_val: Optional[str] = None
            if isinstance(raw, str):
                s_val = raw.strip()
                if s_val.startswith("="):
                    s_val = s_val[1:].strip()
                elif allow_relative and current is not None and (
                    s_val.startswith("+") or s_val.startswith("-")
                ):
                    is_rel = True
                    if s_val.startswith("+=") or s_val.startswith("-="):
                        s_val = s_val[0] + s_val[2:].strip()
            try:
                num = float(s_val) if s_val is not None else float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Param {name!r} expects {ptype}, got {raw!r}") from exc
            if is_rel:
                num = float(current) + num
            if ptype == "int":
                val: Any = int(round(num))
            else:
                if not math.isfinite(num):
                    raise ValueError(f"Param {name!r} must be finite, got {raw!r}")
                val = float(num)
            if min_v is not None and val < min_v:
                raise ValueError(f"Param {name!r}={val} below min {min_v}")
            if max_v is not None and val > max_v:
                raise ValueError(f"Param {name!r}={val} above max {max_v}")
            return val

        if ptype == "bool":
            if isinstance(raw, bool):
                return raw
            if isinstance(raw, (int, float)) and raw in (0, 1):
                return bool(raw)
            if isinstance(raw, str):
                low = raw.strip().lower()
                if low in ("true", "1", "yes", "on"):
                    return True
                if low in ("false", "0", "no", "off"):
                    return False
            raise ValueError(f"Param {name!r} expects bool, got {raw!r}")

        if ptype == "str":
            return str(raw)

        if ptype == "choice":
            choices = spec["choices"] or []
            if raw in choices:
                return raw
            if isinstance(raw, str):
                for c in choices:
                    if str(c) == raw:
                        return c
            raise ValueError(f"Param {name!r}={raw!r} not in choices {choices}")

        if ptype == "vec3":
            if isinstance(raw, str):
                txt = raw.strip().strip("[]()")
                parts = [p.strip() for p in txt.split(",") if p.strip() != ""]
                if len(parts) != 3:
                    raise ValueError(f"Param {name!r} expects 3 comma-separated floats, got {raw!r}")
                vec = tuple(float(p) for p in parts)
            elif isinstance(raw, (list, tuple, np.ndarray)):
                arr = np.asarray(raw, dtype=np.float64).ravel()
                if len(arr) != 3:
                    raise ValueError(f"Param {name!r} expects 3 elements, got {len(arr)}")
                vec = (float(arr[0]), float(arr[1]), float(arr[2]))
            else:
                raise ValueError(f"Param {name!r} expects vec3, got {raw!r}")
            if not all(math.isfinite(c) for c in vec):
                raise ValueError(f"Param {name!r} vec3 components must be finite")
            if min_v is not None and any(c < min_v for c in vec):
                raise ValueError(f"Param {name!r}={vec} has component below min {min_v}")
            if max_v is not None and any(c > max_v for c in vec):
                raise ValueError(f"Param {name!r}={vec} has component above max {max_v}")
            return vec

        raise ValueError(f"Unhandled type {ptype!r}")

    def _copy_values(self) -> Dict[str, Any]:
        return {k: (tuple(v) if isinstance(v, tuple) else v) for k, v in self._values.items()}

    def _push_undo(self) -> None:
        self._history.append(self._copy_values())

    @property
    def undo_depth(self) -> int:
        return len(self._history)

    def get(self, name: str) -> Any:
        if name not in self._values:
            raise KeyError(f"Unknown FilmParams key: {name!r}")
        return self._values[name]

    def __getitem__(self, name: str) -> Any:
        return self.get(name)

    def set(self, name: str, value: Any, *, allow_relative: bool = True, record_undo: bool = True) -> Any:
        if name not in self._specs:
            raise KeyError(f"Unknown FilmParams key: {name!r}")
        new_val = self._coerce(
            self._specs[name],
            value,
            current=self._values[name],
            allow_relative=allow_relative,
        )
        if record_undo:
            self._push_undo()
        self._values[name] = new_val
        self._revision += 1
        return new_val

    def set_many(self, updates: Dict[str, Any], *, allow_relative: bool = True, record_undo: bool = True) -> Dict[str, Any]:
        staged = self._copy_values()
        for k, raw in updates.items():
            if k not in self._specs:
                raise KeyError(f"Unknown FilmParams key: {k!r}")
            staged[k] = self._coerce(
                self._specs[k],
                raw,
                current=staged[k],
                allow_relative=allow_relative,
            )
        if record_undo:
            self._push_undo()
        self._values = staged
        self._revision += 1
        return self._copy_values()

    def undo(self) -> bool:
        """Restore previous state from the 64-deep undo stack; returns False if stack is empty."""
        if not self._history:
            return False
        self._values = self._history.pop()
        self._revision += 1
        return True

    @staticmethod
    def _load_json_arg(spec_str: str) -> Dict[str, Any]:
        s = spec_str.strip()
        if not s:
            return {}
        if os.path.isfile(s):
            with open(s, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        else:
            data = json.loads(s)
        if not isinstance(data, dict):
            raise ValueError("JSON params payload must be a JSON object")
        return data

    def apply_overrides(
        self,
        *,
        env: Optional[Dict[str, str]] = None,
        params_json: Optional[str] = None,
        set_items: Optional[Sequence[str]] = None,
        record_undo: bool = True,
    ) -> Dict[str, Any]:
        """Apply overrides with strict precedence: BTB_PARAMS_JSON env < --params-json < --set k=v."""
        env_map = os.environ if env is None else env
        staged = self._copy_values()
        changed = False

        env_raw = env_map.get("BTB_PARAMS_JSON", "").strip()
        if env_raw:
            for k, v in self._load_json_arg(env_raw).items():
                if k not in self._specs:
                    raise KeyError(f"Unknown FilmParams key in BTB_PARAMS_JSON: {k!r}")
                staged[k] = self._coerce(self._specs[k], v, current=staged[k], allow_relative=False)
                changed = True

        if params_json:
            for k, v in self._load_json_arg(params_json).items():
                if k not in self._specs:
                    raise KeyError(f"Unknown FilmParams key in --params-json: {k!r}")
                staged[k] = self._coerce(self._specs[k], v, current=staged[k], allow_relative=False)
                changed = True

        for item in set_items or ():
            if "=" not in item:
                raise ValueError(f"Invalid --set item {item!r}; expected 'key=value'")
            k, v_str = item.split("=", 1)
            k = k.strip()
            if k not in self._specs:
                raise KeyError(f"Unknown FilmParams key in --set: {k!r}")
            staged[k] = self._coerce(self._specs[k], v_str, current=staged[k], allow_relative=True)
            changed = True

        if changed:
            if record_undo:
                self._push_undo()
            self._values = staged
            self._revision += 1
        return self._copy_values()

    def parse_cli(self, argv: Sequence[str], *, env: Optional[Dict[str, str]] = None) -> List[str]:
        """Parse `--params-json` and repeatable `--set k=v` from argv, returning remaining unconsumed args."""
        params_json: Optional[str] = None
        set_items: List[str] = []
        rest: List[str] = []
        i = 0
        args = list(argv)
        while i < len(args):
            tok = args[i]
            if tok == "--params-json" and i + 1 < len(args):
                params_json = args[i + 1]
                i += 2
            elif tok.startswith("--params-json="):
                params_json = tok.split("=", 1)[1]
                i += 1
            elif tok == "--set" and i + 1 < len(args):
                set_items.append(args[i + 1])
                i += 2
            elif tok.startswith("--set="):
                set_items.append(tok.split("=", 1)[1])
                i += 1
            else:
                rest.append(tok)
                i += 1
        self.apply_overrides(env=env, params_json=params_json, set_items=set_items)
        return rest

    def snapshot(self) -> Dict[str, Any]:
        """Return JSON-serializable receipt with exact parameter values, revision, and SHA-256 hash."""
        vals_json: Dict[str, Any] = {}
        for k in sorted(self._values):
            v = self._values[k]
            vals_json[k] = list(v) if isinstance(v, tuple) else v
        canonical = json.dumps(vals_json, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
        return {
            "revision": self._revision,
            "hash": digest,
            "values": vals_json,
        }

    def describe(self) -> Dict[str, Dict[str, Any]]:
        """Return JSON-serializable schema description for all registered parameters."""
        out: Dict[str, Dict[str, Any]] = {}
        for k, sp in self._specs.items():
            v = self._values[k]
            d = sp["default"]
            out[k] = {
                "type": sp["type"],
                "default": list(d) if isinstance(d, tuple) else d,
                "value": list(v) if isinstance(v, tuple) else v,
                "min": sp["min"],
                "max": sp["max"],
                "choices": sp["choices"],
                "description": sp["description"],
            }
        return out


# ------------------------------------------------------------------ 2. Pixel Ray Picker & Reflection Aiming
def compute_reflection_and_aim(
    hit_pos: Sequence[float],
    normal: Sequence[float],
    view_dir: Sequence[float],
    dists: Sequence[float] = (1.0, 2.0, 3.0),
) -> Dict[str, Any]:
    """Pure-NumPy mirror reflection & specular-highlight light placement positions.

    Convention-proof: works whether `view_dir` points camera->hit (`dot(view_dir, n) < 0`)
    or hit->camera (`dot(view_dir, n) > 0`), always returning the outward reflected ray `dot(r, n) >= 0`.
    """
    p = np.asarray(hit_pos, dtype=np.float64).reshape(3)
    n = unit(np.asarray(normal, dtype=np.float64).reshape(3))
    v = unit(np.asarray(view_dir, dtype=np.float64).reshape(3))

    dot_vn = float(np.dot(v, n))
    if dot_vn < 0.0:
        # Incoming ray (camera -> hit)
        refl = unit(v - 2.0 * dot_vn * n)
    else:
        # Outgoing view vector (hit -> camera)
        refl = unit(2.0 * dot_vn * n - v)

    aims: Dict[str, List[float]] = {}
    for d in dists:
        df = float(d)
        pos = p + refl * df
        aims[f"{df:g}"] = [round(float(c), 6) for c in pos]

    return {
        "hit_pos": [round(float(c), 6) for c in p],
        "normal": [round(float(c), 6) for c in n],
        "reflection_dir": [round(float(c), 6) for c in refl],
        "aim_highlight_positions": aims,
    }


def _camera_ray_world(cam_obj: Any, x: float, y: float, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world-space `(origin, direction)` for top-left pixel `(x, y)` on PERSP or FISHEYE_EQUISOLID camera."""
    M = np.asarray(cam_obj.matrix_world, dtype=np.float64)
    origin = M[:3, 3].copy()
    R_cam = M[:3, :3]  # columns: [right, up, -fwd]
    c = cam_obj.data

    if getattr(c, "type", "PERSP") == "PANO" and getattr(c, "panorama_type", "") == "FISHEYE_EQUISOLID":
        prof = {
            "w": width,
            "h": height,
            "fisheye_lens": float(c.fisheye_lens),
            "sensor_width": float(c.sensor_width),
            "sensor_height": float(c.sensor_height),
            "sensor_fit": str(c.sensor_fit),
        }
        K = equisolid_k(prof, width)
        dx = (float(x) + 0.5) - 0.5 * float(width)
        dy = 0.5 * float(height) - (float(y) + 0.5)
        rp = math.hypot(dx, dy)
        sin_half = min(0.999999, rp / max(K, 1e-6))
        theta = 2.0 * math.asin(sin_half)
        if rp > 1e-9:
            ux, uy = dx / rp, dy / rp
        else:
            ux, uy = 0.0, 0.0
        local_dir = np.array([math.sin(theta) * ux, math.sin(theta) * uy, -math.cos(theta)], dtype=np.float64)
        return origin, unit(R_cam @ local_dir)

    # Perspective camera via view_frame (corners: top-right, bottom-right, bottom-left, top-left)
    sc_ref = None
    try:
        import bpy

        sc_ref = bpy.context.scene
    except Exception:
        pass
    frame_pts = [np.asarray(v, dtype=np.float64) for v in c.view_frame(scene=sc_ref)]
    tr, br, bl, tl = frame_pts[0], frame_pts[1], frame_pts[2], frame_pts[3]
    u = (float(x) + 0.5) / max(float(width), 1.0)
    v = (float(y) + 0.5) / max(float(height), 1.0)
    top = tl * (1.0 - u) + tr * u
    bot = bl * (1.0 - u) + br * u
    local_dir = unit(top * (1.0 - v) + bot * v)
    return origin, unit(R_cam @ local_dir)


def pick_pixel_ray(
    x: float,
    y: float,
    sc: Any = None,
    cam_obj: Any = None,
    pick_dists: Sequence[float] = (1.0, 2.0, 3.0),
) -> Dict[str, Any]:
    """Cast a Blender camera ray through top-left pixel `(x, y)` returning hit geometry, reflection aim, & light audit."""
    import bpy
    from mathutils import Vector

    scene = sc if sc is not None else bpy.context.scene
    cam = cam_obj if cam_obj is not None else scene.camera
    if cam is None:
        raise RuntimeError("pick_pixel_ray requires an active camera")

    scale = float(scene.render.resolution_percentage) / 100.0
    width = max(1, int(round(scene.render.resolution_x * scale)))
    height = max(1, int(round(scene.render.resolution_y * scale)))
    origin_np, dir_np = _camera_ray_world(cam, x, y, width, height)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    hit, loc, normal, face_idx, hit_obj, _ = scene.ray_cast(
        depsgraph,
        Vector(origin_np.tolist()),
        Vector(dir_np.tolist()),
    )
    if not hit:
        return {
            "hit": False,
            "pixel": [float(x), float(y)],
            "ray_origin": [round(float(c), 6) for c in origin_np],
            "ray_dir": [round(float(c), 6) for c in dir_np],
        }

    hit_pos = np.asarray(loc, dtype=np.float64)
    hit_n = unit(np.asarray(normal, dtype=np.float64))
    hit_dist = float(np.linalg.norm(hit_pos - origin_np))
    mat_name: Optional[str] = None
    if hit_obj is not None and getattr(hit_obj, "data", None) is not None:
        mats = getattr(hit_obj.data, "materials", ())
        polys = getattr(hit_obj.data, "polygons", ())
        if 0 <= face_idx < len(polys) and len(mats) > polys[face_idx].material_index:
            m = mats[polys[face_idx].material_index]
            mat_name = m.name if m is not None else None
        elif len(mats) > 0 and mats[0] is not None:
            mat_name = mats[0].name

    refl = compute_reflection_and_aim(hit_pos, hit_n, dir_np, dists=pick_dists)

    # Evaluate every active LIGHT object's direct irradiance estimate & shadow-ray occlusion
    lights_info: List[Dict[str, Any]] = []
    ray_start = Vector((hit_pos + hit_n * 1e-4).tolist())
    for ob in scene.objects:
        if getattr(ob, "type", None) != "LIGHT" or getattr(ob, "hide_render", False):
            continue
        ldata = ob.data
        ltype = str(getattr(ldata, "type", "POINT"))
        energy = float(getattr(ldata, "energy", 0.0))
        if ltype == "SUN":
            # Sun shines along local -Z -> vector TO sun is local +Z
            l_dir = unit(np.asarray(ob.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0)), dtype=np.float64))
            l_dist = 1.0e5
            atten = 1.0
        else:
            l_pos = np.asarray(ob.matrix_world.translation, dtype=np.float64)
            delta = l_pos - hit_pos
            l_dist = float(np.linalg.norm(delta))
            l_dir = delta / max(l_dist, 1e-9)
            atten = 1.0 / max(4.0 * math.pi * l_dist * l_dist, 1e-6)

        ndotl = max(0.0, float(np.dot(hit_n, l_dir)))
        occluded = False
        occluder: Optional[str] = None
        if ndotl > 0.0:
            sh_hit, _, _, _, sh_obj, _ = scene.ray_cast(
                depsgraph,
                ray_start,
                Vector(l_dir.tolist()),
                distance=max(0.0, l_dist - 2e-4),
            )
            occluded = bool(sh_hit)
            occluder = sh_obj.name if sh_hit and sh_obj is not None else None

        irradiance = 0.0 if occluded else (energy * atten * ndotl)
        lights_info.append(
            {
                "name": ob.name,
                "type": ltype,
                "energy": round(energy, 4),
                "ndotl": round(ndotl, 4),
                "irradiance": round(irradiance, 6),
                "occluded": occluded,
                "occluder": occluder,
            }
        )

    return {
        "hit": True,
        "pixel": [float(x), float(y)],
        "object": hit_obj.name if hit_obj is not None else None,
        "material": mat_name,
        "dist": round(hit_dist, 6),
        "hit_pos": refl["hit_pos"],
        "normal": refl["normal"],
        "reflection_dir": refl["reflection_dir"],
        "aim_highlight_positions": refl["aim_highlight_positions"],
        "lights": lights_info,
    }


# ------------------------------------------------------------------ 3. Border Rect & Persistent Lookdev Session
def border_from_pixel_rect(
    rect: Sequence[float],
    width: int,
    height: int,
) -> Tuple[float, float, float, float]:
    """Convert top-left pixel rect `[x, y, w, h]` to Blender bottom-left normalized `(min_x, max_x, min_y, max_y)`."""
    if len(rect) != 4:
        raise ValueError(f"rect must have 4 elements [x, y, w, h], got {rect!r}")
    W = max(float(width), 1.0)
    H = max(float(height), 1.0)
    x, y, rw, rh = (float(v) for v in rect)
    if rw < 0.0 or rh < 0.0:
        raise ValueError(f"rect width/height must be non-negative, got {rect!r}")

    min_x = max(0.0, min(1.0, x / W))
    max_x = max(0.0, min(1.0, (x + rw) / W))
    min_y = max(0.0, min(1.0, 1.0 - (y + rh) / H))
    max_y = max(0.0, min(1.0, 1.0 - y / H))
    if min_x > max_x:
        min_x, max_x = max_x, min_x
    if min_y > max_y:
        min_y, max_y = max_y, min_y
    return (round(min_x, 6), round(max_x, 6), round(min_y, 6), round(max_y, 6))


def _default_blender_render(
    params: FilmParams,
    *,
    at: Optional[Union[int, float]] = None,
    out: Optional[str] = None,
    spp: Optional[int] = None,
    rect: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Default Blender Cycles border-render adapter (lazy-imports `bpy`)."""
    import bpy

    sc = bpy.context.scene
    if at is not None:
        sc.frame_set(int(round(float(at))))
    if spp is not None:
        sc.cycles.samples = int(spp)

    scale = float(sc.render.resolution_percentage) / 100.0
    width = max(1, int(round(sc.render.resolution_x * scale)))
    height = max(1, int(round(sc.render.resolution_y * scale)))

    border: Optional[Tuple[float, float, float, float]] = None
    traced_pct = 100.0
    if rect is not None:
        min_x, max_x, min_y, max_y = border_from_pixel_rect(rect, width, height)
        border = (min_x, max_x, min_y, max_y)
        sc.render.use_border = True
        sc.render.use_crop_to_border = False
        sc.render.border_min_x = min_x
        sc.render.border_max_x = max_x
        sc.render.border_min_y = min_y
        sc.render.border_max_y = max_y
        traced_pct = round(100.0 * (max_x - min_x) * (max_y - min_y), 3)
    else:
        sc.render.use_border = False

    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        sc.render.filepath = out
    bpy.ops.render.render(write_still=bool(out))
    return {"out": out or sc.render.filepath, "border": list(border) if border else None, "traced_pct": traced_pct}


class LookdevSession:
    """Persistent JSON-lines interactive lookdev daemon (`params`, `set`, `undo`, `pick`, `render`, `quit`)."""

    def __init__(
        self,
        params: FilmParams,
        render_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        pick_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        default_width: int = 1080,
        default_height: int = 1440,
    ) -> None:
        self.params = params
        self.render_fn = render_fn
        self.pick_fn = pick_fn
        self.default_width = int(default_width)
        self.default_height = int(default_height)
        self.should_quit = False

    def handle_command(self, obj: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a single JSON command object and return a JSON-serializable reply dict."""
        if not isinstance(obj, dict) or "cmd" not in obj:
            return {"ok": False, "error": "Command payload must be a JSON object with 'cmd'"}
        cmd = str(obj["cmd"]).strip().lower()

        try:
            if cmd == "params":
                return {
                    "ok": True,
                    "cmd": "params",
                    "params": self.params.snapshot(),
                    "schema": self.params.describe(),
                    "undo_depth": self.params.undo_depth,
                }

            if cmd == "set":
                updates = obj.get("values")
                if updates is None and "key" in obj:
                    updates = {str(obj["key"]): obj.get("value")}
                if not isinstance(updates, dict) or not updates:
                    return {"ok": False, "cmd": "set", "error": "Missing 'values' dict or 'key'/'value'"}
                self.params.set_many(updates, allow_relative=True, record_undo=True)
                snap = self.params.snapshot()
                return {
                    "ok": True,
                    "cmd": "set",
                    "params": snap,
                    "params_receipt": snap,
                    "undo_depth": self.params.undo_depth,
                }

            if cmd == "undo":
                undone = self.params.undo()
                snap = self.params.snapshot()
                return {
                    "ok": undone,
                    "cmd": "undo",
                    "undone": undone,
                    "params": snap,
                    "params_receipt": snap,
                    "undo_depth": self.params.undo_depth,
                }

            if cmd == "pick":
                if "x" not in obj or "y" not in obj:
                    return {"ok": False, "cmd": "pick", "error": "pick requires 'x' and 'y' pixel coordinates"}
                x = float(obj["x"])
                y = float(obj["y"])
                dists = tuple(float(d) for d in obj.get("dists", (1.0, 2.0, 3.0)))
                fn = self.pick_fn if self.pick_fn is not None else pick_pixel_ray
                pick_res = fn(x, y, pick_dists=dists) if self.pick_fn is None else fn(x, y, dists)
                return {"ok": True, "cmd": "pick", "pick": pick_res}

            if cmd == "render":
                t0 = time.perf_counter()
                at = obj.get("at")
                out = obj.get("out")
                spp = obj.get("spp")
                rect = obj.get("rect")
                width = int(obj.get("width", self.default_width))
                height = int(obj.get("height", self.default_height))

                border: Optional[Tuple[float, float, float, float]] = None
                traced_pct = 100.0
                if rect is not None:
                    border = border_from_pixel_rect(rect, width, height)
                    traced_pct = round(100.0 * (border[1] - border[0]) * (border[3] - border[2]), 3)

                if self.render_fn is not None:
                    r_res = self.render_fn(
                        self.params,
                        at=at,
                        out=out,
                        spp=spp,
                        rect=rect,
                        border=border,
                    ) or {}
                else:
                    r_res = _default_blender_render(self.params, at=at, out=out, spp=spp, rect=rect)

                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                snap = self.params.snapshot()
                reply: Dict[str, Any] = {
                    "ok": True,
                    "cmd": "render",
                    "out": r_res.get("out", out),
                    "border": r_res.get("border", list(border) if border else None),
                    "traced_pct": r_res.get("traced_pct", traced_pct),
                    "elapsed_ms": elapsed_ms,
                    "params_receipt": snap,
                }
                for extra_k, extra_v in r_res.items():
                    if extra_k not in reply:
                        reply[extra_k] = extra_v
                return reply

            if cmd == "quit":
                self.should_quit = True
                return {"ok": True, "cmd": "quit", "quit": True}

            return {"ok": False, "cmd": cmd, "error": f"Unknown command: {cmd!r}"}
        except Exception as exc:
            return {"ok": False, "cmd": cmd, "error": str(exc)}

    def run_stdio(self, stdin: Any = None, stdout: Any = None) -> int:
        """Read newline-delimited JSON commands from stdin and emit JSON-lines replies to stdout."""
        in_stream = sys.stdin if stdin is None else stdin
        out_stream = sys.stdout if stdout is None else stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                reply = {"ok": False, "error": f"Invalid JSON: {exc}"}
            else:
                reply = self.handle_command(req)
            out_stream.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out_stream.flush()
            if self.should_quit:
                break
        return 0


__all__ = [
    "VALID_PARAM_TYPES",
    "FilmParams",
    "compute_reflection_and_aim",
    "pick_pixel_ray",
    "border_from_pixel_rect",
    "LookdevSession",
]
