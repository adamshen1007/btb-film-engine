"""Reusable Blender 5.1 Cycles Procedural Shader Library (ZERO AO, ZERO Emission MIS).

Every shader in this module:
  - Uses ZERO ambient-occlusion shader nodes (preventing 8x ray explosion on GPU Cycles)
  - Sets `emission_sampling = 'NONE'` on every material (preventing MIS light-tree CPU sync hangs)
  - Lazy-imports `bpy` via `btb_engine.cycles_core` so pure-Python scripts can import this module safely.

Available shaders:
  - `snow_cover_mask`  : World-space Normal.Z + 2-scale 3D noise snow accumulation mask
  - `snow_bsdf`        : 3-scale sastrugi/crust/sugar relief + 2-tier Voronoi Coat-Normal glints + cyan SSS
  - `snow_mat`         : Ready-to-use physical AgX winter snow material
  - `snow_crystal_mat` : Backlit translucent airborne crystal/flake shader for slow-mo cascades
  - `moss_rock_mat`    : Mossy alpine granite with optional seamless shader snow draping
  - `water_stream_mat` : Crystal-clear rippling spring/mountain stream water shader
  - `wet_bark_mat`     : Procedural dark weathered wet bark (optional snow dusting, zero image textures)
  - `clay_mat`         : Matte alabaster studio clay pass with camera-ray depth separation
  - `wireframe_mat`    : Dual distance-aware 180 um near / 0.32px far CAD blueprint wireframe
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import warnings

from btb_engine.cycles_core import NT, disable_emission_mis, material


def snow_cover_mask(t: NT, lo: float = 0.46, hi: float = 0.74, noise_scale: float = 3.8, noise_amp: float = 0.22) -> Any:
    """Granular world-space upward-normal + 2-scale 3D noise snow accumulation mask."""
    nz = t.n("ShaderNodeSeparateXYZ", {0: t.n("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    n_macro = t.m("SUBTRACT", t.noise(ob, noise_scale, 6.5, 0.68), 0.5)
    n_fine = t.m("SUBTRACT", t.noise(ob, noise_scale * 7.5, 4.5, 0.72), 0.5)
    n_comb = t.m("ADD", t.m("MULTIPLY", n_macro, 0.72), t.m("MULTIPLY", n_fine, 0.28))
    n_val = t.m("MULTIPLY", n_comb, noise_amp)
    return t.rng(t.m("ADD", nz, n_val), lo, hi, 0.0, 1.0, True)


def snow_bsdf(t: NT, ob: Any, pressed: Any = None) -> Any:
    """Physical granular snow Principled BSDF: 3-scale relief, 2-tier Voronoi Coat-Normal glints, cyan SSS."""
    macro = t.noise(ob, 0.85, 3.0, 0.52)

    # 3-scale physical snow relief surviving OIDN at 0.5-6m:
    # 1) wind-drift sastrugi ripples, 2) granular clumpy crust, 3) fine sugar-crystal grain
    sastrugi = t.noise(t.scl(ob, (1.0, 2.2, 1.0)), 2.4, 4.0, 0.58)
    crust = t.noise(ob, 36.0, 6.0, 0.68)
    sugar = t.noise(ob, 200.0, 5.0, 0.72)

    fresh_col = t.mix(t.rng(macro, 0.22, 0.78, 0.0, 1.0, True), (0.60, 0.65, 0.73, 1.0), (0.69, 0.73, 0.79, 1.0))
    fresh_col = t.hsv(fresh_col, 0.5, 1.0, t.rng(crust, 0.25, 0.75, 0.96, 1.04, True))
    if pressed is not None:
        base_col = t.mix(t.rng(pressed, 0.05, 0.85, 0.0, 1.0, True), fresh_col, (0.45, 0.53, 0.65, 1.0))
        rough: Any = t.rng(pressed, 0.0, 1.0, 0.68, 0.48, True)
    else:
        base_col = fresh_col
        rough = 0.68

    b = t.bump(sastrugi, 0.010, 0.28)
    b = t.bump(crust, 0.0032, 0.30, b)
    b = t.bump(sugar, 0.0018, 0.56, b)

    # 2-tier micro-facet diamond crystal glints: Voronoi F1 distance gates facets; Voronoi Color tilts Coat Normal
    vor_mid = t.n("ShaderNodeTexVoronoi", {"Vector": ob, "Scale": 180.0}, feature="F1")
    vor_fg = t.n("ShaderNodeTexVoronoi", {"Vector": ob, "Scale": 440.0}, feature="F1")
    g_mid = t.rng(vor_mid.outputs["Distance"], 0.0, 0.13, 1.0, 0.0, True)
    g_fg = t.rng(vor_fg.outputs["Distance"], 0.0, 0.13, 1.0, 0.0, True)
    glint = t.m("MAXIMUM", g_mid, g_fg)
    if pressed is not None:
        glint = t.m("MULTIPLY", glint, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", pressed, 0.40)))

    v_col = t.mix(t.rng(g_fg, 0.05, 0.45, 0.0, 1.0, False), vor_mid.outputs["Color"], vor_fg.outputs["Color"])
    v_centered = t.n("ShaderNodeVectorMath", {0: v_col, 1: (0.5, 0.5, 0.5)}, operation="SUBTRACT").outputs[0]
    v_tilt = t.n("ShaderNodeVectorMath", {0: v_centered, "Scale": 0.72}, operation="SCALE").outputs[0]
    coat_n = t.n(
        "ShaderNodeVectorMath",
        {0: t.n("ShaderNodeVectorMath", {0: b, 1: v_tilt}, operation="ADD").outputs[0]},
        operation="NORMALIZE",
    ).outputs[0]

    p = t.n(
        "ShaderNodeBsdfPrincipled",
        {
            "Base Color": base_col,
            "Roughness": rough,
            "Specular IOR Level": 0.45,
            "Subsurface Weight": 0.42,
            "Subsurface Scale": 0.034,
            "Coat Weight": glint,
            "Coat Roughness": 0.016,
            "Normal": b,
        },
    )
    if "Subsurface Radius" in p.inputs:
        p.inputs["Subsurface Radius"].default_value = (0.32, 0.66, 1.0)
    if "Coat IOR" in p.inputs:
        p.inputs["Coat IOR"].default_value = 1.70
    if "Coat Normal" in p.inputs:
        t.put(p.inputs["Coat Normal"], coat_n)
    return p


def snow_mat(name: str = "btb_snow", pressed_attr: Optional[str] = "c") -> Any:
    """Physical winter snow material tuned for AgX with optional `pressed_attr` pawprint tinting."""
    m, t = material(name)
    if not t:
        return m
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    pressed = t.attr(pressed_attr) if pressed_attr else None
    p = snow_bsdf(t, ob, pressed=pressed)
    t.n("ShaderNodeOutputMaterial", {0: p})
    disable_emission_mis(m)
    return m


def snow_crystal_mat(name: str = "btb_snow_crystal") -> Any:
    """Backlit translucent airborne ice-crystal & snow-flake shader for slow-mo cascades."""
    m, t = material(name)
    if not t:
        return m
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    fin = t.noise(ob, 320.0, 3.0, 0.65)
    b = t.bump(fin, 0.0005, 0.32)
    p = t.n(
        "ShaderNodeBsdfPrincipled",
        {
            "Base Color": (0.78, 0.84, 0.92, 1.0),
            "Roughness": 0.24,
            "Specular IOR Level": 0.65,
            "Subsurface Weight": 0.52,
            "Subsurface Scale": 0.018,
            "Coat Weight": 0.82,
            "Coat Roughness": 0.018,
            "Normal": b,
        },
    )
    if "Subsurface Radius" in p.inputs:
        p.inputs["Subsurface Radius"].default_value = (0.38, 0.72, 1.0)
    if "Coat IOR" in p.inputs:
        p.inputs["Coat IOR"].default_value = 1.65
    tl = t.n("ShaderNodeBsdfTranslucent", {0: (0.94, 0.92, 0.88, 1.0), 1: b})
    t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeMixShader", {0: 0.42, 1: p, 2: tl})})
    disable_emission_mis(m)
    return m


def moss_rock_mat(name: str = "btb_moss_rock", snow_drape: bool = True) -> Any:
    """Dark mossy alpine granite with optional seamless shader-based snow draping (ZERO AO)."""
    m, t = material(name)
    if not t:
        return m
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    nz = t.n("ShaderNodeSeparateXYZ", {0: t.n("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
    n1 = t.noise(ob, 4.5, 4.0, 0.62)
    n2 = t.noise(ob, 32.0, 4.0, 0.65)

    stone = t.mix(t.rng(n1, 0.3, 0.7), (0.042, 0.046, 0.054, 1.0), (0.125, 0.132, 0.142, 1.0))
    moss_m = t.m("MULTIPLY", t.rng(nz, 0.42, 0.82, 0.0, 1.0, True), t.rng(n1, 0.45, 0.72, 0.0, 0.65, True))
    col = t.mix(moss_m, stone, (0.045, 0.095, 0.026, 1.0))
    col = t.hsv(col, 0.5, 1.0, t.rng(n2, 0.3, 0.7, 0.78, 1.18))
    b = t.bump(n1, 0.007, 0.80)
    b = t.bump(n2, 0.002, 0.70, b)
    p_rock = t.n("ShaderNodeBsdfPrincipled", {"Base Color": col, "Roughness": 0.84, "Specular IOR Level": 0.26, "Normal": b})

    if snow_drape:
        snow_m = snow_cover_mask(t, lo=0.45, hi=0.72, noise_scale=3.6, noise_amp=0.22)
        p_sn = snow_bsdf(t, ob, pressed=None)
        t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeMixShader", {0: snow_m, 1: p_rock, 2: p_sn})})
    else:
        t.n("ShaderNodeOutputMaterial", {0: p_rock})
    disable_emission_mis(m)
    return m


def water_stream_mat(
    name: str = "btb_water_stream",
    tint: Tuple[float, float, float, float] = (0.74, 0.88, 0.90, 1.0),
    flow_scale: float = 18.0,
) -> Any:
    """Crystal-clear rippling brook / spring stream Cycles water shader (IOR 1.333, ZERO AO)."""
    m, t = material(name)
    if not t:
        return m
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    # Directional stretched current ripples + fine capillary micro-waves
    rip_macro = t.noise(t.scl(ob, (0.45, 1.85, 1.0)), flow_scale * 0.35, 4.0, 0.55)
    rip_fine = t.noise(t.scl(ob, (0.80, 2.40, 1.0)), flow_scale * 1.45, 5.0, 0.60)
    b = t.bump(rip_macro, 0.0085, 0.42)
    b = t.bump(rip_fine, 0.0022, 0.34, b)

    p = t.n(
        "ShaderNodeBsdfPrincipled",
        {
            "Base Color": tint,
            "Roughness": 0.032,
            "IOR": 1.333,
            "Specular IOR Level": 0.52,
            "Transmission Weight": 0.96,
            "Coat Weight": 0.25,
            "Coat Roughness": 0.015,
            "Normal": b,
        },
    )
    t.n("ShaderNodeOutputMaterial", {0: p})
    disable_emission_mis(m)
    return m


def wet_bark_mat(name: str = "btb_wet_bark", snow_drape: bool = False, wetness: float = 0.38) -> Any:
    """Procedural weathered wet bark shader (vertical furrows, moisture-varied coat/roughness, ZERO AO)."""
    m, t = material(name)
    if not t:
        return m
    ob = t.n("ShaderNodeTexCoord").outputs["Object"]
    furrow = t.noise(t.scl(ob, (14.0, 14.0, 2.2)), 1.0, 6.0, 0.68, dist=0.25)
    grain = t.noise(t.scl(ob, (60.0, 60.0, 12.0)), 1.0, 4.0, 0.65)
    damp = t.rng(t.noise(ob, 2.8, 3.0, 0.55), 0.32, 0.72, 0.0, float(wetness), True)

    dry_col = t.mix(t.rng(furrow, 0.25, 0.75, 0.0, 1.0, True), (0.048, 0.034, 0.026, 1.0), (0.145, 0.110, 0.082, 1.0))
    col = t.hsv(dry_col, 0.5, 1.06, t.m("SUBTRACT", 1.0, t.m("MULTIPLY", damp, 0.42)))
    rough = t.m("SUBTRACT", 0.86, t.m("MULTIPLY", damp, 0.54))

    b = t.bump(furrow, 0.0065, 0.88)
    b = t.bump(grain, 0.0018, 0.55, b)
    p_bark = t.n(
        "ShaderNodeBsdfPrincipled",
        {
            "Base Color": col,
            "Roughness": rough,
            "Specular IOR Level": 0.34,
            "Coat Weight": damp,
            "Coat Roughness": 0.14,
            "Normal": b,
        },
    )
    if snow_drape:
        snow_m = snow_cover_mask(t, lo=0.56, hi=0.84, noise_scale=7.5, noise_amp=0.26)
        p_sn = snow_bsdf(t, ob, pressed=None)
        t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeMixShader", {0: snow_m, 1: p_bark, 2: p_sn})})
    else:
        t.n("ShaderNodeOutputMaterial", {0: p_bark})
    disable_emission_mis(m)
    return m


def clay_mat(name: str = "btb_clay") -> Any:
    """Studio matte alabaster clay pass with camera-ray depth separation (ZERO AO, emission_sampling='NONE')."""
    m, t = material(name)
    if not t:
        return m
    p = t.n(
        "ShaderNodeBsdfPrincipled",
        {"Base Color": (0.65, 0.63, 0.60, 1.0), "Roughness": 0.72, "Specular IOR Level": 0.22},
    )
    lp = t.n("ShaderNodeLightPath").outputs
    fog = t.m(
        "MULTIPLY",
        lp["Is Camera Ray"],
        t.m(
            "SUBTRACT",
            1.0,
            t.m("EXPONENT", t.m("MULTIPLY", t.m("MAXIMUM", t.m("SUBTRACT", lp["Ray Length"], 2.2), 0.0), -0.012)),
        ),
    )
    em = t.n("ShaderNodeEmission", {"Color": (0.44, 0.48, 0.54, 1.0), "Strength": 0.55})
    t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeMixShader", {0: fog, 1: p, 2: em})})
    disable_emission_mis(m)
    return m


def wireframe_mat(name: str = "btb_wireframe", near_size_m: float = 0.000180, far_size_px: float = 0.32) -> Any:
    """Dual distance-aware CAD blueprint Cycles wireframe: 180 um macro near + 0.32px far.

    Strictly `Is Camera Ray` gated, ZERO AO, and `emission_sampling = 'NONE'`.
    """
    m, t = material(name)
    if not t:
        return m
    lp = t.n("ShaderNodeLightPath").outputs
    cam_ray = lp["Is Camera Ray"]
    dist = t.n("ShaderNodeCameraData").outputs["View Distance"]

    wf_near = t.n("ShaderNodeWireframe", {"Size": float(near_size_m)}, use_pixel_size=False).outputs["Fac"]
    wf_far = t.n("ShaderNodeWireframe", {"Size": float(far_size_px)}, use_pixel_size=True).outputs["Fac"]
    blend_nf = t.rng(dist, 0.55, 1.25, 0.0, 1.0, True)
    wf = t.m("ADD", t.m("MULTIPLY", wf_near, t.m("SUBTRACT", 1.0, blend_nf)), t.m("MULTIPLY", wf_far, blend_nf))

    mid_fade = t.rng(dist, 0.55, 4.0, 0.0, 1.0, True)
    far_fade = t.rng(dist, 2.8, 16.0, 1.0, 0.025, True)
    line_col = t.mix(mid_fade, (0.06, 0.92, 0.86, 1.0), (0.02, 0.38, 0.54, 1.0))
    line_str = t.m("MULTIPLY", cam_ray, t.m("MULTIPLY", t.rng(mid_fade, 0.0, 1.0, 1.15, 0.42, True), far_fade))

    base = t.n(
        "ShaderNodeBsdfPrincipled",
        {"Base Color": (0.010, 0.016, 0.026, 1.0), "Roughness": 0.82, "Specular IOR Level": 0.18},
    )
    facing = t.n("ShaderNodeLayerWeight", {"Blend": 0.35}).outputs["Facing"]
    rim_mask = t.m("MULTIPLY", cam_ray, t.m("MULTIPLY", t.m("POWER", facing, 3.0), t.rng(dist, 1.8, 14.0, 1.0, 0.08, True)))
    rim = t.n("ShaderNodeEmission", {"Color": (0.05, 0.26, 0.38, 1.0), "Strength": t.m("MULTIPLY", rim_mask, 0.38)})
    surf = t.n("ShaderNodeAddShader", {0: base, 1: rim})

    glow = t.n("ShaderNodeEmission", {"Color": line_col, "Strength": line_str})
    t.n("ShaderNodeOutputMaterial", {0: t.n("ShaderNodeMixShader", {0: wf, 1: surf, 2: glow})})
    disable_emission_mis(m)
    return m


# ------------------------------------------------------------------ Bloodshot Wetness & Albedo Guardrails
def apply_wetness_film(
    nt: Any,
    bsdf: Any,
    wetness: Any = 0.75,
    darken_factor: float = 0.60,
    wet_roughness: float = 0.05,
    coat_ior: float = 1.333,
    ripple_scale: float = 28.0,
    ripple_strength: float = 0.04,
    upward_normal_mask: bool = True,
) -> Dict[str, Any]:
    """Apply a zero-extra-mesh standing-water film directly onto any Cycles Principled BSDF (ZERO AO).

    Darkens underlying diffuse albedo (`1 - darken_factor * film`), smooths micro-roughness toward
    `wet_roughness`, optionally masks upward-facing surfaces (`Normal.Z > 0.85`), and drives water
    Clearcoat (`Coat Weight`, `Coat IOR = 1.333`, `Coat Roughness`, plus procedural ripple `Coat Normal`).
    """
    t = nt if isinstance(nt, NT) else NT(nt, clear=False)

    if upward_normal_mask:
        nz = t.n("ShaderNodeSeparateXYZ", {0: t.n("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
        up_mask = t.rng(nz, 0.85, 0.96, 0.0, 1.0, True)
        film = t.m("MULTIPLY", wetness, up_mask, clamp=True)
    else:
        film = t.m("MULTIPLY", wetness, 1.0, clamp=True)

    # 1. Darken Base Color (porosity wet-absorption: 1 - 0.60 * film) while preserving existing link/color
    bc_sock = bsdf.inputs["Base Color"]
    if getattr(bc_sock, "is_linked", False) and getattr(bc_sock, "links", None):
        orig_bc = bc_sock.links[0].from_socket
        t.nt.links.remove(bc_sock.links[0])
    else:
        dv = bc_sock.default_value
        orig_bc = tuple(float(c) for c in dv) if hasattr(dv, "__iter__") else dv
    val_mult = t.m("SUBTRACT", 1.0, t.m("MULTIPLY", float(darken_factor), film, clamp=True), clamp=True)
    darkened_bc = t.hsv(orig_bc, 0.5, 1.04, val_mult)
    t.put(bc_sock, darkened_bc)

    # 2. Smooth Roughness cleanly toward wet_roughness
    r_sock = bsdf.inputs["Roughness"]
    if getattr(r_sock, "is_linked", False) and getattr(r_sock, "links", None):
        orig_r = r_sock.links[0].from_socket
        t.nt.links.remove(r_sock.links[0])
    else:
        orig_r = float(r_sock.default_value)
    inv_film = t.m("SUBTRACT", 1.0, film, clamp=True)
    blended_r = t.m("ADD", t.m("MULTIPLY", orig_r, inv_film), t.m("MULTIPLY", float(wet_roughness), film))
    t.put(r_sock, blended_r)

    # 3. Drive water film Clearcoat (IOR 1.333) + procedural ripple Coat Normal
    if "Coat Weight" in bsdf.inputs:
        t.put(bsdf.inputs["Coat Weight"], film)
    if "Coat IOR" in bsdf.inputs:
        t.put(bsdf.inputs["Coat IOR"], float(coat_ior))
    if "Coat Roughness" in bsdf.inputs:
        t.put(bsdf.inputs["Coat Roughness"], max(0.005, float(wet_roughness) * 0.6))

    coat_norm = None
    if "Coat Normal" in bsdf.inputs and float(ripple_strength) > 0.0:
        ob = t.n("ShaderNodeTexCoord").outputs["Object"]
        rip = t.noise(ob, float(ripple_scale), 3.0, 0.55)
        coat_norm = t.bump(rip, 0.0025, t.m("MULTIPLY", film, float(ripple_strength)))
        t.put(bsdf.inputs["Coat Normal"], coat_norm)

    return {
        "film_mask": film,
        "base_color": darkened_bc,
        "roughness": blended_r,
        "coat_normal": coat_norm,
    }


def dust_mist_albedo_guard(
    albedo_rgb: Sequence[float],
    min_albedo: float = 0.985,
    clamp: bool = True,
) -> Tuple[float, ...]:
    """Guard pale dust, mist, frost, and snow scatter albedos against sub-0.985 gray-soot extinction.

    Emits a `UserWarning` whenever any RGB channel falls below `min_albedo`, and (when `clamp=True`)
    clamps RGB channels cleanly up to `>= min_albedo` while preserving an optional alpha channel.
    """
    vals = [float(c) for c in albedo_rgb]
    if len(vals) not in (3, 4):
        raise ValueError(f"albedo_rgb must have 3 (RGB) or 4 (RGBA) channels, got {len(vals)}")
    floor = float(min_albedo)
    rgb = vals[:3]
    if any(c < floor for c in rgb):
        warnings.warn(
            f"dust_mist_albedo_guard: scatter albedo {tuple(round(c, 4) for c in rgb)} has channel(s) < {floor:.3f}, "
            "which renders like dark gray soot under multi-bounce Cycles volume/SSS scattering!",
            UserWarning,
            stacklevel=2,
        )
        if clamp:
            rgb = [max(c, floor) for c in rgb]
    if len(vals) == 4:
        return (rgb[0], rgb[1], rgb[2], vals[3])
    return (rgb[0], rgb[1], rgb[2])
