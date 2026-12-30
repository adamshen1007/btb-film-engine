"""Comprehensive unit & guardrail test suite for `btb-film-engine`."""
from __future__ import annotations

import ast
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from types import SimpleNamespace

import numpy as np

from btb_engine import (
    asset_cache,
    audio_bus,
    catalog,
    choreo,
    cycles_core,
    grasp,
    lookdev_gate,
    lookdev_session,
    materials,
    particles,
    qa_delivery,
    realism,
    scaffold,
)

ENGINE_DIR = os.path.dirname(os.path.abspath(choreo.__file__))
BLENDER_MODULES = (
    "__init__.py",
    "choreo.py",
    "grasp.py",
    "cycles_core.py",
    "materials.py",
    "particles.py",
    "realism.py",
    "lookdev_session.py",
    "asset_cache.py",
)
STANDALONE_MODULES = (
    "lookdev_gate.py",
    "qa_delivery.py",
    "catalog.py",
    "scaffold.py",
    "audio_bus.py",
)
FORBIDDEN_BLENDER_IMPORTS = {
    "PIL",
    "scipy",
    "cv2",
    "skimage",
    "numba",
    "OpenEXR",
    "PyOpenColorIO",
    "yaml",
    "bpy",
    "mathutils",
}
FORBIDDEN_STANDALONE_IMPORTS = {"scipy", "cv2", "skimage"}


def test_blender_python_import_isolation() -> None:
    """Every Blender-loaded module must have ZERO top-level imports of media/C-ext libs or bpy."""
    for fname in BLENDER_MODULES:
        path = os.path.join(ENGINE_DIR, fname)
        tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_BLENDER_IMPORTS, f"{fname} has forbidden top-level import {root!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_BLENDER_IMPORTS, f"{fname} has forbidden top-level from-import {root!r}"

    # Standalone post/QA modules must NOT import scipy/skimage/cv2 anywhere!
    for fname in STANDALONE_MODULES:
        path = os.path.join(ENGINE_DIR, fname)
        tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_STANDALONE_IMPORTS, f"{fname} has forbidden import {root!r}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_STANDALONE_IMPORTS, f"{fname} has forbidden from-import {root!r}"

    # Live fresh-subprocess PEP 562 lazy export + 9-module blocked-imports verification
    probe = r"""
import sys
BLOCKED = {"PIL", "scipy", "cv2", "skimage", "numba", "OpenEXR", "PyOpenColorIO", "yaml", "bpy", "mathutils"}
class Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked {fullname}")
        return None
sys.meta_path.insert(0, Blocker())
import btb_engine
assert btb_engine.__version__ == "0.3.0"
for mod_name in ("choreo", "grasp", "cycles_core", "materials", "particles", "realism", "lookdev_session", "asset_cache"):
    m = getattr(btb_engine, mod_name)
    assert m is not None
ns = {}
exec("from btb_engine import *", ns)
for req in ("choreo", "grasp", "cycles_core", "materials", "particles", "realism", "lookdev_session", "asset_cache"):
    assert req in ns, f"Missing {req} from *"
for excl in ("lookdev_gate", "qa_delivery", "catalog", "scaffold", "audio_bus"):
    assert excl not in ns, f"Standalone module {excl} leaked into from btb_engine import *"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_choreo_primitives_and_guards() -> None:
    t_f, t_sub, slow, tau = choreo.build_slowmo_clock(dur=30.0, fps=30, slow_window=(7.9, 9.9), slow_factor=0.20)
    assert t_f.shape == (900,)
    assert t_sub.shape == (900, 3)
    assert slow.shape == (900,)
    assert tau.shape == (900, 3)
    assert np.all(np.diff(tau.ravel()) > 0.0), "tau must be strictly monotonically increasing"
    assert abs(float(slow[int(round(8.9 * 30))]) - 0.20) < 0.02

    # Waddle walk with zero sideways drift
    pos_keys = np.array(
        [
            [0.0, 0.0, 0.0, 0.60],
            [1.0, 0.0, 0.0, 0.60],
            [5.0, 4.0, 0.0, 0.65],
            [6.0, 4.0, 0.0, 0.65],
            [10.0, 0.0, 0.0, 0.60],
            [11.0, 0.0, 0.0, 0.60],
        ],
        dtype=np.float64,
    )
    t_test = np.linspace(0.0, 11.0, 331)
    w = choreo.build_waddle_walk(t_test, pos_keys, sway_hz=1.9, lat_amp=0.032, bob_amp=0.018, roll_amp=0.028)
    assert w["eye"].shape == (331, 3)
    # Stopped endpoints have zero lateral sway
    assert abs(float(w["eye"][0, 1])) < 1e-6
    assert abs(float(w["eye"][-1, 1])) < 1e-6
    # Walking mid-section has lateral sway perpendicular to +X heading (i.e. along Y)
    assert float(np.max(np.abs(w["eye"][40:120, 1]))) > 0.025

    # Turn 180
    y_turn = choreo.build_turn_180(np.array([22.5, 23.0, 23.5]), 22.5, 23.5, 0.0, math.pi)
    assert abs(y_turn[0] - 0.0) < 1e-9
    assert abs(y_turn[1] - 0.5 * math.pi) < 1e-9
    assert abs(y_turn[2] - math.pi) < 1e-9

    # Continuous tracked pluck (zero jump at t_pop and t_lift_end)
    gp = np.array([4.0, 0.2, 0.1])
    hp = np.array([3.8, 0.2, 0.7])
    gR = np.eye(3)
    hR = choreo.rotm(np.array([1.0, 0.0, 0.0]), -0.3)
    t_pl = np.linspace(11.5, 13.8, 231)
    pl = choreo.build_tracked_pluck(t_pl, 11.6, 12.3, 13.3, gp, hp, gR, hR)
    max_step = float(np.max(np.linalg.norm(np.diff(pl["pos"], axis=0), axis=1)))
    assert max_step < 0.015, f"Tracked pluck had discontinuity {max_step}"
    assert np.allclose(pl["pos"][0], gp)
    assert np.allclose(pl["pos"][-1], hp)

    # Zero-moonwalk assertion passes for forward walk and catches backward moonwalk!
    eye_ok = np.stack([np.linspace(0.0, 3.0, 90), np.zeros(90), np.full(90, 0.6)], axis=1)
    fwd_ok = np.tile(np.array([1.0, 0.0, 0.0]), (90, 1))
    mw_ok = choreo.assert_zero_moonwalk(eye_ok, fwd_ok, fps=30.0)
    assert mw_ok["ok"] and mw_ok["min_dot"] > 0.99

    fwd_bad = -fwd_ok
    caught = False
    try:
        choreo.assert_zero_moonwalk(eye_ok, fwd_bad, fps=30.0)
    except AssertionError:
        caught = True
    assert caught, "assert_zero_moonwalk failed to catch backward moonwalk!"

    # Loop continuity assertion
    eye_loop = np.vstack([eye_ok, eye_ok[::-1]])
    fwd_loop = np.vstack([fwd_ok, fwd_ok])
    lid_loop = np.zeros(len(eye_loop))
    lid_loop[0] = lid_loop[-1] = 0.58
    lp_ok = choreo.assert_loop_continuity(eye_loop, fwd_loop, lid_loop)
    assert lp_ok["ok"]


def test_grasp_solver_and_3d_verification() -> None:
    eye = np.array([1.45, -0.05, 0.78], dtype=np.float64)
    look = np.array([5.60, 0.35, 1.04], dtype=np.float64)
    fwd, left, up = choreo.body_basis(eye, look)
    B = np.stack([fwd, left, up], axis=1)

    prop_pos = eye + B @ np.array([0.335, 0.004, -0.062])
    prop_z = choreo.unit(B @ np.array([-0.08, -0.14, 0.987]))
    prop_x = choreo.unit(B @ np.array([0.99, 0.02, 0.08]) - prop_z * float((B @ np.array([0.99, 0.02, 0.08])) @ prop_z))
    prop_R = np.stack([prop_x, np.cross(prop_z, prop_x), prop_z], axis=1)

    for radius in (0.016, 0.028, 0.042):
        bi = grasp.solve_bimanual_cylindrical_grasp(prop_pos, prop_R, radius, eye, look, z_right=-0.050, stagger_z=0.036)
        rep = grasp.verify_grasp_3d(
            prop_pos=prop_pos,
            prop_R=prop_R,
            prop_radius=radius,
            prop_z_range=(-0.09, +0.09),
            paws=[bi["L"], bi["R"]],
            eye=eye,
            look=look,
        )
        assert rep["ok"], f"verify_grasp_3d failed for r={radius}: {rep}"
        assert rep["claw_penetration_mm"] == 0.0
        assert rep["wrap_arc_deg"] >= 180.0
        assert rep["profiles"]["xhs_cover_3x4"]["arm_stubs_offscreen"] is True
        assert rep["profiles"]["xhs_9x16"]["arm_stubs_offscreen"] is True


def test_cycles_guardrails_and_material_ast() -> None:
    # 1. Pure-Python equisolid_k works without Blender
    k34 = cycles_core.equisolid_k("xhs_cover_3x4", 1080)
    k916 = cycles_core.equisolid_k("xhs_9x16", 1080)
    assert 1500.0 < k34 < 1650.0
    assert 1950.0 < k916 < 2100.0

    # 2. audit_materials hard-blocks ShaderNodeAmbientOcclusion & bad emission_sampling!
    good_mat = SimpleNamespace(
        name="good_em",
        cycles=SimpleNamespace(emission_sampling="NONE"),
        node_tree=SimpleNamespace(nodes=[SimpleNamespace(bl_idname="ShaderNodeEmission")]),
    )
    em_ok, ao_ok, issues = cycles_core.audit_materials([good_mat])
    assert em_ok and ao_ok and not issues

    bad_ao = SimpleNamespace(
        name="bad_ao",
        cycles=SimpleNamespace(emission_sampling="NONE"),
        node_tree=SimpleNamespace(nodes=[SimpleNamespace(bl_idname="ShaderNodeAmbientOcclusion")]),
    )
    em_ok, ao_ok, issues = cycles_core.audit_materials([bad_ao])
    assert not ao_ok and len(issues) == 1

    bad_em = SimpleNamespace(
        name="bad_em",
        cycles=SimpleNamespace(emission_sampling="AUTO"),
        node_tree=SimpleNamespace(nodes=[SimpleNamespace(bl_idname="ShaderNodeEmission")]),
    )
    em_ok, ao_ok, issues = cycles_core.audit_materials([bad_em])
    assert not em_ok and ao_ok
    assert cycles_core.enforce_no_emission_sampling([bad_em]) == 1
    assert bad_em.cycles.emission_sampling == "NONE"

    # 3. Verify materials.py source has ZERO ShaderNodeAmbientOcclusion strings
    mat_src = open(os.path.abspath(materials.__file__), "r", encoding="utf-8").read()
    assert "ShaderNodeAmbientOcclusion" not in mat_src


def test_particles_slowmo_dt_real_and_fast_prints() -> None:
    # 1. Verify AirborneCascade hardcodes real shutter dt_real = 0.25 / fps (NOT dilated d_tau!)
    t_f, t_sub, slow, tau = choreo.build_slowmo_clock(dur=30.0, fps=30, slow_window=(7.9, 9.9), slow_factor=0.20)
    casc = particles.AirborneCascade(n=120, preset="petals", fps=30.0, tau_start=float(tau[223, 1]), create_blender_object=False)
    assert abs(casc.dt_real - (0.25 / 30.0)) < 1e-12

    idx_slow = int(round(8.9 * 30))
    A, vel = casc.compute_frame_motion(idx_slow, tau)
    B = casc.eval_vertices(float(tau[idx_slow, 2]))
    expected_vel = (B - A) / (0.25 / 30.0)
    assert np.allclose(vel, expected_vel, atol=1e-6), "AirborneCascade must divide by real shutter dt_real = 0.25/FPS!"
    # Confirm velocity is ~5x smaller than buggy d_tau division during 0.20x slow-mo
    d_tau = float(tau[idx_slow, 2] - tau[idx_slow, 1])
    assert d_tau < 0.30 * (0.25 / 30.0)

    # 2. Benchmark DynamicPrints (< 1.0ms/f across 900 frames on dense 40k-vert terrain!)
    xs = np.linspace(0.0, 5.0, 200)
    ys = np.linspace(-1.2, 1.2, 200)
    XX, YY = np.meshgrid(xs, ys)
    base_v = np.stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)], axis=1).astype(np.float32)
    steps = np.array([[2.0 + 0.5 * k, 0.5 + 0.3 * k, 0.1 * ((-1) ** k), 0.0, (-1) ** k, 0.035] for k in range(14)])
    dp = particles.DynamicPrints(None, base_v, steps, preset="otter", substrate="snow")

    t0 = time.perf_counter()
    for f_idx in range(900):
        dp.update(f_idx / 30.0)
    elapsed_ms_per_frame = (time.perf_counter() - t0) * 1000.0 / 900.0
    assert elapsed_ms_per_frame < 1.0, f"DynamicPrints too slow: {elapsed_ms_per_frame:.3f} ms/frame"
    assert float(dp.v_cur[:, 2].min()) < -0.020, "Pawprint depression missing"
    assert float(dp.v_cur[:, 2].max()) > 0.002, "Raised crumbly powder rim missing"


def test_audio_bus_48khz_and_sync() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "test_asmr.wav")
        bus = audio_bus.AudioBus(dur=10.0, sr=48000, seed=7)
        bus.add_ambience_bed(preset="stream", amp=0.08)
        ev_times = [1.0, 2.0, 3.0, 4.0, 5.5, 7.0, 8.2]
        bus.add_footstep(1.0, material="snow", pan=-0.25)
        bus.add_footstep(2.0, material="leaves", pan=+0.25)
        bus.add_footstep(3.0, material="gravel", pan=-0.20)
        bus.add_footstep(4.0, material="water", pan=+0.20)
        bus.add_pluck_pop(5.5)
        bus.add_sheath_rip(7.0)
        bus.add_crisp_bite(8.2)
        bus.add_wind_gust(4.5, 5.1, amp=0.14)

        stats = bus.master_and_write(wav_path, target_peak_dbfs=-3.5)
        assert stats["sample_rate"] == 48000
        assert stats["channels"] == 2
        assert stats["peak_dbfs"] < -0.5

        sync = audio_bus.verify_audio_sync(wav_path, ev_times, max_offset_ms=5.0)
        assert sync["ok"], f"Audio sync failed: {sync}"
        assert sync["max_abs_offset_ms"] <= 3.5, f"Expected <= 3.5ms onset sync, got {sync['max_abs_offset_ms']}ms"


def test_realism_shadow_body_presets() -> None:
    expected = {"squirrel", "otter", "fox", "red_panda", "panda"}
    assert expected.issubset(set(realism.SPECIES_SHADOW_PRESETS.keys()))

    for sp in sorted(expected):
        V, F, fur_pts, fur_radii = realism.build_shadow_body_mesh(species=sp, seed=4)
        assert V.ndim == 2 and V.shape[1] == 3 and len(V) > 500
        assert F.ndim == 2 and F.shape[1] == 3 and int(F.max()) < len(V)
        assert fur_pts.ndim == 3 and fur_pts.shape[2] == 3
        n_curves, k_pts, _ = fur_pts.shape
        assert 6000 <= n_curves <= 12000, f"{sp}: expected 6k-12k shadow curves, got {n_curves}"
        assert fur_radii.shape == (n_curves, k_pts)
        # Radii taper cleanly root -> tip
        assert float(np.mean(fur_radii[:, 0])) > float(np.mean(fur_radii[:, -1]))
        # Curves grow outward (non-zero finite chord lengths)
        chord = np.linalg.norm(fur_pts[:, -1, :] - fur_pts[:, 0, :], axis=1)
        assert np.all(np.isfinite(fur_pts)) and float(np.min(chord)) > 0.0005


def test_realism_micro_ecology_and_lighting() -> None:
    # 1. Organic root flare collar grounded below base_z and flaring wider at ground
    V, F, uv, c = realism.root_flare_collar((2.0, -0.5), base_z=0.15, radius=0.18, flare_mult=1.55, height=0.22, n_seg=20, n_ring=8)
    assert V.shape == (160, 3) and F.shape[1] == 3 and uv.shape == (160, 2) and c.shape == (160,)
    assert float(V[:, 2].min()) < 0.15, "Root flare skirt must tuck slightly into terrain (zero floating gap)"
    assert float(V[:, 2].max()) > 0.34
    base_r = np.hypot(V[:20, 0] - 2.0, V[:20, 1] - (-0.5))
    top_r = np.hypot(V[-20:, 0] - 2.0, V[-20:, 1] - (-0.5))
    assert float(base_r.mean()) > float(top_r.mean()) * 1.30

    # 2. Sun-shaft gap carver (Opus 5.6 in_wedge math)
    sun_az = 0.61
    pts_xy = np.array(
        [
            [5.0 * math.cos(sun_az), 5.0 * math.sin(sun_az)],       # inside shaft
            [26.0 * math.cos(sun_az), 26.0 * math.sin(sun_az)],     # beyond rmax=24
            [-5.0 * math.cos(sun_az), -5.0 * math.sin(sun_az)],     # opposite side
            [5.0 * math.cos(sun_az + 0.5), 5.0 * math.sin(sun_az + 0.5)],  # outside half_angle
        ],
        dtype=np.float64,
    )
    mask = realism.carve_sun_gap(pts_xy, origin=(0.0, 0.0), sun_az=sun_az, half_angle=0.22, rmax=24.0)
    assert mask.tolist() == [True, False, False, False], f"Unexpected sun-gap mask: {mask}"

    # 3. Ground-hugging curled litter transforms
    def gfn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return 0.08 * np.sin(0.5 * x) + 0.05 * y

    lit = realism.sample_curled_litter_transforms(250, ((-2.0, 4.0), (-2.0, 2.0)), gfn, seed=7)
    gz = gfn(lit["pos"][:, 0], lit["pos"][:, 1])
    dz = lit["pos"][:, 2] - gz
    assert float(dz.min()) >= 0.0015 and float(dz.max()) <= 0.012, f"Floating/sunk litter dz=[{dz.min()}, {dz.max()}]"
    assert len(np.unique(lit["variant_idx"])) >= 20

    # 4. 5-layer Micro-Ecology L1 gate (PASS + missing-layer FAIL + sparse-density FAIL)
    good_manifest = {
        "layers": {k: {"enabled": True, "count": 100} for k in realism.REQUIRED_ECOLOGY_LAYERS},
        "near_density_per_m2": 38.0,
    }
    res_ok = realism.verify_ecology_layers(good_manifest, min_near_density_per_m2=25.0)
    assert res_ok["ok"] is True

    bad_missing = {
        "layers": {k: 50 for k in realism.REQUIRED_ECOLOGY_LAYERS[:-1]},
        "near_density_per_m2": 40.0,
    }
    res_miss = realism.verify_ecology_layers(bad_missing)
    assert res_miss["ok"] is False and "surface_imperfections" in res_miss["missing_layers"]

    bad_sparse = {
        "layers": {k: 50 for k in realism.REQUIRED_ECOLOGY_LAYERS},
        "near_density_per_m2": 12.0,
    }
    res_sparse = realism.verify_ecology_layers(bad_sparse, min_near_density_per_m2=25.0)
    assert res_sparse["ok"] is False

    # 5. Macro shallow DOF profile + zero AO in realism.py
    fw_s, fh_s, foc_s, _ = realism.macro_dof_profile(0.14)
    assert 2.2 <= fh_s <= 3.5 and foc_s < 0.25
    fw_m, fh_m, foc_m, _ = realism.macro_dof_profile(0.30)
    assert 2.2 <= fh_m <= 3.5
    fw_l, fh_l, foc_l, _ = realism.macro_dof_profile(0.78)
    assert 2.8 <= fh_l <= 4.2 and fw_l >= fh_l
    real_src = open(os.path.abspath(realism.__file__), "r", encoding="utf-8").read()
    assert "ShaderNodeAmbientOcclusion" not in real_src


def test_realism_clumped_fur() -> None:
    g = np.random.default_rng(12)
    n = 1500
    roots = np.stack([g.uniform(-0.1, 0.1, n), g.uniform(-0.1, 0.1, n), np.zeros(n)], axis=1)
    normals = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    tangents = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
    pts, radii, layer_id, hue = realism.generate_clumped_fur_curves(
        roots, normals, tangents, length=0.025, base_radius=0.00018, clump_count=32, undercoat_ratio=0.70, curl_amp=0.22, seed=42
    )
    assert pts.shape == (n, 5, 3) and radii.shape == (n, 5)
    assert layer_id.shape == (n,) and hue.shape == (n,)
    uc_frac = float((layer_id == 0).mean())
    assert abs(uc_frac - 0.70) < 0.01
    # Guard hairs are longer and thicker at base than undercoat, and taper sharply toward tips
    uc_len = np.linalg.norm(pts[layer_id == 0, -1] - pts[layer_id == 0, 0], axis=1).mean()
    gd_len = np.linalg.norm(pts[layer_id == 1, -1] - pts[layer_id == 1, 0], axis=1).mean()
    assert gd_len > uc_len * 1.15
    assert float(radii[layer_id == 1, 0].mean()) > float(radii[layer_id == 0, 0].mean())
    assert float(radii[:, -1].max()) < float(radii[:, 0].min())


def test_lookdev_gate_audit_and_compare() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Synthetic crisp high-contrast subject (lower-mid) + creamy bokeh background (upper)
        h, w = 480, 360
        g = np.random.default_rng(99)
        img_good = np.zeros((h, w, 3), dtype=np.uint8)
        # Smooth dark-to-warm bokeh background top
        grad = np.linspace(18, 95, h)[:, None, None]
        img_good[:, :, 0] = np.clip(grad[:, :, 0] * 1.1, 0, 255).astype(np.uint8)
        img_good[:, :, 1] = np.clip(grad[:, :, 0] * 0.95, 0, 255).astype(np.uint8)
        img_good[:, :, 2] = np.clip(grad[:, :, 0] * 0.70, 0, 255).astype(np.uint8)
        # Rich crisp micro-textured sunlit subject + deep shadows in lower-mid focus band
        y0, y1 = int(0.45 * h), int(0.86 * h)
        x0, x1 = int(0.12 * w), int(0.88 * w)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        tex = (
            125
            + 55 * np.sin(xx * 0.65) * np.cos(yy * 0.55)
            + g.normal(0, 36, (y1 - y0, x1 - x0))
        )
        img_good[y0:y1, x0:x1, 0] = np.clip(tex * 1.15, 10, 238).astype(np.uint8)
        img_good[y0:y1, x0:x1, 1] = np.clip(tex * 0.92, 8, 228).astype(np.uint8)
        img_good[y0:y1, x0:x1, 2] = np.clip(tex * 0.65, 6, 200).astype(np.uint8)

        # 2. Synthetic flat over-bounced "studio tent" low-contrast image
        img_flat = np.full((h, w, 3), 145, dtype=np.uint8)
        img_flat += g.integers(-3, 4, size=(h, w, 3), dtype=np.int16).clip(-140, 100).astype(np.uint8)

        p_good = os.path.join(tmp, "good.png")
        p_flat = os.path.join(tmp, "flat.png")
        p_board = os.path.join(tmp, "board.png")
        Image.fromarray(img_good).save(p_good)
        Image.fromarray(img_flat).save(p_flat)

        m_good = lookdev_gate.audit_photorealism_frame(p_good, mode="macro_forest")
        m_flat = lookdev_gate.audit_photorealism_frame(p_flat, mode="macro_forest")
        assert m_good["realism_score"] >= 80.0, m_good
        assert m_good["bokeh_separation_ratio"] > 2.0, m_good
        assert m_good["clip_250_pct"] < 5.0 and m_good["black_hole_pct"] < 2e-5
        assert m_flat["realism_score"] < 40.0, m_flat
        assert any("Flat over-bounced" in d for d in m_flat["diagnostics"]), m_flat["diagnostics"]

        b_res = lookdev_gate.make_ref_vs_render_board([p_good], [p_flat], p_board, title="Unit Test Board")
        assert os.path.isfile(p_board)
        b_im = Image.open(p_board)
        assert b_im.size == (b_res["width"], b_res["height"]) and b_im.width > 1000

        # 3. Mixed-aspect pair (16:9 landscape ref vs 3:4 portrait render) must letterbox without stretching!
        p_land = os.path.join(tmp, "ref_16x9.png")
        p_mix_board = os.path.join(tmp, "board_mixed.png")
        img_land = np.full((180, 320, 3), (200, 120, 60), dtype=np.uint8)
        Image.fromarray(img_land).save(p_land)
        m_res = lookdev_gate.make_ref_vs_render_board([p_land], [p_good], p_mix_board, title="Mixed Aspect", tile_w=360)
        mix_arr = np.asarray(Image.open(p_mix_board), dtype=np.uint8)
        # Portrait 3:4 tile height = 480; 16:9 ref scaled to width 360 has height 202 -> centered with ~139px dark letterbox top/bottom!
        # Left tile starts at x=20, y=84 (hdr_h=64 + pad=20); corner badge covers y=92..118, so y=130..160 at x=200 MUST be letterbox (12,15,20)!
        assert tuple(mix_arr[140, 200].tolist()) == (12, 15, 20), f"Expected dark letterbox, got {mix_arr[140, 200]}"
        # Center of left tile (y=84 + 240 = 324) MUST be the orange 16:9 ref (200, 120, 60)!
        assert tuple(mix_arr[324, 200].tolist()) == (200, 120, 60), f"Expected centered ref pixels, got {mix_arr[324, 200]}"
        assert m_res["width"] == 3 * 20 + 2 * 360


def test_lookdev_gate_compare_renders_diff() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        h, w = 240, 320
        yy, xx = np.mgrid[0:h, 0:w]
        base = np.stack(
            [
                np.clip(80 + 50 * np.sin(xx * 0.08), 0, 255),
                np.clip(110 + 40 * np.cos(yy * 0.07), 0, 255),
                np.clip(90 + 30 * np.sin((xx + yy) * 0.05), 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        mod = base.copy()
        mod[40:100, 180:250] = (245, 235, 40)
        mod[50:90, 190:240:2] = (20, 15, 10)

        p_a = os.path.join(tmp, "before.png")
        p_b = os.path.join(tmp, "after.png")
        out_dir = os.path.join(tmp, "diff_out")
        Image.fromarray(base).save(p_a)
        Image.fromarray(mod).save(p_b)

        same = lookdev_gate.compare_renders(p_a, p_a)
        assert same["ssim"] > 0.9999 and same["delta_e76_mean"] == 0.0 and same["changed_pct"] == 0.0 and same["diff_bbox"] is None

        diff = lookdev_gate.compare_renders(p_a, p_b, out_dir=out_dir, n_crops=4)
        assert diff["ssim"] < 0.98 and diff["delta_e76_max"] > 20.0
        assert diff["changed_pct"] > 4.0 and diff["diff_bbox"] == [180, 40, 250, 100]
        assert len(diff["worst_tiles"]) >= 1 and os.path.isfile(diff["diff_board_png"])
        # Verify non-overlapping worst tiles
        tiles = diff["worst_tiles"]
        for i in range(len(tiles)):
            x1, y1, w1, h1 = tiles[i]["bbox"]
            for j in range(i + 1, len(tiles)):
                x2, y2, w2, h2 = tiles[j]["bbox"]
                assert x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1

        # CLI `diff --json` check
        cli_out = subprocess.check_output(
            [sys.executable, "-m", "btb_engine.lookdev_gate", "diff", p_a, p_b, "--crops", "3", "--json"],
            text=True,
        )
        parsed = json.loads(cli_out)
        assert parsed["diff_bbox"] == [180, 40, 250, 100]


def test_lookdev_session_params_and_daemon() -> None:
    p = lookdev_session.FilmParams()
    p.register("exposure", "float", 0.0, min_val=-4.0, max_val=4.0, description="AgX exposure EV")
    p.register("spp", "int", 32, min_val=1, max_val=4096)
    p.register("use_dof", "bool", True)
    p.register("tag", "str", "base")
    p.register("preset", "choice", "B_golden", choices=("A_mist", "B_golden", "C_bluehour"))
    p.register("sun_color", "vec3", (1.0, 0.85, 0.65), min_val=0.0, max_val=2.0)

    # Bounds & choice enforcement
    for bad_k, bad_v in (("exposure", 9.0), ("preset", "Z_invalid"), ("sun_color", (1.0, 2.0))):
        threw = False
        try:
            p.set(bad_k, bad_v)
        except ValueError:
            threw = True
        assert threw, f"Expected ValueError for {bad_k}={bad_v!r}"

    # Precedence: BTB_PARAMS_JSON < --params-json < repeatable --set (+delta/-delta)
    with tempfile.TemporaryDirectory() as tmp:
        jf = os.path.join(tmp, "override.json")
        open(jf, "w", encoding="utf-8").write(json.dumps({"exposure": 1.0, "spp": 64, "tag": "from_file"}))
        env = {"BTB_PARAMS_JSON": json.dumps({"exposure": -1.0, "spp": 16, "tag": "from_env", "preset": "A_mist"})}
        rest = p.parse_cli(
            [
                "--params-json",
                jf,
                "--set",
                "exposure=+0.5",
                "--set",
                "spp=-12",
                "--set",
                "use_dof=false",
                "--set",
                "sun_color=1.0,0.7,0.4",
                "extra_arg",
            ],
            env=env,
        )
        assert rest == ["extra_arg"]
        assert abs(p["exposure"] - 1.5) < 1e-9
        assert p["spp"] == 52
        assert p["tag"] == "from_file"
        assert p["preset"] == "A_mist"
        assert p["use_dof"] is False
        assert p["sun_color"] == (1.0, 0.7, 0.4)

    # 64-deep undo stack cap
    p2 = lookdev_session.FilmParams()
    p2.register("n", "int", 0, min_val=0, max_val=200)
    for k in range(1, 75):
        p2.set("n", k)
    assert p2.undo_depth == 64
    undone_cnt = 0
    while p2.undo():
        undone_cnt += 1
    assert undone_cnt == 64 and p2["n"] == 10

    # Pure-NumPy reflection & highlight aim (both incoming and outgoing view_dir conventions!)
    r1 = lookdev_session.compute_reflection_and_aim([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, -1.0], dists=(1.0, 2.0))
    r2 = lookdev_session.compute_reflection_and_aim([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 1.0], dists=(1.0, 2.0))
    assert np.allclose(r1["reflection_dir"], [math.sqrt(0.5), 0.0, math.sqrt(0.5)], atol=1e-5)
    assert np.allclose(r1["reflection_dir"], r2["reflection_dir"], atol=1e-6)
    assert np.allclose(r1["aim_highlight_positions"]["2"], [math.sqrt(2.0), 0.0, math.sqrt(2.0)], atol=1e-5)

    # Top-left rect -> Blender bottom-left normalized border
    b = lookdev_session.border_from_pixel_rect([270, 360, 540, 720], 1080, 1440)
    assert b == (0.25, 0.75, 0.25, 0.75), b
    b_clamp = lookdev_session.border_from_pixel_rect([-50, -20, 2000, 3000], 1080, 1440)
    assert b_clamp == (0.0, 1.0, 0.0, 1.0), b_clamp

    # Persistent JSON-lines stdio daemon
    calls = []

    def fake_render(params, *, at=None, out=None, spp=None, rect=None, border=None):
        calls.append((at, out, spp, border, params["exposure"]))
        return {"out": out or "frame.png"}

    def fake_pick(x, y, dists):
        return {"hit": True, "pixel": [x, y], "object": "hero_paw", "dists": list(dists)}

    sess = lookdev_session.LookdevSession(p, render_fn=fake_render, pick_fn=fake_pick, default_width=1080, default_height=1440)
    cmds = [
        {"cmd": "params"},
        {"cmd": "set", "values": {"exposure": "+0.25"}},
        {"cmd": "render", "at": 585, "out": "/tmp/r.png", "spp": 24, "rect": [270, 360, 540, 720]},
        {"cmd": "pick", "x": 540, "y": 720, "dists": [1.0, 2.5]},
        {"cmd": "undo"},
        {"cmd": "quit"},
    ]
    in_buf = io.StringIO("\n".join(json.dumps(c) for c in cmds) + "\n")
    out_buf = io.StringIO()
    assert sess.run_stdio(stdin=in_buf, stdout=out_buf) == 0
    replies = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert len(replies) == 6
    assert replies[0]["ok"] and "exposure" in replies[0]["schema"]
    assert replies[1]["ok"] and abs(replies[1]["params"]["values"]["exposure"] - 1.75) < 1e-9
    assert replies[2]["ok"] and replies[2]["traced_pct"] == 25.0 and replies[2]["elapsed_ms"] >= 0.0
    assert replies[2]["params_receipt"]["values"]["exposure"] == 1.75
    assert replies[3]["ok"] and replies[3]["pick"]["object"] == "hero_paw"
    assert replies[4]["ok"] and abs(replies[4]["params"]["values"]["exposure"] - 1.5) < 1e-9
    assert replies[5]["quit"] is True and len(calls) == 1


def test_materials_wetness_film_and_albedo_guard() -> None:
    # Pure-Python mock Blender node tree to verify apply_wetness_film wiring & zero AO
    class MockSocket:
        _is_socket = True

        def __init__(self, name, default=0.0):
            self.name = name
            self.default_value = default
            self.links = []

        @property
        def is_linked(self):
            return len(self.links) > 0

    class MockLink:
        def __init__(self, from_sock, to_sock):
            self.from_socket = from_sock
            self.to_socket = to_sock

    class MockLinks(list):
        def new(self, a, b):
            lk = MockLink(a, b)
            self.append(lk)
            b.links.append(lk)
            return lk

        def remove(self, lk):
            if lk in self:
                super().remove(lk)
            if lk in lk.to_socket.links:
                lk.to_socket.links.remove(lk)

    class MockSocketMap(dict):
        def __getitem__(self, key):
            if key not in self:
                self[key] = MockSocket(str(key), 0.5)
            return super().__getitem__(key)

        def __contains__(self, key):
            return super().__contains__(key)

    class MockNode:
        def __init__(self, bl_idname):
            self.bl_idname = bl_idname
            self.inputs = MockSocketMap()
            self.outputs = MockSocketMap()

    class MockNodes(list):
        def new(self, bl_idname):
            nd = MockNode(bl_idname)
            self.append(nd)
            return nd

        def clear(self):
            super().clear()

    nt = SimpleNamespace(nodes=MockNodes(), links=MockLinks())
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    for k, dv in (
        ("Base Color", (0.4, 0.3, 0.2, 1.0)),
        ("Roughness", 0.78),
        ("Coat Weight", 0.0),
        ("Coat IOR", 1.5),
        ("Coat Roughness", 0.1),
        ("Coat Normal", (0.0, 0.0, 0.0)),
    ):
        bsdf.inputs[k] = MockSocket(k, dv)

    res = materials.apply_wetness_film(nt, bsdf, wetness=0.80, darken_factor=0.60, wet_roughness=0.05, coat_ior=1.333)
    assert bsdf.inputs["Base Color"].is_linked
    assert bsdf.inputs["Roughness"].is_linked
    assert bsdf.inputs["Coat Weight"].is_linked
    assert bsdf.inputs["Coat Normal"].is_linked
    assert abs(bsdf.inputs["Coat IOR"].default_value - 1.333) < 1e-6
    assert res["coat_normal"] is not None
    assert all(n.bl_idname != "ShaderNodeAmbientOcclusion" for n in nt.nodes)

    # dust_mist_albedo_guard warning & clamp
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        clamped = materials.dust_mist_albedo_guard((0.72, 0.85, 0.99, 1.0), min_albedo=0.985)
        assert len(rec) == 1
        assert clamped == (0.985, 0.985, 0.99, 1.0)
    with warnings.catch_warnings(record=True) as rec2:
        warnings.simplefilter("always")
        ok_col = materials.dust_mist_albedo_guard((0.99, 0.992, 0.995), min_albedo=0.985)
        assert len(rec2) == 0 and ok_col == (0.99, 0.992, 0.995)


def test_choreo_v03_beatgrid_springs_and_arclength() -> None:
    bg = choreo.BeatGrid(120.0, fps=30.0)
    assert abs(bg.beat_s(1) - 0.5) < 1e-12
    assert bg.beat_ns(1000) == 500_000_000_000
    assert bg.beat_frame(4) == 60
    assert abs(bg.sub_s(3, 4) - 0.375) < 1e-12

    # Critically damped spring: zero overshoot when v0=0, vector-safe
    ts = np.linspace(0.0, 1.2, 61)
    y = choreo.spring_critically_damped(ts, duration=0.4, x0=0.0, x1=1.0, v0=0.0)
    assert abs(float(y[0]) - 0.0) < 1e-9
    assert float(y.max()) <= 1.0 + 1e-9, "Critically damped spring must not overshoot when v0=0"
    assert abs(float(y[-1]) - 1.0) < 1e-4

    v_pos = choreo.spring_critically_damped(np.array([0.0, 0.5, 2.0]), 0.4, x0=np.zeros(3), x1=np.array([1.0, 2.0, -3.0]))
    assert v_pos.shape == (3, 3) and np.allclose(v_pos[-1], [1.0, 2.0, -3.0], atol=1e-4)

    nf_settle = choreo.spring_settle_frames(500.0, 0.5, tol_px=0.5, fps=30.0)
    assert nf_settle > 0
    rem_px = abs(1.0 - choreo.spring_critically_damped(nf_settle / 30.0, 0.5, 0.0, 1.0)) * 500.0
    assert rem_px <= 0.501, f"Spring not settled within tolerance at frame {nf_settle}: rem={rem_px}"

    assert choreo.ease_expo_out(0.0) == 0.0 and abs(choreo.ease_expo_out(1.0) - 1.0) < 1e-12
    assert choreo.ease_snap(0.0) == 0.0 and choreo.ease_snap(1.0) == 1.0
    ant = choreo.anticipate_and_snap(np.linspace(0.0, 1.0, 101), pullback=0.14)
    assert abs(float(ant[0])) < 1e-9 and float(ant.min()) < -0.12 and abs(float(ant[-1]) - 1.0) < 1e-9

    # Constant-speed ArcLengthPath
    wps = [[0.0, 0.0, 0.0], [1.0, 1.5, 0.2], [3.5, 0.4, 0.6], [5.0, 2.0, 0.0]]
    path = choreo.ArcLengthPath(wps)
    assert path.length > 5.0
    assert np.allclose(path.eval_u(0.0), wps[0], atol=1e-5)
    assert np.allclose(path.eval_u(1.0), wps[-1], atol=1e-5)
    pts_u = path.eval_u(np.linspace(0.0, 1.0, 41))
    seg_d = np.linalg.norm(np.diff(pts_u, axis=0), axis=1)
    assert float(seg_d.std() / seg_d.mean()) < 0.02, "ArcLengthPath must maintain constant arc speed"
    tan = path.tangent_u(0.5)
    assert abs(float(np.linalg.norm(tan)) - 1.0) < 1e-6


def test_realism_subpixel_fur_denoising() -> None:
    sc = SimpleNamespace(
        cycles=SimpleNamespace(use_denoising=False, denoiser="", denoising_input_passes="", denoising_prefilter="", samples=32),
        render=SimpleNamespace(resolution_percentage=100),
    )
    info = realism.configure_subpixel_fur_denoising(sc, samples=96, prefilter="ACCURATE", trace_detail_scale=1.25)
    assert sc.cycles.use_denoising is True
    assert sc.cycles.denoiser == "OPENIMAGEDENOISE"
    assert sc.cycles.denoising_input_passes == "RGB_ALBEDO_NORMAL"
    assert sc.cycles.denoising_prefilter == "ACCURATE"
    assert sc.cycles.samples == 96
    assert sc.render.resolution_percentage == 125
    assert info["resolution_percentage"] == 125


def test_qa_delivery_seam_flicker_audio() -> None:
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Visual loop seam
        h, w = 128, 128
        yy, xx = np.mgrid[0:h, 0:w]
        f0 = np.stack([100 + 30 * np.sin(xx * 0.1), 120 + 20 * np.cos(yy * 0.1), np.full((h, w), 95)], axis=-1).astype(np.uint8)
        f1 = np.clip(f0.astype(np.int16) + 2, 0, 255).astype(np.uint8)
        f_good_last = np.clip(f0.astype(np.int16) - 2, 0, 255).astype(np.uint8)
        f_bad_last = (255 - f0).astype(np.uint8)

        p0, p1, pgl, pbl = [os.path.join(tmp, fn) for fn in ("f0.png", "f1.png", "fl_ok.png", "fl_bad.png")]
        for arr, p in ((f0, p0), (f1, p1), (f_good_last, pgl), (f_bad_last, pbl)):
            Image.fromarray(arr).save(p)

        ok_seam = qa_delivery.audit_loop_seam(p0, p1, pgl)
        bad_seam = qa_delivery.audit_loop_seam(p0, p1, pbl)
        assert ok_seam["passed"] is True and ok_seam["seam_ssim"] > 0.98
        assert bad_seam["passed"] is False and bad_seam["seam_ssim"] < 0.85 and bad_seam["step_ratio"] > 5.0

        # 2. Temporal flicker + cuts support
        seq_paths = []
        for idx in range(10):
            img = np.clip(f0.astype(np.int16) + idx * 2, 0, 255).astype(np.uint8)
            if idx == 5:
                img = np.clip(img.astype(np.int16) + 60, 0, 255).astype(np.uint8)
            sp = os.path.join(tmp, f"seq_{idx:02d}.png")
            Image.fromarray(img).save(sp)
            seq_paths.append(sp)
        flk_bad = qa_delivery.audit_flicker_sequence(seq_paths, cuts=None, pop_z_thresh=4.5)
        assert flk_bad["passed"] is False and len(flk_bad["luma_pops"]) >= 1
        flk_cut = qa_delivery.audit_flicker_sequence(seq_paths, cuts=[4, 5], pop_z_thresh=4.5)
        assert flk_cut["passed"] is True

        # 3. BS.1770-4 Audio master + +/-20ms seam waveform PNG
        sr = 48000
        dur = 2.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / float(sr)
        # Seamless cyclic 440Hz + 660Hz stereo tone (~ -18 LUFS, peak ~ -12 dBFS, 0 clicks, seamless loop)
        sig_l = 0.14 * np.sin(2.0 * math.pi * 440.0 * t) + 0.08 * np.sin(2.0 * math.pi * 660.0 * t)
        sig_r = 0.14 * np.sin(2.0 * math.pi * 440.0 * t + 0.12) + 0.08 * np.sin(2.0 * math.pi * 660.0 * t)
        wav_ok = os.path.join(tmp, "master_ok.wav")
        seam_png = os.path.join(tmp, "seam.png")
        import wave as _wave

        with _wave.open(wav_ok, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.round(np.stack([sig_l, sig_r], axis=1) * 32767.0).astype("<i2").tobytes())

        aud_ok = qa_delivery.audit_audio_master(wav_ok, loop=True, seam_wave_out=seam_png)
        assert aud_ok["passed"] is True, aud_ok
        assert -24.0 < aud_ok["integrated_lufs"] < -12.0
        assert aud_ok["click_count"] == 0 and aud_ok["clipped_samples"] == 0
        assert os.path.isfile(seam_png) and Image.open(seam_png).size == (1024, 256)

        # Inject a single-sample click + hot loop seam jump -> must fail cleanly
        sig_bad = np.stack([sig_l.copy(), sig_r.copy()], axis=1)
        sig_bad[sr // 2, :] += 0.65
        sig_bad[-1, :] = 0.55
        wav_bad = os.path.join(tmp, "master_bad.wav")
        with _wave.open(wav_bad, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.round(np.clip(sig_bad, -0.99, 0.99) * 32767.0).astype("<i2").tobytes())
        aud_bad = qa_delivery.audit_audio_master(wav_bad, loop=True)
        assert aud_bad["passed"] is False and aud_bad["click_count"] >= 1 and aud_bad["loop_seam_jump"] > 0.1

        # 2-sample digital pop (+0.95) at 48 kHz on -20 dBFS 1 kHz stereo sine must be caught (guard-banded RMS!)
        t48 = np.arange(sr, dtype=np.float64) / float(sr)
        sine20 = 0.10 * np.sin(2.0 * math.pi * 1000.0 * t48)
        pop2 = np.stack([sine20, sine20], axis=1)
        pop2[sr // 2 : sr // 2 + 2, :] = 0.95
        wav_pop2 = os.path.join(tmp, "pop2_48k.wav")
        with _wave.open(wav_pop2, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.round(pop2 * 32767.0).astype("<i2").tobytes())
        aud_pop2 = qa_delivery.audit_audio_master(wav_pop2, loop=True)
        assert aud_pop2["click_count"] >= 1, f"Failed to detect 2-sample 48kHz pop: {aud_pop2}"

        # 1-sample impulse (+0.99) at 24 kHz must also be caught cleanly!
        sr24 = 24000
        t24 = np.arange(sr24, dtype=np.float64) / float(sr24)
        s24 = 0.10 * np.sin(2.0 * math.pi * 1000.0 * t24)
        imp24 = np.stack([s24, s24], axis=1)
        imp24[sr24 // 2, :] = 0.99
        wav_imp24 = os.path.join(tmp, "imp1_24k.wav")
        with _wave.open(wav_imp24, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr24)
            wf.writeframes(np.round(imp24 * 32767.0).astype("<i2").tobytes())
        aud_imp24 = qa_delivery.audit_audio_master(wav_imp24, loop=True)
        assert aud_imp24["click_count"] >= 1, f"Failed to detect 1-sample 24kHz impulse: {aud_imp24}"


def test_asset_cache_atomic_and_lru() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        c = asset_cache.AssetCache(tmp)
        k1 = c.make_key("paw_sdf", "v1", a=1, b=[2, 3], arr=np.array([1.0, 2.0]))
        k2 = c.make_key("paw_sdf", "v1", b=[2, 3], arr=np.array([1.0, 2.0]), a=1)
        k3 = c.make_key("paw_sdf", "v2", a=1, b=[2, 3], arr=np.array([1.0, 2.0]))
        assert k1 == k2 and len(k1) == 64 and k1 != k3

        arr_in = np.arange(200, dtype=np.float32).reshape(20, 10)
        c.put_array(k1, arr_in)
        assert np.array_equal(c.get_array(k1), arr_in)

        d_in = {"V": np.ones((10, 3), dtype=np.float32), "F": np.zeros((5, 3), dtype=np.int32)}
        c.put_array(k3, d_in)
        d_out = c.get_array(k3)
        assert isinstance(d_out, dict) and np.array_equal(d_out["V"], d_in["V"])

        kj = c.make_key("meta", 1)
        c.put_json(kj, {"species": "otter", "rounds": 8})
        assert c.get_json(kj) == {"species": "otter", "rounds": 8}

        kb = c.make_key("blob", 1)
        c.put_bytes(kb, b"B" * 4096)
        assert c.get_bytes(kb) == b"B" * 4096

        # Make k1 explicitly oldest and kb newest, then prune to keep newest
        p_k1 = c._path_for(k1, "npz")
        os.utime(p_k1, (1000.0, 1000.0))
        pruned = c.prune_lru(max_bytes=5000)
        assert pruned["evicted_count"] >= 1 and pruned["remaining_bytes"] <= 5000
        assert c.get_bytes(kb) is not None


def test_catalog_search_and_cli() -> None:
    hits_wet = catalog.search_catalog("wetness", limit=10)
    assert any(h["name"] == "apply_wetness_film" for h in hits_wet), hits_wet
    hits_beat = catalog.search_catalog("BeatGrid", limit=10)
    assert any(h["name"] == "BeatGrid" for h in hits_beat), hits_beat
    hits_diff = catalog.search_catalog("compare_renders", limit=10)
    assert any(h["name"] == "compare_renders" for h in hits_diff), hits_diff
    cli_out = subprocess.check_output(
        [sys.executable, "-m", "btb_engine.catalog", "shadow", "--limit", "5", "--json"],
        text=True,
    )
    arr = json.loads(cli_out)
    assert isinstance(arr, list) and len(arr) >= 1 and all("signature" in r for r in arr)


if __name__ == "__main__":
    test_blender_python_import_isolation()
    test_choreo_primitives_and_guards()
    test_grasp_solver_and_3d_verification()
    test_cycles_guardrails_and_material_ast()
    test_particles_slowmo_dt_real_and_fast_prints()
    test_audio_bus_48khz_and_sync()
    test_realism_shadow_body_presets()
    test_realism_micro_ecology_and_lighting()
    test_realism_clumped_fur()
    test_lookdev_gate_audit_and_compare()
    test_lookdev_gate_compare_renders_diff()
    test_lookdev_session_params_and_daemon()
    test_materials_wetness_film_and_albedo_guard()
    test_choreo_v03_beatgrid_springs_and_arclength()
    test_realism_subpixel_fur_denoising()
    test_qa_delivery_seam_flicker_audio()
    test_asset_cache_atomic_and_lru()
    test_catalog_search_and_cli()
    print("ALL btb-film-engine v0.3.0 unit tests PASSED!")
