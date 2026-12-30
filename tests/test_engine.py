"""Comprehensive unit & guardrail test suite for `btb-film-engine`."""
from __future__ import annotations

import ast
import math
import os
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from btb_engine import audio_bus, choreo, cycles_core, grasp, materials, particles, scaffold

ENGINE_DIR = os.path.dirname(os.path.abspath(choreo.__file__))
BLENDER_MODULES = (
    "__init__.py",
    "choreo.py",
    "grasp.py",
    "cycles_core.py",
    "materials.py",
    "particles.py",
)
FORBIDDEN_BLENDER_IMPORTS = {"PIL", "scipy", "cv2", "skimage", "numba", "OpenEXR", "PyOpenColorIO", "bpy"}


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


if __name__ == "__main__":
    test_blender_python_import_isolation()
    test_choreo_primitives_and_guards()
    test_grasp_solver_and_3d_verification()
    test_cycles_guardrails_and_material_ast()
    test_particles_slowmo_dt_real_and_fast_prints()
    test_audio_bus_48khz_and_sync()
    print("ALL btb-film-engine unit tests PASSED!")
