"""One-Command New Film Project Scaffolder (`python3 -m btb_engine.scaffold`).

Generates a complete, immediately runnable procedural 3D POV micro-film project wired to
`btb_engine`, including:
  - `scene_spec.py` (~60-line declarative spec)
  - `src/config.py`, `src/film.py` (900f 30fps `build/track.npz` with saccades, slow-mo, zero moonwalk, loop)
  - `src/audio.py` (30s 48kHz stereo `build/audio.wav` synced <= 3ms)
  - `tools/` (`local_playblast.py`, `make_contact_sheet.py`, `m3_audit.py`, `compliance_lint.py`)
  - `cloud/` (`runpod_pod.py`, `setup_linux_gpu.sh`, `run_xhs_pipeline.sh`, `sync_and_run.sh`)
  - `xhs/` (`XHS_PUBLISH_KIT.md` 100% pure compliant, `DOUYIN_PUBLISH_KIT.md` Seedance / zero Sora)
"""
from __future__ import annotations

import argparse
import os
import stat
import sys
from typing import Any, Dict, List, Optional

from btb_engine._templates import (
    render_douyin_publish_kit,
    render_run_xhs_pipeline_sh,
    render_runpod_pod_py,
    render_setup_linux_gpu_sh,
    render_sync_and_run_sh,
    render_tools_compliance_lint_py,
    render_tools_contact_sheet_py,
    render_tools_lookdev_gate_py,
    render_tools_m3_audit_py,
    render_tools_playblast_py,
    render_tools_qa_delivery_py,
    render_xhs_publish_kit,
)
from btb_engine.realism import REQUIRED_ECOLOGY_LAYERS, SPECIES_SHADOW_PRESETS, macro_dof_profile

ANIMAL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "otter": {"cn": "水獭", "paw_preset": "otter", "shadow_preset": "otter", "prop_cn": "樱花小溪贝壳", "eye_h": 0.30, "sway_hz": 2.1},
    "fox": {"cn": "小狐狸", "paw_preset": "fox", "shadow_preset": "fox", "prop_cn": "红枫松果", "eye_h": 0.48, "sway_hz": 2.0},
    "red_panda": {"cn": "小熊猫", "paw_preset": "bear", "shadow_preset": "red_panda", "prop_cn": "露珠嫩竹叶", "eye_h": 0.32, "sway_hz": 2.0},
    "cat": {"cn": "小猫", "paw_preset": "cat", "shadow_preset": "fox", "prop_cn": "小鱼干", "eye_h": 0.28, "sway_hz": 2.2},
    "panda": {"cn": "大熊猫", "paw_preset": "bear", "shadow_preset": "panda", "prop_cn": "霜雪嫩冬笋", "eye_h": 0.78, "sway_hz": 1.9},
    "squirrel": {"cn": "小松鼠", "paw_preset": "cat", "shadow_preset": "squirrel", "prop_cn": "橡果", "eye_h": 0.14, "sway_hz": 2.4},
}

SEASON_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "spring": {
        "cn": "春日樱花溪谷",
        "ambience": "stream",
        "footstep": "water",
        "particle": "petals",
        "substrate": "mud",
        "presets": {
            "A_mist": {"label_cn": "晨雾樱溪", "sun_el_deg": 20.0, "sun_color": [0.95, 0.96, 1.00], "exposure": -0.10},
            "B_golden": {"label_cn": "暖阳落樱", "sun_el_deg": 17.0, "sun_color": [1.00, 0.84, 0.66], "exposure": 0.00},
            "C_bluehour": {"label_cn": "暮樱蓝调", "sun_el_deg": 7.0, "sun_color": [0.96, 0.74, 0.82], "exposure": -0.20},
        },
    },
    "summer": {
        "cn": "盛夏青翠溪林",
        "ambience": "stream",
        "footstep": "water",
        "particle": "rain",
        "substrate": "mud",
        "presets": {
            "A_mist": {"label_cn": "雨后翠雾", "sun_el_deg": 24.0, "sun_color": [0.92, 0.98, 0.96], "exposure": -0.15},
            "B_golden": {"label_cn": "林间碎金", "sun_el_deg": 19.0, "sun_color": [1.00, 0.88, 0.64], "exposure": 0.00},
            "C_bluehour": {"label_cn": "夏夜蓝调", "sun_el_deg": 6.0, "sun_color": [0.76, 0.84, 1.00], "exposure": -0.25},
        },
    },
    "autumn": {
        "cn": "深秋红枫林径",
        "ambience": "forest",
        "footstep": "leaves",
        "particle": "leaves",
        "substrate": "sand",
        "presets": {
            "A_mist": {"label_cn": "秋晨薄雾", "sun_el_deg": 20.0, "sun_color": [0.96, 0.94, 0.90], "exposure": -0.15},
            "B_golden": {"label_cn": "琥珀斜阳", "sun_el_deg": 15.0, "sun_color": [1.00, 0.74, 0.42], "exposure": 0.00},
            "C_bluehour": {"label_cn": "暮秋靛蓝", "sun_el_deg": 6.5, "sun_color": [0.88, 0.70, 0.78], "exposure": -0.22},
        },
    },
    "winter": {
        "cn": "冬雪初雪山谷",
        "ambience": "winter_wind",
        "footstep": "snow",
        "particle": "snow",
        "substrate": "snow",
        "presets": {
            "A_mist": {"label_cn": "清冷雾雪", "sun_el_deg": 22.0, "sun_color": [0.90, 0.95, 1.00], "exposure": -0.25},
            "B_golden": {"label_cn": "暖金冬阳", "sun_el_deg": 15.0, "sun_color": [1.00, 0.72, 0.40], "exposure": 0.00},
            "C_bluehour": {"label_cn": "蓝调雪暮", "sun_el_deg": 6.0, "sun_color": [0.84, 0.88, 1.00], "exposure": -0.30},
        },
    },
}


def _write(path: str, content: str, executable: bool = False) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    if executable:
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _render_scene_spec(slug: str, topic: str, animal: str, season: str, a_cfg: Dict[str, Any], s_cfg: Dict[str, Any]) -> str:
    shadow_sp = str(a_cfg.get("shadow_preset", "otter"))
    if shadow_sp not in SPECIES_SHADOW_PRESETS:
        shadow_sp = "otter"
    f_walk, f_hero, foc_hero, dof_notes = macro_dof_profile(float(a_cfg["eye_h"]))
    macro_dof_dict = {
        "fstop_walk": f_walk,
        "fstop_hero": f_hero,
        "focus_hero_m": foc_hero,
        "notes": dof_notes,
    }
    ecology_dict = {
        "layers": {
            "ground_base": {"enabled": True, "count": 1, "note": f"{s_cfg['substrate']} sculpted micro-relief terrain"},
            "moss_or_gravel": {"enabled": True, "count": 180, "note": "root collars, mossy cushions & wet stream pebbles"},
            "curled_litter": {"enabled": True, "count": 650, "note": "24+ curled ground-hugging leaf/petal/twig variants"},
            "vertical_understory": {"enabled": True, "count": 140, "note": "ferns, sedges, reeds & low mossy stalks"},
            "surface_imperfections": {"enabled": True, "count": 220, "note": "dew droplets, bark lichens, roots & twigs"},
        },
        "near_density_per_m2": 42.0,
    }
    assert set(ecology_dict["layers"].keys()) == set(REQUIRED_ECOLOGY_LAYERS)
    return f'''"""Declarative Scene Specification for {slug} ({topic}) — BTB Hyper-Realism v0.2.

Single declarative source of truth driving choreography, audio, 5-layer micro-ecology,
mandatory ShadowBody self-shadowing, shallow macro DOF, Reference-First lookdev, and cloud export.
"""
from __future__ import annotations

SLUG = {slug!r}
TOPIC_CN = {topic!r}
ANIMAL = {animal!r}
ANIMAL_CN = {a_cfg["cn"]!r}
SEASON = {season!r}
SEASON_CN = {s_cfg["cn"]!r}
PROP_CN = {a_cfg["prop_cn"]!r}

DURATION_SEC = 30.0
FPS = 30
TOTAL_FRAMES = 900
EYE_HEIGHT_M = {a_cfg["eye_h"]}
SWAY_HZ = {a_cfg["sway_hz"]}

# 4-Act POV Micro-Film Timeline (seconds)
ACTS = {{
    "act1_wakeup": (0.0, 3.2),
    "act2_slowmo_wonder": (3.2, 10.6),
    "act3_hero_forage": (10.6, 21.5),
    "act4_return_home": (21.5, 30.0),
}}

SLOWMO_WINDOW = (7.9, 9.9)
SLOWMO_FACTOR = 0.20

# 1-indexed hero cover & lookdev frames
COVER_FRAMES = {{
    "intro": 45,
    "slowmo": 270,
    "hero": 585,
}}

# Audio & Procedural Physics Presets
AMBIENCE_PRESET = {s_cfg["ambience"]!r}
FOOTSTEP_MATERIAL = {s_cfg["footstep"]!r}
PARTICLE_PRESET = {s_cfg["particle"]!r}
PAW_PRESET = {a_cfg["paw_preset"]!r}
SUBSTRATE_PRESET = {s_cfg["substrate"]!r}

# Hyper-Realism v0.2 Lookdev & Micro-Ecology Contract
species_shadow = {shadow_sp!r}
reference_photos = [
    # Populate with 3-5 real macro photography references before Gate A/B:
    # "refs/ref_01_lighting.jpg",
    # "refs/ref_02_fur_macro.jpg",
]
ecology_layers = {ecology_dict!r}
macro_dof = {macro_dof_dict!r}
target_lookdev_rounds = 8

SPECIES_SHADOW = species_shadow
REFERENCE_PHOTOS = reference_photos
ECOLOGY_LAYERS = ecology_layers
MACRO_DOF = macro_dof
TARGET_LOOKDEV_ROUNDS = target_lookdev_rounds

# Gate A Lookdev Lighting Presets (A / B / C)
ACTIVE_PRESET = "B_golden"
LIGHTING_PRESETS = {s_cfg["presets"]!r}
'''


def _render_src_config() -> str:
    return '''"""Project config delegating standard Cycles profiles to `btb_engine.cycles_core`."""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scene_spec as SPEC
from btb_engine.cycles_core import (
    PROFILES,
    QUALITY_PRESETS,
    equisolid_k,
    get_profile,
    get_quality,
    profile_dims,
)

PROJECT_ID = SPEC.SLUG
PROJECT_TITLE_CN = SPEC.TOPIC_CN
FPS = SPEC.FPS
TOTAL_FRAMES = SPEC.TOTAL_FRAMES
ACTIVE_PRESET = SPEC.ACTIVE_PRESET
COVER_FRAMES = SPEC.COVER_FRAMES
LIGHTING_PRESETS = SPEC.LIGHTING_PRESETS


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect project config")
    ap.add_argument("--dump-json", action="store_true")
    args = ap.parse_args()
    if args.dump_json:
        print(
            json.dumps(
                {
                    "project_id": PROJECT_ID,
                    "title_cn": PROJECT_TITLE_CN,
                    "fps": FPS,
                    "total_frames": TOTAL_FRAMES,
                    "active_preset": ACTIVE_PRESET,
                    "cover_frames": COVER_FRAMES,
                    "profiles": PROFILES,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_src_film() -> str:
    return '''#!/usr/bin/env python3
"""30.0s 4-Act POV Choreography Baker powered by `btb_engine.choreo` -> build/track.npz.

Generates 900 frames @ 30fps (3 shutter sub-frames) with:
  - 0.16-0.22s minimum-jerk animal head saccades
  - 2.0s 0.20x slow-mo clock integration (Act 2 wonder beat)
  - Heading-aligned waddle walk with ZERO moonwalking
  - Continuous zero-discontinuity camera-tracked pickup arc (Act 3)
  - Smooth 180-deg return turn + seamless loop closure (f0001 == f0900)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scene_spec as SPEC
from btb_engine.choreo import (
    assert_loop_continuity,
    assert_zero_moonwalk,
    build_slowmo_clock,
    build_tracked_pluck,
    build_turn_180,
    build_waddle_walk,
    bump,
    cam_matrix_from_fwd,
    continuous_quats,
    mat_to_quat,
    rotm,
    sacc,
    ss,
    unit,
    wob,
)


def ground_z(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_a = np.asarray(x, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)
    return 0.03 * np.sin(0.55 * x_a) * np.cos(0.45 * y_a)


def bake_track(out_path: str) -> str:
    fps = int(SPEC.FPS)
    dur = float(SPEC.DURATION_SEC)
    nf = int(SPEC.TOTAL_FRAMES)
    h_eye = float(SPEC.EYE_HEIGHT_M)

    t_f, t_sub, slow, tau = build_slowmo_clock(
        dur=dur,
        fps=fps,
        slow_window=SPEC.SLOWMO_WINDOW,
        slow_factor=SPEC.SLOWMO_FACTOR,
    )

    # 1. 4-Act forward-only waypoint path [t, x, y, eye_h_above_ground]
    pos_keys = np.array(
        [
            [0.00, 0.00,  0.00, h_eye * 0.78],
            [1.80, 0.02,  0.00, h_eye * 0.80],
            [3.20, 0.85,  0.05, h_eye * 0.92],
            [6.40, 2.75, -0.18, h_eye * 0.96],
            [7.45, 2.85, -0.18, h_eye * 1.00],
            [9.95, 2.85, -0.18, h_eye * 1.00],
            [11.45, 3.65,  0.22, h_eye * 0.90],
            [12.30, 3.72,  0.22, h_eye * 0.86],
            [13.30, 3.75,  0.22, h_eye * 1.00],
            [21.50, 3.75,  0.22, h_eye * 1.00],
            [22.50, 3.75,  0.22, h_eye * 0.98],
            [23.50, 3.72,  0.22, h_eye * 0.92],
            [25.60, 1.75,  0.14, h_eye * 0.90],
            [27.60, 0.00,  0.00, h_eye * 0.78],
            [30.00, 0.00,  0.00, h_eye * 0.78],
        ],
        dtype=np.float64,
    )
    walk = build_waddle_walk(
        t_sub,
        pos_keys,
        sway_hz=float(SPEC.SWAY_HZ),
        lat_amp=0.028,
        bob_amp=0.015,
        roll_amp=0.024,
        ground_fn=ground_z,
    )
    eye = walk["eye"]  # (NF, 3, 3)

    # Enforce exact f0001 == f0900 eye position closure
    loop_blend = ss(28.8, 29.967, t_sub)[..., None]
    eye = eye * (1.0 - loop_blend) + eye[0:1, 1:2, :] * loop_blend

    # 2. Path-aligned heading yaw: outbound tangent -> 180-deg turn home (22.5-23.5s) -> return tangent -> 180-deg settle turn (28.1-29.4s -> 2*pi == 0)
    gw = walk["gait_weight"]
    out_mask = 1.0 - ss(22.2, 22.6, t_sub)
    ret_mask = ss(23.4, 23.8, t_sub) * (1.0 - ss(27.6, 28.0, t_sub))
    yaw_out_delta = np.arctan2(np.sin(walk["yaw_move"]), np.cos(walk["yaw_move"])) * gw * out_mask
    yaw_ret_delta = np.arctan2(np.sin(walk["yaw_move"] - math.pi), np.cos(walk["yaw_move"] - math.pi)) * gw * ret_mask
    yaw_base = (
        build_turn_180(t_sub, 22.50, 23.48, 0.0, math.pi)
        + (build_turn_180(t_sub, 28.05, 29.45, 0.0, math.pi))
        + yaw_out_delta
        + yaw_ret_delta
    )

    # Snappy 0.16-0.22s animal head saccades (naturally calm during fast forward strides & loop boundary!)
    sacc_yaw = sacc(
        t_sub,
        [
            (0.65, +0.26, 0.18),
            (1.35, -0.18, 0.18),
            (1.90,  0.00, 0.16),
            (7.70, +0.16, 0.22),
            (9.90,  0.00, 0.16),
            (18.00, +0.22, 0.18),
            (18.55,  0.00, 0.18),
        ],
        v0=0.0,
    )
    sacc_pitch = sacc(
        t_sub,
        [
            (0.75, +0.06, 0.18),
            (1.95, -0.04, 0.18),
            (7.75, +0.34, 0.22),
            (10.05, -0.16, 0.20),
            (12.30, +0.02, 0.35),
            (18.00, +0.20, 0.18),
            (18.55, +0.02, 0.18),
            (24.00, -0.14, 0.22),
            (27.60,  0.00, 0.24),
        ],
        v0=0.0,
    )
    env_loop = (1.0 - ss(29.0, 29.85, t_sub)) * ss(0.05, 0.45, t_sub)
    yaw = yaw_base + sacc_yaw * (1.0 - 0.85 * gw) * env_loop + 0.015 * wob(t_sub, 0.35, 11) * env_loop
    pitch = sacc_pitch * env_loop + 0.010 * wob(t_sub, 0.42, 23) * env_loop
    roll = walk["roll"] * env_loop

    # 3. Camera-tracked Act 3 pickup arc (continuous zero-discontinuity!)
    t_pop = 12.30
    ground_pos = np.array([4.14, 0.22, float(ground_z(4.14, 0.22)) + 0.09], dtype=np.float64)
    hold_pos = np.array([3.75 + 0.335, 0.224, float(ground_z(3.75, 0.22)) + h_eye - 0.062], dtype=np.float64)
    ground_R = rotm(np.array([0.0, 1.0, 0.0]), 0.12)
    hold_R = rotm(np.array([1.0, 0.0, 0.0]), -0.14)
    pluck = build_tracked_pluck(t_sub, 11.45, t_pop, 13.30, ground_pos, hold_pos, ground_R, hold_R)
    prop_loc = pluck["pos"]
    prop_R = pluck["R"]
    prop_quat = np.zeros((nf, 3, 4), dtype=np.float64)
    for i in range(nf):
        for j in range(3):
            prop_quat[i, j] = mat_to_quat(prop_R[i, j])
    prop_quat = continuous_quats(prop_quat)
    prop_vis = (t_f < 21.55).astype(np.float64)

    # 4. Build orthonormal camera matrices R & unit forward vectors fwd
    fwd = np.zeros((nf, 3, 3), dtype=np.float64)
    R = np.zeros((nf, 3, 3, 3), dtype=np.float64)
    for i in range(nf):
        for j in range(3):
            cp = math.cos(float(pitch[i, j]))
            sp = math.sin(float(pitch[i, j]))
            cy = math.cos(float(yaw[i, j]))
            sy = math.sin(float(yaw[i, j]))
            f_vec = np.array([cp * cy, cp * sy, sp], dtype=np.float64)
            lw = float(pluck["look_weight"][i, j])
            if lw > 1e-4:
                to_prop = unit(prop_loc[i, j] - eye[i, j])
                f_vec = unit((1.0 - 0.55 * lw) * f_vec + (0.55 * lw) * to_prop)
            fwd[i, j] = f_vec
            R[i, j] = cam_matrix_from_fwd(f_vec, roll=float(roll[i, j]))

    # 5. Eyelids (0.58 open -> natural blinks -> 0.58 seamless close)
    lid_open = 0.58 * (1.0 - ss(0.0, 0.65, t_f))
    lid_b1 = 0.78 * np.exp(-((t_f - 10.12) / 0.075) ** 2)
    lid_b2 = 0.80 * np.exp(-((t_f - 18.18) / 0.075) ** 2)
    lid_close = 0.58 * ss(29.00, 29.967, t_f)
    lid = np.clip(np.maximum.reduce([lid_open, lid_b1, lid_b2, lid_close]), 0.0, 0.92)

    # 6. Footsteps along forward legs & Act 3 interactive beats
    step_times = [2.65, 3.18, 3.70, 4.22, 4.74, 5.26, 5.78, 6.30, 10.55, 11.10, 23.75, 24.28, 24.80, 25.32, 25.84, 26.36, 26.88]
    steps = []
    for k, ts in enumerate(step_times):
        idx = min(nf - 1, int(round(ts * fps)))
        e_pt = eye[idx, 1]
        f_pt = fwd[idx, 1]
        y_st = math.atan2(float(f_pt[1]), float(f_pt[0]))
        side = +1.0 if (k % 2 == 0) else -1.0
        sx = float(e_pt[0] + 0.14 * math.cos(y_st) - side * 0.14 * math.sin(y_st))
        sy = float(e_pt[1] + 0.14 * math.sin(y_st) + side * 0.14 * math.cos(y_st))
        steps.append([float(ts), sx, sy, y_st, side, 0.032])
    steps_arr = np.array(steps, dtype=np.float64)

    peel_times = np.array([13.78, 14.62], dtype=np.float64)
    bite_times = np.array([15.75, 16.55, 17.35, 18.85, 19.95, 20.70], dtype=np.float64)
    shake_amp = np.clip(bump(t_f, 7.55, 7.90, 9.85, 10.35), 0.0, 1.0)

    # Mandatory Gate Assertions: ZERO moonwalk & seamless f0001 == f0900 loop!
    mw = assert_zero_moonwalk(eye, fwd, fps=fps)
    lp = assert_loop_continuity(eye, fwd, lid)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(
        out_path,
        t_f=t_f,
        t_sub=t_sub,
        slow=slow,
        tau=tau,
        eye=eye,
        R=R,
        fwd=fwd,
        lid=lid,
        steps=steps_arr,
        prop_loc=prop_loc,
        prop_quat=prop_quat,
        prop_vis=prop_vis,
        pluck_pop_time=np.array([t_pop], dtype=np.float64),
        peel_times=peel_times,
        bite_times=bite_times,
        shake_amp=shake_amp,
    )
    print(f"[film] Baked {out_path} ({nf}f) | moonwalk={mw} | loop={lp}")
    return out_path


if __name__ == "__main__":
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "track.npz")
    bake_track(dst)
'''


def _render_src_audio() -> str:
    return '''#!/usr/bin/env python3
"""Procedural 48kHz stereo ASMR audio synthesizer powered by `btb_engine.audio_bus`."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scene_spec as SPEC
from btb_engine.audio_bus import AudioBus, verify_audio_sync


def build_audio(track_path: str, wav_path: str) -> str:
    tr = dict(np.load(track_path))
    bus = AudioBus(dur=float(SPEC.DURATION_SEC), sr=48000, seed=42)

    bus.add_ambience_bed(preset=str(SPEC.AMBIENCE_PRESET), amp=0.10, slow_curve=tr["slow"])
    bus.add_wind_gust(SPEC.SLOWMO_WINDOW[0], SPEC.SLOWMO_WINDOW[1], amp=0.18, slow_factor=float(SPEC.SLOWMO_FACTOR))

    event_times = []
    for row in tr["steps"]:
        ts, side, depth_m = float(row[0]), float(row[4]), float(row[5])
        bus.add_footstep(ts, material=str(SPEC.FOOTSTEP_MATERIAL), pan=-0.28 * side, amp=1.0, depth=depth_m / 0.032)
        event_times.append(ts)

    t_pop = float(np.asarray(tr["pluck_pop_time"]).ravel()[0])
    bus.add_pluck_pop(t_pop, pan=0.05, amp=1.05)
    event_times.append(t_pop)

    for k, pt in enumerate(np.asarray(tr["peel_times"]).ravel()):
        bus.add_sheath_rip(float(pt), dur=0.40, pan=-0.12 if k % 2 == 0 else +0.12, amp=1.0)
        event_times.append(float(pt))

    for bt in np.asarray(tr["bite_times"]).ravel():
        bus.add_crisp_bite(float(bt), pan=0.0, amp=1.05)
        event_times.append(float(bt))

    stats = bus.master_and_write(
        wav_path,
        target_peak_dbfs=-3.5,
        apply_reverb=True,
        reverb_preset="snow" if SPEC.SEASON == "winter" else "stream",
    )
    sync = verify_audio_sync(wav_path, event_times, max_offset_ms=5.0)
    print(f"[audio] Wrote {wav_path} | peak={stats['peak_dbfs']}dBFS | sync_ok={sync['ok']} max_off={sync['max_abs_offset_ms']}ms")
    if not sync["ok"]:
        raise RuntimeError(f"Audio sync check failed: {sync}")
    return wav_path


if __name__ == "__main__":
    t_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "track.npz")
    w_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "build", "audio.wav")
    build_audio(t_path, w_path)
'''


def scaffold_project(
    slug: str,
    topic: str,
    out_dir: str,
    animal: str = "otter",
    season: str = "spring",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Generate a complete runnable BTB procedural 3D POV film repository at `out_dir`."""
    out_abs = os.path.abspath(out_dir)
    if os.path.exists(out_abs) and os.listdir(out_abs) and not overwrite:
        raise FileExistsError(f"Output directory {out_abs} already exists and is non-empty (pass --overwrite to replace)")

    a_key = animal.strip().lower()
    s_key = season.strip().lower()
    a_cfg = ANIMAL_DEFAULTS.get(
        a_key,
        {"cn": topic or animal, "paw_preset": "bear", "shadow_preset": "otter", "prop_cn": "自然果实", "eye_h": 0.45, "sway_hz": 2.0},
    )
    s_cfg = SEASON_DEFAULTS.get(s_key, SEASON_DEFAULTS["spring"])

    os.makedirs(out_abs, exist_ok=True)
    created: List[str] = []

    def emit(rel: str, content: str, executable: bool = False) -> None:
        full = os.path.join(out_abs, rel)
        _write(full, content, executable=executable)
        created.append(rel)

    emit("scene_spec.py", _render_scene_spec(slug, topic, a_key, s_key, a_cfg, s_cfg))
    emit("src/config.py", _render_src_config())
    emit("src/film.py", _render_src_film(), executable=True)
    emit("src/audio.py", _render_src_audio(), executable=True)

    emit("tools/local_playblast.py", render_tools_playblast_py(slug), executable=True)
    emit("tools/make_contact_sheet.py", render_tools_contact_sheet_py(), executable=True)
    emit("tools/m3_audit.py", render_tools_m3_audit_py(), executable=True)
    emit("tools/lookdev_gate.py", render_tools_lookdev_gate_py(), executable=True)
    emit("tools/qa_delivery.py", render_tools_qa_delivery_py(), executable=True)
    emit("tools/compliance_lint.py", render_tools_compliance_lint_py(), executable=True)

    emit("cloud/runpod_pod.py", render_runpod_pod_py(default_pod_name=f"{slug}-4090"), executable=True)
    emit("cloud/setup_linux_gpu.sh", render_setup_linux_gpu_sh(), executable=True)
    emit("cloud/run_xhs_pipeline.sh", render_run_xhs_pipeline_sh(slug, topic), executable=True)
    emit("cloud/sync_and_run.sh", render_sync_and_run_sh(slug, topic), executable=True)

    emit("xhs/XHS_PUBLISH_KIT.md", render_xhs_publish_kit(slug, topic, a_cfg["cn"], s_cfg["cn"], a_cfg["prop_cn"]))
    emit("xhs/DOUYIN_PUBLISH_KIT.md", render_douyin_publish_kit(slug, topic, a_cfg["cn"], s_cfg["cn"], a_cfg["prop_cn"]))

    emit(
        ".gitignore",
        "__pycache__/\n*.py[cod]\n.venv/\nbuild/\ndist/\n.DS_Store\n.runpod_session.json\n*.mp4\n*.wav\n*.exr\n",
    )
    emit(
        "requirements.txt",
        "numpy>=1.24\nscipy>=1.11\nnumba>=0.60\npillow>=10.0\nopencv-python-headless>=4.9\nscikit-image>=0.22\nOpenEXR>=3.2\nPyYAML>=6.0\n",
    )
    emit(
        "README.md",
        f"# {slug} ({topic})\n\n"
        f"Scaffolded by `btb-film-engine` for `{a_key}` / `{s_key}`.\n\n"
        "## Instant Local Loop (< 5 seconds)\n\n"
        "```bash\n"
        "python3 src/film.py\n"
        "python3 src/audio.py\n"
        "python3 tools/m3_audit.py\n"
        "python3 tools/local_playblast.py\n"
        "python3 tools/compliance_lint.py\n"
        "```\n",
    )

    return {"out_dir": out_abs, "slug": slug, "topic": topic, "animal": a_key, "season": s_key, "files": created}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Scaffold a new Before The Build procedural 3D POV micro-film project")
    ap.add_argument("--slug", required=True, help="URL/repo slug, e.g. otter-sakura")
    ap.add_argument("--topic", required=True, help="Chinese topic title, e.g. 樱花水獭")
    ap.add_argument("--out-dir", required=True, help="Target directory for the new film project")
    ap.add_argument("--animal", default="otter", help="Creature preset (otter | fox | cat | panda | squirrel | custom)")
    ap.add_argument("--season", default="spring", help="Season preset (spring | summer | autumn | winter)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting files in a non-empty directory")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    res = scaffold_project(
        slug=args.slug,
        topic=args.topic,
        out_dir=args.out_dir,
        animal=args.animal,
        season=args.season,
        overwrite=args.overwrite,
    )
    print(f"[scaffold] Created {len(res['files'])} files for '{res['slug']}' ({res['topic']}) at {res['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
