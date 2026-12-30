# btb-film-engine

Reusable core engine and pre-baked Blender 5.1 Cycles Docker toolchain for **Before The Build (`@beforethebuild` / 《零号蓝图》)** procedural 3D first-person micro-films.

## Core Modules (`btb_engine`)

All Blender-loaded modules (`choreo`, `grasp`, `cycles_core`, `materials`, `particles`, `realism`) are strictly **Blender-5.1-Python import-safe** (zero top-level `PIL`, `scipy`, `cv2`, `skimage`, `numba`, or `OpenEXR` imports) and enforce:
- **Zero `ShaderNodeAmbientOcclusion`** across every material (eliminating 8× ray explosion).
- **`emission_sampling = 'NONE'`** on every emissive material (eliminating 1B-emitter MIS sync hangs).
- **Real shutter-time slow-mo particle velocity** (`dt_real = 0.25 / fps`, preventing 5× slow-mo motion-blur smear).

| Module | Purpose |
|---|---|
| `btb_engine.choreo` | POV choreography primitives: `ss`, `mj`, `bump`, `sacc`, `leg`, `wob`, `unit`, `rotm`, `frame`, `arc`, `stretch`, `mat_to_quat`, `continuous_quats`, `slerp_rot`, `cam_matrix_from_fwd`, `body_basis`, `build_slowmo_clock`, `build_waddle_walk`, `build_turn_180`, `build_tracked_pluck`, `assert_zero_moonwalk`, `assert_loop_continuity` |
| `btb_engine.grasp` | Biomechanical cylindrical grasp & arm IK: `elbow_ik`, `scapula`, `solve_cylindrical_grasp`, `solve_bimanual_cylindrical_grasp`, `verify_grasp_3d` (3:4 & 9:16 off-screen arm stub + wrap arc + claw clearance checks) |
| `btb_engine.cycles_core` | Blender 5.1 Cycles guardrails: `NT`, `material`, `mesh`, `obj`, `upd_mesh`, `device` (OPTIX/CUDA/Metal/CPU), `apply_camera_profile`, `equisolid_k`, `project_equisolid`, `enforce_no_emission_sampling`, `audit_materials` |
| `btb_engine.materials` | Reusable Cycles shaders (zero AO, zero Emission MIS): `snow_bsdf`, `snow_mat`, `snow_crystal_mat`, `moss_rock_mat`, `water_stream_mat`, `wet_bark_mat`, `clay_mat`, `wireframe_mat` |
| `btb_engine.particles` | `AirborneCascade` (snow/petals/leaves/rain with hardcoded `dt_real = 0.25 / fps`) & `DynamicPrints` (`< 0.5ms/f` bounding-box terrain prints with `±38%` crumbly rim breakup) |
| `btb_engine.realism` | Hyper-Realism v0.2 primitives: `ShadowBody` (mandatory self-shadowing animal silhouette), `MicroEcology` (5-layer gate, `root_flare_collar`, Opus `carve_sun_gap`, ground-hugging litter), `CinematicLighting` (`macro_dof_profile`, backlit Nishita/Multiple-Scattering sky), `ClumpedFur` (2-layer undercoat + clumped guard hairs) |
| `btb_engine.lookdev_gate` | Photometric realism audit CLI (`audit`, `compare`) — DR, shadow dark-anchor, highlight/black-hole safety, focus-vs-background bokeh separation, and side-by-side `REAL REF` vs `CYCLES RENDER` boards |
| `btb_engine.audio_bus` | 48kHz stereo procedural ASMR foley synthesizer (`AudioBus`, `verify_audio_sync`) |
| `btb_engine.scaffold` | One-command new film scaffolder (`python3 -m btb_engine.scaffold`) |

## Quick Start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[media]"

# Scaffold a new 30s procedural POV film project in seconds:
.venv/bin/python -m btb_engine.scaffold \
  --slug otter-sakura \
  --topic 樱花水獭 \
  --animal otter \
  --season spring \
  --out-dir /tmp/test_otter_sakura
```

## Pre-Baked Blender 5.1 Cycles Docker Image

See [docker/Dockerfile](docker/Dockerfile) and [.github/workflows/build-blender-image.yml](.github/workflows/build-blender-image.yml) for building `ghcr.io/adamshen1007/btb-blender-cycles:5.1` (Blender 5.1.0 Linux x86_64 + `/opt/btb-venv` + Noto CJK + `btb-film-engine`, enabling `< 1s` RunPod cold-start fast-path).
