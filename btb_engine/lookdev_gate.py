"""Photometric Realism Audit & Reference-First Comparison Board Gate (`btb_engine.lookdev_gate`).

Pure NumPy + PIL (standalone CLI + library; NOT imported by Blender-loaded engine modules).

Usage:
  python3 -m btb_engine.lookdev_gate audit <img.png> [--mode macro_forest|wet_stream|snow_sunlit] [--json]
  python3 -m btb_engine.lookdev_gate compare --refs r1.png [r2.png ...] --renders c1.png [c2.png ...] --out board.png [--title "..."]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

MODE_TARGETS: Dict[str, Dict[str, float]] = {
    "macro_forest": {
        "min_dr": 6.5,
        "ideal_dr": 14.0,
        "min_dark_anchor_pct": 10.0,
        "ideal_dark_anchor_pct": 22.0,
        "max_dark_anchor_pct": 68.0,
        "max_clip_250_pct": 5.0,
        "max_black_hole_frac": 2.0e-5,  # 0.002% (< ~31 pixels on 1080x1440)
        "min_subject_detail": 0.015,
        "ideal_subject_detail": 0.026,
        "min_bokeh_sep": 1.12,
        "ideal_bokeh_sep": 1.60,
    },
    "wet_stream": {
        "min_dr": 5.5,
        "ideal_dr": 12.0,
        "min_dark_anchor_pct": 6.0,
        "ideal_dark_anchor_pct": 16.0,
        "max_dark_anchor_pct": 60.0,
        "max_clip_250_pct": 5.0,
        "max_black_hole_frac": 2.0e-5,
        "min_subject_detail": 0.014,
        "ideal_subject_detail": 0.024,
        "min_bokeh_sep": 1.08,
        "ideal_bokeh_sep": 1.50,
    },
    "snow_sunlit": {
        "min_dr": 4.2,
        "ideal_dr": 10.0,
        "min_dark_anchor_pct": 3.5,
        "ideal_dark_anchor_pct": 12.0,
        "max_dark_anchor_pct": 55.0,
        "max_clip_250_pct": 5.0,
        "max_black_hole_frac": 2.0e-5,
        "min_subject_detail": 0.014,
        "ideal_subject_detail": 0.024,
        "min_bokeh_sep": 1.05,
        "ideal_bokeh_sep": 1.45,
    },
}


def _detail_energy_map(luma: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy Sobel + Laplacian high-frequency micro-texture energy map."""
    p = np.pad(luma, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) * 0.25
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) * 0.25
    sobel = np.hypot(gx, gy)
    lap = np.abs(4.0 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])
    return 0.65 * sobel + 0.35 * lap


def audit_photorealism_frame(png_path: str, mode: str = "macro_forest") -> Dict[str, Any]:
    """Compute photometric realism metrics (DR, shadow depth, clip/black-hole, detail & bokeh separation)."""
    if mode not in MODE_TARGETS:
        raise ValueError(f"Unknown lookdev mode {mode!r}; valid: {sorted(MODE_TARGETS)}")
    tgt = MODE_TARGETS[mode]

    im = Image.open(png_path).convert("RGB")
    arr_u8 = np.asarray(im, dtype=np.uint8)
    h, w, _ = arr_u8.shape
    arr = arr_u8.astype(np.float64) / 255.0

    # Rec.709 luminance
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    p05 = float(np.percentile(luma, 5.0))
    p50 = float(np.percentile(luma, 50.0))
    p95 = float(np.percentile(luma, 95.0))
    dr_ratio = p95 / max(p05, 1e-4)

    dark_anchor_pct = float((luma < 0.12).mean() * 100.0)
    max_ch = arr_u8.max(axis=-1)
    clip_250_pct = float((max_ch >= 250).mean() * 100.0)
    black_hole_frac = float((max_ch == 0).mean())
    black_hole_pct = black_hole_frac * 100.0

    # High-frequency micro-texture energy in lower-mid hero focus band vs upper background band
    energy = _detail_energy_map(luma)
    y_sub0, y_sub1 = int(round(0.42 * h)), int(round(0.88 * h))
    x_sub0, x_sub1 = int(round(0.10 * w)), int(round(0.90 * w))
    y_bg0, y_bg1 = int(round(0.04 * h)), int(round(0.36 * h))

    sub_band = energy[max(0, y_sub0) : max(y_sub0 + 1, y_sub1), max(0, x_sub0) : max(x_sub0 + 1, x_sub1)]
    bg_band = energy[max(0, y_bg0) : max(y_bg0 + 1, y_bg1), :]

    subject_detail = float(np.mean(sub_band))
    background_detail = float(np.mean(bg_band))
    bokeh_sep = subject_detail / max(background_detail, 1e-6)

    # Score (0..100) + concrete actionable diagnostics
    diagnostics: List[str] = []

    # 1. Dynamic range contrast (25 pts): DR=1.0 -> 0 pts, min_dr -> 16 pts, ideal_dr -> 25 pts
    if dr_ratio >= tgt["ideal_dr"]:
        s_dr = 25.0
    elif dr_ratio >= tgt["min_dr"]:
        s_dr = 16.0 + 9.0 * (dr_ratio - tgt["min_dr"]) / max(tgt["ideal_dr"] - tgt["min_dr"], 1e-6)
    else:
        s_dr = max(0.0, 16.0 * max(0.0, dr_ratio - 1.0) / max(tgt["min_dr"] - 1.0, 1e-6))
        diagnostics.append(
            f"Low dynamic range (DR={dr_ratio:.1f}x < {tgt['min_dr']:.1f}x): deepen shadows or boost directional backlit key sun."
        )

    # 2. Shadow dark-anchor depth (20 pts) — flags flat over-bounced "studio tent" lighting
    if dark_anchor_pct < tgt["min_dark_anchor_pct"]:
        s_dark = max(0.0, 12.0 * dark_anchor_pct / max(tgt["min_dark_anchor_pct"], 1e-6))
        diagnostics.append(
            f"Flat over-bounced lighting (dark_anchor_pct={dark_anchor_pct:.1f}% < {tgt['min_dark_anchor_pct']:.1f}%): "
            "lower ambient sky/fill energy, add ShadowBody self-shadowing, and carve directional sun gaps."
        )
    elif dark_anchor_pct > tgt["max_dark_anchor_pct"]:
        over = (dark_anchor_pct - tgt["max_dark_anchor_pct"]) / max(100.0 - tgt["max_dark_anchor_pct"], 1.0)
        s_dark = max(6.0, 20.0 * (1.0 - 0.7 * over))
        diagnostics.append(
            f"Underexposed shadows (dark_anchor_pct={dark_anchor_pct:.1f}% > {tgt['max_dark_anchor_pct']:.1f}%): "
            "raise exposure or add soft directional sky bounce."
        )
    elif dark_anchor_pct >= tgt["ideal_dark_anchor_pct"]:
        s_dark = 20.0
    else:
        s_dark = 14.0 + 6.0 * (dark_anchor_pct - tgt["min_dark_anchor_pct"]) / max(
            tgt["ideal_dark_anchor_pct"] - tgt["min_dark_anchor_pct"], 1e-6
        )

    # 3. Highlight clip & zero-black-hole safety (20 pts)
    s_safe = 20.0
    if clip_250_pct >= tgt["max_clip_250_pct"]:
        s_safe -= min(12.0, 6.0 + 1.2 * (clip_250_pct - tgt["max_clip_250_pct"]))
        diagnostics.append(
            f"Highlight clipping ({clip_250_pct:.2f}% >= {tgt['max_clip_250_pct']:.1f}%): dial back exposure/sun or check AgX view transform."
        )
    if black_hole_frac >= tgt["max_black_hole_frac"]:
        s_safe -= 8.0
        diagnostics.append(
            f"Pure-zero black-hole pixels detected (frac={black_hole_frac:.2e} / {black_hole_pct:.4f}% >= {tgt['max_black_hole_frac']:.1e}): "
            "check for NaN shaders or inverted normals."
        )

    # 4. Subject micro-texture detail energy (20 pts)
    if subject_detail >= tgt["ideal_subject_detail"]:
        s_det = 20.0
    elif subject_detail >= tgt["min_subject_detail"]:
        s_det = 12.0 + 8.0 * (subject_detail - tgt["min_subject_detail"]) / max(
            tgt["ideal_subject_detail"] - tgt["min_subject_detail"], 1e-6
        )
    else:
        s_det = max(0.0, 12.0 * subject_detail / max(tgt["min_subject_detail"], 1e-6))
        diagnostics.append(
            f"Soft/plastic subject detail (energy={subject_detail:.4f} < {tgt['min_subject_detail']:.3f}): "
            "add multi-scale bump/grain, 2-layer clumped fur, and avoid OIDN over-blurring at low SPP."
        )

    # 5. Subject-vs-background shallow DOF bokeh separation (15 pts): <=1.0x -> 0 pts!
    if bokeh_sep >= tgt["ideal_bokeh_sep"]:
        s_bok = 15.0
    elif bokeh_sep >= tgt["min_bokeh_sep"]:
        s_bok = 9.0 + 6.0 * (bokeh_sep - tgt["min_bokeh_sep"]) / max(
            tgt["ideal_bokeh_sep"] - tgt["min_bokeh_sep"], 1e-6
        )
    else:
        s_bok = max(0.0, 9.0 * max(0.0, bokeh_sep - 1.0) / max(tgt["min_bokeh_sep"] - 1.0, 1e-6))
        diagnostics.append(
            f"Weak DOF bokeh separation (ratio={bokeh_sep:.2f}x < {tgt['min_bokeh_sep']:.2f}x): "
            "open aperture via macro_dof_profile (f/2.2-f/3.5) and lock focus tightly onto hero paws/prop."
        )

    realism_score = round(float(np.clip(s_dr + s_dark + s_safe + s_det + s_bok, 0.0, 100.0)), 1)
    if not diagnostics:
        diagnostics.append("PASS: Dynamic range, shadow anchors, highlight safety, micro-detail, and bokeh separation meet hyper-realism targets.")

    return {
        "image": png_path,
        "mode": mode,
        "width": int(w),
        "height": int(h),
        "p05_luma": round(p05, 4),
        "p50_luma": round(p50, 4),
        "p95_luma": round(p95, 4),
        "dynamic_range_ratio": round(dr_ratio, 2),
        "dark_anchor_pct": round(dark_anchor_pct, 2),
        "clip_250_pct": round(clip_250_pct, 3),
        "black_hole_frac": float(f"{black_hole_frac:.2e}"),
        "black_hole_pct": round(black_hole_pct, 6),
        "subject_detail_energy": round(subject_detail, 5),
        "background_detail_energy": round(background_detail, 5),
        "bokeh_separation_ratio": round(bokeh_sep, 3),
        "realism_score": realism_score,
        "diagnostics": diagnostics,
    }


def make_ref_vs_render_board(
    ref_paths: Sequence[str],
    render_paths: Sequence[str],
    out_png: str,
    title: str = "Reference vs Cycles Lookdev",
    mode: str = "macro_forest",
    tile_w: int = 540,
) -> Dict[str, Any]:
    """Build a crisp side-by-side `REAL REF` vs `CYCLES RENDER` comparison board with metric badges."""
    refs = list(ref_paths)
    rends = list(render_paths)
    if not refs or not rends:
        raise ValueError("Both ref_paths and render_paths must be non-empty")
    n_rows = max(len(refs), len(rends))
    while len(refs) < n_rows:
        refs.append(refs[-1])
    while len(rends) < n_rows:
        rends.append(rends[-1])

    pad = 20
    hdr_h = 64
    foot_h = 44
    tw = int(tile_w)

    pairs: List[Tuple[Image.Image, Dict[str, Any], Image.Image, Dict[str, Any], int]] = []
    total_row_h = 0
    for rp, cp in zip(refs, rends):
        im_r = Image.open(rp).convert("RGB")
        im_c = Image.open(cp).convert("RGB")
        th_r = max(2, int(round(tw * im_r.height / max(im_r.width, 1))))
        th_c = max(2, int(round(tw * im_c.height / max(im_c.width, 1))))
        row_h = max(th_r, th_c)
        # Preserve true native aspect ratio for BOTH ref & render (zero vertical/horizontal stretch!)
        im_r_rs = im_r.resize((tw, th_r), Image.Resampling.LANCZOS)
        im_c_rs = im_c.resize((tw, th_c), Image.Resampling.LANCZOS)
        m_r = audit_photorealism_frame(rp, mode=mode)
        m_c = audit_photorealism_frame(cp, mode=mode)
        pairs.append((im_r_rs, m_r, im_c_rs, m_c, row_h))
        total_row_h += row_h + foot_h + pad

    cw = 2 * tw + 3 * pad
    ch = hdr_h + pad + total_row_h
    board = Image.new("RGB", (cw, ch), (16, 20, 26))
    draw = ImageDraw.Draw(board)

    draw.rectangle([0, 0, cw, hdr_h], fill=(24, 30, 40))
    draw.text((pad, 22), f"{title}  |  mode={mode}  |  pairs={n_rows}", fill=(236, 242, 250))

    y_cur = hdr_h + pad
    row_summaries: List[Dict[str, Any]] = []
    for idx, (im_r, m_r, im_c, m_c, row_h) in enumerate(pairs):
        x_l = pad
        x_r = 2 * pad + tw
        # Dark-slate letterbox slots so mismatched aspect ratios (e.g. 16:9 ref vs 3:4/9:16 render) never distort!
        draw.rectangle([x_l, y_cur, x_l + tw - 1, y_cur + row_h - 1], fill=(12, 15, 20))
        draw.rectangle([x_r, y_cur, x_r + tw - 1, y_cur + row_h - 1], fill=(12, 15, 20))
        off_r = (row_h - im_r.height) // 2
        off_c = (row_h - im_c.height) // 2
        board.paste(im_r, (x_l, y_cur + off_r))
        board.paste(im_c, (x_r, y_cur + off_c))

        # Corner labels
        draw.rectangle([x_l + 8, y_cur + 8, x_l + 150, y_cur + 34], fill=(22, 68, 42))
        draw.text((x_l + 16, y_cur + 14), f"REAL REF #{idx + 1}", fill=(215, 255, 225))
        draw.rectangle([x_r + 8, y_cur + 8, x_r + 186, y_cur + 34], fill=(18, 56, 84))
        draw.text((x_r + 16, y_cur + 14), f"CYCLES RENDER #{idx + 1}", fill=(190, 240, 255))

        # Metric strips below each tile
        fy = y_cur + row_h + 6
        draw.rectangle([x_l, fy, x_l + tw, fy + foot_h - 8], fill=(24, 30, 38))
        draw.rectangle([x_r, fy, x_r + tw, fy + foot_h - 8], fill=(24, 30, 38))
        txt_r = (
            f"Score {m_r['realism_score']:.1f} | DR {m_r['dynamic_range_ratio']:.1f}x | "
            f"Dark<0.12 {m_r['dark_anchor_pct']:.1f}% | Clip {m_r['clip_250_pct']:.2f}% | Bokeh {m_r['bokeh_separation_ratio']:.2f}x"
        )
        txt_c = (
            f"Score {m_c['realism_score']:.1f} | DR {m_c['dynamic_range_ratio']:.1f}x | "
            f"Dark<0.12 {m_c['dark_anchor_pct']:.1f}% | Clip {m_c['clip_250_pct']:.2f}% | Bokeh {m_c['bokeh_separation_ratio']:.2f}x"
        )
        draw.text((x_l + 10, fy + 10), txt_r, fill=(210, 232, 218))
        draw.text((x_r + 10, fy + 10), txt_c, fill=(205, 230, 248))

        row_summaries.append({"ref": m_r, "render": m_c})
        y_cur += row_h + foot_h + pad

    parent = os.path.dirname(os.path.abspath(out_png))
    if parent:
        os.makedirs(parent, exist_ok=True)
    board.save(out_png)
    return {"out_png": out_png, "width": cw, "height": ch, "pairs": row_summaries}


# ------------------------------------------------------------------ Render-vs-Render Quantitative Diff
def _gaussian_blur_2d(img: np.ndarray, radius: int = 5, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= np.sum(k)
    h, w = img.shape
    p_x = np.pad(img, ((0, 0), (radius, radius)), mode="edge")
    out_x = np.zeros_like(img, dtype=np.float64)
    for i, kw in enumerate(k):
        out_x += kw * p_x[:, i : i + w]
    p_y = np.pad(out_x, ((radius, radius), (0, 0)), mode="edge")
    out_y = np.zeros_like(img, dtype=np.float64)
    for i, kw in enumerate(k):
        out_y += kw * p_y[i : i + h, :]
    return out_y


def _ssim_gaussian(luma_a: np.ndarray, luma_b: np.ndarray) -> float:
    mu_a = _gaussian_blur_2d(luma_a)
    mu_b = _gaussian_blur_2d(luma_b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(0.0, _gaussian_blur_2d(luma_a * luma_a) - mu_a2)
    sig_b2 = np.maximum(0.0, _gaussian_blur_2d(luma_b * luma_b) - mu_b2)
    sig_ab = _gaussian_blur_2d(luma_a * luma_b) - mu_ab
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Pure-NumPy approximate sRGB [0,1] -> CIE L*a*b* (D65) conversion."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    X = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    Y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    Z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)

    fx, fy, fz = _f(X), _f(Y), _f(Z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1)


def _heat_colormap(norm_01: np.ndarray) -> np.ndarray:
    """Pure-NumPy inferno-inspired heatmap RGB uint8 for amplified visual diff maps."""
    t = np.clip(norm_01, 0.0, 1.0)
    r = np.clip(1.65 * t - 0.10, 0.0, 1.0)
    g = np.clip(2.20 * (t - 0.32), 0.0, 1.0)
    b = np.clip(np.where(t < 0.45, 0.12 + 1.55 * t, 0.82 - 1.55 * (t - 0.45)) + 0.85 * np.maximum(0.0, t - 0.78), 0.0, 1.0)
    return np.round(np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _select_top_worst_tiles(
    abs_diff: np.ndarray,
    delta_e: np.ndarray,
    n_crops: int = 4,
) -> List[Dict[str, Any]]:
    """Select up to `n_crops` non-overlapping worst-error tiles ranked by mean Delta-E76."""
    h, w = delta_e.shape
    tile = max(32, min(128, min(h, w) // 5))
    stride = max(16, tile // 2)
    cands: List[Tuple[float, int, int, int, int, float, float]] = []
    for y0 in range(0, max(1, h - tile + 1), stride):
        y1 = min(h, y0 + tile)
        for x0 in range(0, max(1, w - tile + 1), stride):
            x1 = min(w, x0 + tile)
            de_mean = float(np.mean(delta_e[y0:y1, x0:x1]))
            sub_abs = abs_diff[y0:y1, x0:x1]
            mae_t = float(np.mean(sub_abs))
            max_t = float(np.max(sub_abs))
            cands.append((de_mean, x0, y0, x1 - x0, y1 - y0, mae_t, max_t))
    cands.sort(key=lambda item: (-item[0], -item[5]))

    selected: List[Dict[str, Any]] = []
    for de_m, x0, y0, tw, th, mae_t, max_t in cands:
        if len(selected) >= max(0, int(n_crops)):
            break
        # Reject overlapping tiles
        overlap = False
        for s in selected:
            sx, sy, sw, sh = s["bbox"]
            if not (x0 + tw <= sx or sx + sw <= x0 or y0 + th <= sy or sy + sh <= y0):
                overlap = True
                break
        if overlap:
            continue
        selected.append(
            {
                "rank": len(selected) + 1,
                "bbox": [int(x0), int(y0), int(tw), int(th)],
                "delta_e_mean": round(de_m, 3),
                "mae": round(mae_t, 5),
                "max_diff": round(max_t, 5),
            }
        )
    return selected


def compare_renders(
    before_png: str,
    after_png: str,
    out_dir: Optional[str] = None,
    n_crops: int = 4,
) -> Dict[str, Any]:
    """Pure-NumPy quantitative render diff: Gaussian SSIM, Lab Delta-E76, HP ratio, worst tiles & diff_board.png."""
    im_a = Image.open(before_png).convert("RGB")
    im_b = Image.open(after_png).convert("RGB")
    resized = False
    if im_b.size != im_a.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.LANCZOS)
        resized = True

    arr_a = np.asarray(im_a, dtype=np.float64) / 255.0
    arr_b = np.asarray(im_b, dtype=np.float64) / 255.0
    h, w, _ = arr_a.shape

    luma_a = 0.2126 * arr_a[..., 0] + 0.7152 * arr_a[..., 1] + 0.0722 * arr_a[..., 2]
    luma_b = 0.2126 * arr_b[..., 0] + 0.7152 * arr_b[..., 1] + 0.0722 * arr_b[..., 2]

    ssim_val = _ssim_gaussian(luma_a, luma_b)
    lab_a = _srgb_to_lab(arr_a)
    lab_b = _srgb_to_lab(arr_b)
    delta_e = np.linalg.norm(lab_b - lab_a, axis=-1)

    de_mean = float(np.mean(delta_e))
    de_p95 = float(np.percentile(delta_e, 95.0))
    de_max = float(np.max(delta_e))

    hp_a = float(np.mean(_detail_energy_map(luma_a)))
    hp_b = float(np.mean(_detail_energy_map(luma_b)))
    hp_ratio = hp_b / max(hp_a, 1e-6)

    abs_diff = np.abs(arr_b - arr_a)
    mae = float(np.mean(abs_diff))
    rmse = float(np.sqrt(np.mean((arr_b - arr_a) ** 2)))
    max_pix_diff = np.max(abs_diff, axis=-1)
    changed_mask = max_pix_diff > (2.0 / 255.0)
    changed_pct = float(np.mean(changed_mask) * 100.0)

    if np.any(changed_mask):
        ys, xs = np.nonzero(changed_mask)
        diff_bbox: Optional[List[int]] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    else:
        diff_bbox = None

    worst_tiles = _select_top_worst_tiles(abs_diff, delta_e, n_crops=n_crops)
    board_path: Optional[str] = None

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        board_path = os.path.join(out_dir, "diff_board.png")
        heat_rgb = _heat_colormap(np.clip(max_pix_diff * 8.0, 0.0, 1.0))
        im_heat = Image.fromarray(heat_rgb, mode="RGB")

        # Draw tile boxes onto heatmap copy
        heat_draw = ImageDraw.Draw(im_heat)
        for t_info in worst_tiles:
            bx, by, bw, bh = t_info["bbox"]
            heat_draw.rectangle([bx, by, bx + bw - 1, by + bh - 1], outline=(80, 255, 220), width=2)
            heat_draw.text((bx + 4, by + 4), f"#{t_info['rank']}", fill=(255, 255, 255))

        panel_w = 420
        panel_h = max(2, int(round(panel_w * h / max(w, 1))))
        pad = 16
        hdr_h = 58
        crop_row_h = 196 if worst_tiles else 0

        cw = 3 * panel_w + 4 * pad
        ch = hdr_h + pad + panel_h + (pad + crop_row_h if crop_row_h else 0) + pad
        board = Image.new("RGB", (cw, ch), (15, 19, 25))
        draw = ImageDraw.Draw(board)
        draw.rectangle([0, 0, cw, hdr_h], fill=(24, 30, 40))
        draw.text(
            (pad, 12),
            f"RENDER DIFF  |  SSIM={ssim_val:.4f}  |  dE76 mean={de_mean:.2f} p95={de_p95:.2f} max={de_max:.1f}  |  HP_ratio={hp_ratio:.3f}",
            fill=(235, 242, 250),
        )
        draw.text(
            (pad, 34),
            f"MAE={mae:.5f}  |  RMSE={rmse:.5f}  |  changed(>2/255)={changed_pct:.2f}%  |  bbox={diff_bbox}",
            fill=(170, 200, 225),
        )

        panels = [
            ("BEFORE", im_a.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (25, 65, 45)),
            ("AFTER", im_b.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (22, 54, 86)),
            ("AMPLIFIED DIFF 8x", im_heat.resize((panel_w, panel_h), Image.Resampling.LANCZOS), (95, 36, 36)),
        ]
        y_top = hdr_h + pad
        for idx, (lbl, pim, bg_c) in enumerate(panels):
            px = pad + idx * (panel_w + pad)
            board.paste(pim, (px, y_top))
            draw.rectangle([px + 6, y_top + 6, px + 165, y_top + 30], fill=bg_c)
            draw.text((px + 14, y_top + 11), lbl, fill=(240, 248, 255))

        if worst_tiles:
            y_crop = y_top + panel_h + pad
            n_show = len(worst_tiles)
            slot_w = (cw - (n_show + 1) * pad) // max(n_show, 1)
            sub_w = max(16, (slot_w - 8) // 2)
            sub_h = max(16, crop_row_h - 32)
            for idx, t_info in enumerate(worst_tiles):
                bx, by, bw, bh = t_info["bbox"]
                sx = pad + idx * (slot_w + pad)
                draw.rectangle([sx, y_crop, sx + slot_w, y_crop + crop_row_h], fill=(22, 27, 35))
                draw.text(
                    (sx + 8, y_crop + 6),
                    f"#{t_info['rank']} dE={t_info['delta_e_mean']:.1f} (Before | After)",
                    fill=(140, 240, 220),
                )
                ca = im_a.crop((bx, by, bx + bw, by + bh)).resize((sub_w, sub_h), Image.Resampling.NEAREST)
                cb = im_b.crop((bx, by, bx + bw, by + bh)).resize((sub_w, sub_h), Image.Resampling.NEAREST)
                board.paste(ca, (sx + 2, y_crop + 26))
                board.paste(cb, (sx + sub_w + 6, y_crop + 26))

        board.save(board_path)

    return {
        "before": before_png,
        "after": after_png,
        "width": int(w),
        "height": int(h),
        "resized_to_match": resized,
        "ssim": round(ssim_val, 6),
        "delta_e76_mean": round(de_mean, 4),
        "delta_e76_p95": round(de_p95, 4),
        "delta_e76_max": round(de_max, 4),
        "hp_ratio": round(hp_ratio, 4),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "changed_pct": round(changed_pct, 3),
        "diff_bbox": diff_bbox,
        "worst_tiles": worst_tiles,
        "diff_board_png": board_path,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BTB Photometric Realism Audit & Reference-First Comparison Gate")
    sub = ap.add_subparsers(dest="command", required=True)

    p_aud = sub.add_parser("audit", help="Audit a rendered or reference PNG for photorealism metrics")
    p_aud.add_argument("image", help="Path to PNG/JPG image")
    p_aud.add_argument("--mode", choices=tuple(MODE_TARGETS.keys()), default="macro_forest")
    p_aud.add_argument("--json", action="store_true", help="Output structured JSON")

    p_cmp = sub.add_parser("compare", help="Generate side-by-side REAL REF vs CYCLES RENDER comparison board")
    p_cmp.add_argument("--refs", nargs="+", required=True, help="One or more reference photo paths")
    p_cmp.add_argument("--renders", nargs="+", required=True, help="One or more Cycles render PNG paths")
    p_cmp.add_argument("--out", required=True, help="Output PNG board path")
    p_cmp.add_argument("--title", default="Reference vs Cycles Lookdev")
    p_cmp.add_argument("--mode", choices=tuple(MODE_TARGETS.keys()), default="macro_forest")
    p_cmp.add_argument("--json", action="store_true", help="Output structured JSON summary")

    p_diff = sub.add_parser("diff", help="Quantitative before-vs-after render diff (SSIM, Lab dE76, HP ratio, diff_board.png)")
    p_diff.add_argument("before", help="Before (reference) PNG path")
    p_diff.add_argument("after", help="After (candidate) PNG path")
    p_diff.add_argument("--out-dir", default=None, help="Directory to write diff_board.png")
    p_diff.add_argument("--crops", type=int, default=4, help="Number of top non-overlapping worst tiles (default: 4)")
    p_diff.add_argument("--json", action="store_true", help="Output structured JSON")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "audit":
        res = audit_photorealism_frame(args.image, mode=args.mode)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"[lookdev_gate] {os.path.basename(args.image)} ({args.mode}) | "
                f"score={res['realism_score']}/100 | p05/p50/p95={res['p05_luma']}/{res['p50_luma']}/{res['p95_luma']} | "
                f"DR={res['dynamic_range_ratio']}x | dark<0.12={res['dark_anchor_pct']}% | "
                f"clip250={res['clip_250_pct']}% | black_hole={res['black_hole_pct']}% | "
                f"detail(sub/bg)={res['subject_detail_energy']:.4f}/{res['background_detail_energy']:.4f} "
                f"(bokeh={res['bokeh_separation_ratio']}x)"
            )
            for d in res["diagnostics"]:
                print(f"  - {d}")
        return 0

    if args.command == "compare":
        res = make_ref_vs_render_board(
            ref_paths=args.refs,
            render_paths=args.renders,
            out_png=args.out,
            title=args.title,
            mode=args.mode,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"[lookdev_gate] Wrote comparison board {res['out_png']} ({res['width']}x{res['height']})")
        return 0

    if args.command == "diff":
        res = compare_renders(
            before_png=args.before,
            after_png=args.after,
            out_dir=args.out_dir,
            n_crops=args.crops,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"[lookdev_gate diff] SSIM={res['ssim']:.4f} | dE76(mean/p95/max)="
                f"{res['delta_e76_mean']:.2f}/{res['delta_e76_p95']:.2f}/{res['delta_e76_max']:.1f} | "
                f"hp_ratio={res['hp_ratio']:.3f} | mae={res['mae']:.5f} | rmse={res['rmse']:.5f} | "
                f"changed={res['changed_pct']:.2f}% | board={res['diff_board_png']}"
            )
        return 0

    ap.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
