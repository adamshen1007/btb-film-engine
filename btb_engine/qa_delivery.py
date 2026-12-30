"""Standalone Delivery QA Gate: Loop Seam, Temporal Flicker, & BS.1770-4 Audio Mastering Auditor.

Uses ONLY Python stdlib + NumPy + PIL (ZERO scipy/skimage/cv2 dependencies).

CLI:
  python3 -m btb_engine.qa_delivery seam <first.png> <second.png> <last.png> [--json]
  python3 -m btb_engine.qa_delivery flicker <f1.png> <f2.png> <f3.png> ... [--cuts 10,25] [--pop-z 4.5] [--json]
  python3 -m btb_engine.qa_delivery audio <master.wav> [--no-loop] [--seam-wave seam.png] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import wave
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw


# ------------------------------------------------------------------ Shared Pure-NumPy Image Helpers
def _load_rgb_f64(path: str) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float64) / 255.0


def _rgb_to_luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _gaussian_kernel_1d(radius: int = 5, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / np.sum(k)


def _gaussian_blur_2d(img: np.ndarray, radius: int = 5, sigma: float = 1.5) -> np.ndarray:
    k = _gaussian_kernel_1d(radius, sigma)
    pad = radius
    # Horizontal pass
    p_x = np.pad(img, ((0, 0), (pad, pad)), mode="edge")
    out_x = np.zeros_like(img, dtype=np.float64)
    w = img.shape[1]
    for i, kw in enumerate(k):
        out_x += kw * p_x[:, i : i + w]
    # Vertical pass
    p_y = np.pad(out_x, ((pad, pad), (0, 0)), mode="edge")
    out_y = np.zeros_like(img, dtype=np.float64)
    h = img.shape[0]
    for i, kw in enumerate(k):
        out_y += kw * p_y[i : i + h, :]
    return out_y


def _ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy Gaussian-windowed Rec.709 SSIM (11-tap sigma=1.5)."""
    mu_a = _gaussian_blur_2d(a)
    mu_b = _gaussian_blur_2d(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(0.0, _gaussian_blur_2d(a * a) - mu_a2)
    sig_b2 = np.maximum(0.0, _gaussian_blur_2d(b * b) - mu_b2)
    sig_ab = _gaussian_blur_2d(a * b) - mu_ab
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


# ------------------------------------------------------------------ 1. Visual Loop Seam Audit
def audit_loop_seam(
    first_png: str,
    second_png: str,
    last_png: str,
    max_step_ratio: float = 2.5,
    min_seam_ssim: float = 0.85,
) -> Dict[str, Any]:
    """Compare cyclic loop wrap `(last -> first)` against natural single-frame motion `(first -> second)`."""
    im0 = _load_rgb_f64(first_png)
    im1 = _load_rgb_f64(second_png)
    im_last = _load_rgb_f64(last_png)
    if im0.shape != im1.shape or im0.shape != im_last.shape:
        raise ValueError(f"Frame dimensions must match: {im0.shape}, {im1.shape}, {im_last.shape}")

    seam_mae = float(np.mean(np.abs(im0 - im_last)))
    natural_mae = float(np.mean(np.abs(im1 - im0)))
    step_ratio = seam_mae / max(natural_mae, 1e-4)
    seam_ssim = _ssim_luma(_rgb_to_luma(im0), _rgb_to_luma(im_last))

    # Passes if pixels are practically identical OR wrap step matches natural motion cadence smoothly
    passed = bool((seam_mae <= 0.015 and seam_ssim >= 0.94) or (step_ratio <= float(max_step_ratio) and seam_ssim >= float(min_seam_ssim)))
    issues: List[str] = []
    if not passed:
        if seam_ssim < float(min_seam_ssim):
            issues.append(f"Loop seam SSIM {seam_ssim:.4f} < {float(min_seam_ssim):.2f}")
        if step_ratio > float(max_step_ratio) and seam_mae > 0.015:
            issues.append(f"Loop wrap step_ratio {step_ratio:.2f}x > {float(max_step_ratio):.2f}x (seam_mae={seam_mae:.4f} vs natural={natural_mae:.4f})")

    return {
        "passed": passed,
        "first_png": first_png,
        "second_png": second_png,
        "last_png": last_png,
        "seam_mae": round(seam_mae, 6),
        "natural_mae": round(natural_mae, 6),
        "step_ratio": round(step_ratio, 3),
        "seam_ssim": round(seam_ssim, 5),
        "issues": issues,
    }


# ------------------------------------------------------------------ 2. Temporal Flicker & Pop Audit
def _tile_8x8_means(luma: np.ndarray) -> np.ndarray:
    h, w = luma.shape
    ys = np.linspace(0, h, 9, dtype=np.int32)
    xs = np.linspace(0, w, 9, dtype=np.int32)
    grid = np.empty((8, 8), dtype=np.float64)
    for r in range(8):
        for c in range(8):
            grid[r, c] = float(np.mean(luma[ys[r] : max(ys[r] + 1, ys[r + 1]), xs[c] : max(xs[c] + 1, xs[c + 1])]))
    return grid


def audit_flicker_sequence(
    frame_paths: Sequence[str],
    cuts: Optional[Iterable[int]] = None,
    pop_z_thresh: float = 4.5,
) -> Dict[str, Any]:
    """Detect consecutive-frame luma/chroma pops and local 8x8 tile flicker spikes while honoring declared `cuts`."""
    paths = list(frame_paths)
    n = len(paths)
    if n < 3:
        raise ValueError(f"audit_flicker_sequence requires at least 3 frames, got {n}")
    cut_set = {int(c) for c in (cuts or ())}

    mean_luma = np.empty(n, dtype=np.float64)
    mean_chroma = np.empty((n, 2), dtype=np.float64)
    tiles = np.empty((n, 8, 8), dtype=np.float64)

    for i, fp in enumerate(paths):
        rgb = _load_rgb_f64(fp)
        lum = _rgb_to_luma(rgb)
        mean_luma[i] = float(np.mean(lum))
        mean_chroma[i, 0] = float(np.mean(rgb[..., 0] - rgb[..., 1]))
        mean_chroma[i, 1] = float(np.mean(rgb[..., 2] - rgb[..., 1]))
        tiles[i] = _tile_8x8_means(lum)

    d_luma = np.abs(np.diff(mean_luma))
    d_chroma = np.hypot(np.diff(mean_chroma[:, 0]), np.diff(mean_chroma[:, 1]))
    d_tiles = np.abs(np.diff(tiles, axis=0))  # (n-1, 8, 8)
    d_tile_max = np.max(d_tiles.reshape(n - 1, 64), axis=1)

    # Compute robust statistics strictly over NON-CUT transitions
    non_cut_idx = [i for i in range(n - 1) if (i not in cut_set and (i + 1) not in cut_set)]
    if len(non_cut_idx) < 2:
        non_cut_idx = list(range(n - 1))

    def _robust_z(arr: np.ndarray, abs_floor: float) -> Tuple[np.ndarray, float, float]:
        sub = arr[non_cut_idx]
        med = float(np.median(sub))
        mad = float(np.median(np.abs(sub - med)))
        scale = max(1.4826 * mad, abs_floor)
        z = np.maximum(0.0, arr - med) / scale
        return z, med, scale

    z_luma, _, _ = _robust_z(d_luma, abs_floor=0.004)
    z_chroma, _, _ = _robust_z(d_chroma, abs_floor=0.004)
    z_tile, _, _ = _robust_z(d_tile_max, abs_floor=0.008)

    luma_pops: List[Dict[str, Any]] = []
    chroma_pops: List[Dict[str, Any]] = []
    tile_spikes: List[Dict[str, Any]] = []
    max_z = 0.0

    for i in range(n - 1):
        if i in cut_set or (i + 1) in cut_set:
            continue
        zl, zc, zt = float(z_luma[i]), float(z_chroma[i]), float(z_tile[i])
        max_z = max(max_z, zl, zc, zt)
        if zl >= float(pop_z_thresh) and float(d_luma[i]) >= 0.015:
            luma_pops.append({"transition": [i, i + 1], "delta": round(float(d_luma[i]), 5), "z": round(zl, 2)})
        if zc >= float(pop_z_thresh) and float(d_chroma[i]) >= 0.015:
            chroma_pops.append({"transition": [i, i + 1], "delta": round(float(d_chroma[i]), 5), "z": round(zc, 2)})
        if zt >= float(pop_z_thresh) and float(d_tile_max[i]) >= 0.030:
            flat_tile = int(np.argmax(d_tiles[i].ravel()))
            tr, tc = divmod(flat_tile, 8)
            tile_spikes.append(
                {"transition": [i, i + 1], "tile": [tr, tc], "delta": round(float(d_tile_max[i]), 5), "z": round(zt, 2)}
            )

    passed = (len(luma_pops) == 0) and (len(chroma_pops) == 0) and (len(tile_spikes) == 0)
    return {
        "passed": passed,
        "frame_count": n,
        "cuts": sorted(cut_set),
        "pop_z_thresh": float(pop_z_thresh),
        "max_z": round(max_z, 2),
        "luma_pops": luma_pops,
        "chroma_pops": chroma_pops,
        "tile_spikes": tile_spikes,
    }


# ------------------------------------------------------------------ 3. BS.1770-4 Audio Mastering Audit
def _k_weighting_response(freqs: np.ndarray, sr: int) -> np.ndarray:
    """Exact ITU-R BS.1770-4 two-stage K-weighting magnitude transfer function evaluated in FFT domain."""
    # Analog prototypes per ITU-R BS.1770-4 (Stage 1: pre-filter high shelf; Stage 2: RLB high-pass)
    # Bilinear transform at actual sample rate `sr` gives exact digital filter coefficients (zero scipy!)
    fs = float(sr)
    w = 2.0 * math.pi * freqs / fs
    z_inv = np.exp(-1j * w)
    z_inv2 = z_inv * z_inv

    # Stage 1: High-shelf (+3.999843853973347 dB, Q=0.7071752369554196, f0=1681.974450955533 Hz)
    db = 3.999843853973347
    f0_1 = 1681.974450955533
    q_1 = 0.7071752369554196
    k1 = math.tan(math.pi * f0_1 / fs)
    vh = 10.0 ** (db / 20.0)
    vb = vh ** 0.4996667741545416
    a0_1 = 1.0 + k1 / q_1 + k1 * k1
    b0_1 = (vh + vb * k1 / q_1 + k1 * k1) / a0_1
    b1_1 = 2.0 * (k1 * k1 - vh) / a0_1
    b2_1 = (vh - vb * k1 / q_1 + k1 * k1) / a0_1
    a1_1 = 2.0 * (k1 * k1 - 1.0) / a0_1
    a2_1 = (1.0 - k1 / q_1 + k1 * k1) / a0_1
    h1 = (b0_1 + b1_1 * z_inv + b2_1 * z_inv2) / (1.0 + a1_1 * z_inv + a2_1 * z_inv2)

    # Stage 2: RLB High-pass (f0=38.13547087602444 Hz, Q=0.5003270373238773)
    f0_2 = 38.13547087602444
    q_2 = 0.5003270373238773
    k2 = math.tan(math.pi * f0_2 / fs)
    a0_2 = 1.0 + k2 / q_2 + k2 * k2
    b0_2 = 1.0 / a0_2
    b1_2 = -2.0 / a0_2
    b2_2 = 1.0 / a0_2
    a1_2 = 2.0 * (k2 * k2 - 1.0) / a0_2
    a2_2 = (1.0 - k2 / q_2 + k2 * k2) / a0_2
    h2 = (b0_2 + b1_2 * z_inv + b2_2 * z_inv2) / (1.0 + a1_2 * z_inv + a2_2 * z_inv2)
    return h1 * h2


def _integrated_lufs(data: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770-4 gated integrated loudness (LUFS) purely in NumPy."""
    n_samples, n_ch = data.shape
    if n_samples == 0:
        return -120.0
    freqs = np.fft.rfftfreq(n_samples, 1.0 / float(sr))
    h_k = _k_weighting_response(freqs, sr)
    k_sig = np.empty_like(data, dtype=np.float64)
    for ch in range(n_ch):
        k_sig[:, ch] = np.fft.irfft(np.fft.rfft(data[:, ch]) * h_k, n_samples)

    block = max(1, int(round(0.400 * sr)))
    hop = max(1, int(round(0.100 * sr)))
    if n_samples < block:
        mean_sq = float(np.sum(np.mean(k_sig * k_sig, axis=0)))
        return -0.691 + 10.0 * math.log10(max(mean_sq, 1e-12))

    # Fast sliding block mean-square via cumsum
    ch_sq = np.sum(k_sig * k_sig, axis=1)  # G_i = 1.0 for L/R stereo channels
    cs = np.concatenate([[0.0], np.cumsum(ch_sq, dtype=np.float64)])
    starts = np.arange(0, n_samples - block + 1, hop)
    z_blocks = (cs[starts + block] - cs[starts]) / float(block)
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z_blocks, 1e-12))

    # Stage 1: absolute gate at -70 LUFS
    above_abs = z_blocks[l_blocks > -70.0]
    if len(above_abs) == 0:
        return -120.0
    ungated = -0.691 + 10.0 * math.log10(max(float(np.mean(above_abs)), 1e-12))
    # Stage 2: relative gate at ungated - 10 LU
    above_rel = z_blocks[l_blocks > (ungated - 10.0)]
    if len(above_rel) == 0:
        return ungated
    return float(-0.691 + 10.0 * math.log10(max(float(np.mean(above_rel)), 1e-12)))


def _render_seam_waveform_png(data: np.ndarray, sr: int, out_png: str, seam_jump: float, loop: bool) -> None:
    """Render a crisp 1024x256 zoomed +/-20ms loop-seam waveform diagnostic PNG."""
    W, H = 1024, 256
    img = Image.new("RGB", (W, H), (14, 18, 24))
    draw = ImageDraw.Draw(img)

    n_win = max(16, min(len(data), int(round(0.020 * sr))))
    mono = np.mean(data, axis=1)
    tail = mono[-n_win:]
    head = mono[:n_win]
    combined = np.concatenate([tail, head])
    peak = max(float(np.max(np.abs(combined))), 0.05)

    mid_y = H // 2
    draw.line([(0, mid_y), (W, mid_y)], fill=(45, 56, 72), width=1)
    draw.line([(W // 2, 28), (W // 2, H - 16)], fill=(250, 95, 95), width=2)

    xs = np.linspace(0, W - 1, len(combined))
    ys = mid_y - (combined / peak) * (H * 0.36)
    half = len(tail)
    pts_l = [(float(xs[i]), float(ys[i])) for i in range(half)]
    pts_r = [(float(xs[i]), float(ys[i])) for i in range(half - 1, len(combined))]
    if len(pts_l) >= 2:
        draw.line(pts_l, fill=(80, 210, 245), width=2)
    if len(pts_r) >= 2:
        draw.line(pts_r, fill=(250, 195, 85), width=2)

    draw.rectangle([0, 0, W, 26], fill=(22, 28, 38))
    mode_lbl = "LOOP SEAM (+/-20ms)" if loop else "START/END EDGES (+/-20ms)"
    draw.text((12, 7), f"{mode_lbl}  |  sr={sr}Hz  |  seam_jump={seam_jump:.5f}  |  tail(cyan) -> head(amber)", fill=(232, 240, 250))

    parent = os.path.dirname(os.path.abspath(out_png))
    if parent:
        os.makedirs(parent, exist_ok=True)
    img.save(out_png)


def audit_audio_master(
    wav_path: str,
    loop: bool = True,
    target_lufs_range: Tuple[float, float] = (-28.0, -12.0),
    max_peak_dbfs: float = -1.0,
    seam_wave_out: Optional[str] = None,
) -> Dict[str, Any]:
    """Full BS.1770-4 K-weighted LUFS, peak/clipping, DC offset, stereo correlation, click & loop-seam audit."""
    with wave.open(wav_path, "rb") as wf:
        sr = int(wf.getframerate())
        nch = int(wf.getnchannels())
        sw = int(wf.getsampwidth())
        nframes = int(wf.getnframes())
        raw = wf.readframes(nframes)

    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    data = data.reshape(-1, nch)

    finite_ok = bool(np.all(np.isfinite(data)))
    peak_lin = float(np.max(np.abs(data))) if len(data) else 0.0
    peak_dbfs = float(20.0 * math.log10(max(peak_lin, 1e-12)))
    clipped_samples = int(np.sum(np.abs(data) >= (32767.0 / 32768.0 - 1e-6)))
    dc_offsets = [round(float(np.mean(data[:, ch])), 6) for ch in range(nch)]

    if nch >= 2:
        l_c = data[:, 0] - np.mean(data[:, 0])
        r_c = data[:, 1] - np.mean(data[:, 1])
        denom = float(np.sqrt(np.sum(l_c * l_c) * np.sum(r_c * r_c)))
        stereo_corr = float(np.sum(l_c * r_c) / denom) if denom > 1e-12 else 1.0
    else:
        stereo_corr = 1.0

    lufs = _integrated_lufs(data, sr)

    # Isolated sample click/pop spike detection using 2nd-order finite difference vs guard-banded local RMS
    mono = np.mean(data, axis=1)
    click_times_ms: List[float] = []
    if len(mono) > 64:
        d2 = np.abs(mono[2:] - 2.0 * mono[1:-1] + mono[:-2])
        win = max(64, int(round(0.020 * sr)))
        cs = np.concatenate([[0.0], np.cumsum(d2 * d2, dtype=np.float64)])
        half = win // 2
        guard = 4  # Exclude +/-4 sample guard band so 1-2 sample digital clicks never self-pollute loc_rms!
        idx = np.arange(len(d2))
        lo = np.maximum(0, idx - half)
        hi = np.minimum(len(d2), idx + half)
        g_lo = np.maximum(lo, idx - guard)
        g_hi = np.minimum(hi, idx + guard + 1)
        bg_sum = (cs[g_lo] - cs[lo]) + (cs[hi] - cs[g_hi])
        bg_cnt = np.maximum((g_lo - lo) + (hi - g_hi), 1)
        loc_rms = np.sqrt(np.maximum(0.0, bg_sum / bg_cnt))
        # Detect sharp isolated digital clicks (> 18x guard-banded local 2nd-diff RMS AND > 0.15 amplitude!)
        spike_mask = d2 > np.maximum(18.0 * loc_rms, 0.15)
        spike_idx = np.nonzero(spike_mask)[0]
        min_gap = max(1, int(round(0.010 * sr)))
        last_i = -min_gap * 2
        for si in spike_idx:
            if int(si) - last_i >= min_gap:
                click_times_ms.append(round((int(si) + 1) * 1000.0 / float(sr), 2))
                last_i = int(si)

    # Loop-seam or start/end hot-edge check
    start_edge = float(np.max(np.abs(data[0]))) if len(data) else 0.0
    end_edge = float(np.max(np.abs(data[-1]))) if len(data) else 0.0
    seam_jump = float(np.max(np.abs(data[0] - data[-1]))) if len(data) >= 2 else 0.0
    if loop:
        seam_ok = seam_jump <= 0.05
    else:
        seam_ok = (start_edge <= 0.05) and (end_edge <= 0.05)

    if seam_wave_out:
        _render_seam_waveform_png(data, sr, seam_wave_out, seam_jump=seam_jump, loop=loop)

    issues: List[str] = []
    if not finite_ok:
        issues.append("Audio contains NaN/Inf samples")
    if peak_dbfs > float(max_peak_dbfs):
        issues.append(f"Peak {peak_dbfs:.2f} dBFS > max {float(max_peak_dbfs):.2f} dBFS")
    if clipped_samples > 0:
        issues.append(f"Detected {clipped_samples} clipped full-scale samples")
    if max(abs(d) for d in dc_offsets) > 0.01:
        issues.append(f"Excessive DC offset: {dc_offsets}")
    lo_lufs, hi_lufs = float(target_lufs_range[0]), float(target_lufs_range[1])
    if not (lo_lufs <= lufs <= hi_lufs):
        issues.append(f"Integrated loudness {lufs:.2f} LUFS outside target [{lo_lufs:.1f}, {hi_lufs:.1f}]")
    if stereo_corr < -0.25:
        issues.append(f"Severe stereo phase inversion (correlation={stereo_corr:.3f})")
    if len(click_times_ms) > 0:
        issues.append(f"Detected {len(click_times_ms)} click/pop transient spikes (first at {click_times_ms[0]}ms)")
    if not seam_ok:
        if loop:
            issues.append(f"Cyclic loop seam discontinuity {seam_jump:.4f} > 0.05")
        else:
            issues.append(f"Hot start/end edge (start={start_edge:.4f}, end={end_edge:.4f} > 0.05)")

    return {
        "passed": len(issues) == 0,
        "wav_path": wav_path,
        "sample_rate": sr,
        "channels": nch,
        "duration_sec": round(nframes / max(float(sr), 1.0), 4),
        "integrated_lufs": round(lufs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "clipped_samples": clipped_samples,
        "dc_offset_per_ch": dc_offsets,
        "stereo_correlation": round(stereo_corr, 4),
        "click_count": len(click_times_ms),
        "click_times_ms": click_times_ms[:20],
        "loop": bool(loop),
        "loop_seam_jump": round(seam_jump, 5),
        "start_edge_amp": round(start_edge, 5),
        "end_edge_amp": round(end_edge, 5),
        "seam_wave_out": seam_wave_out,
        "issues": issues,
    }


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="BTB Delivery QA Gate (seam, flicker, BS.1770-4 audio)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_seam = sub.add_parser("seam", help="Audit visual loop seam (last -> first vs first -> second)")
    p_seam.add_argument("first_png")
    p_seam.add_argument("second_png")
    p_seam.add_argument("last_png")
    p_seam.add_argument("--json", action="store_true")

    p_flk = sub.add_parser("flicker", help="Audit temporal luma/chroma pops & 8x8 tile flicker across a sequence")
    p_flk.add_argument("frames", nargs="+")
    p_flk.add_argument("--cuts", default="", help="Comma-separated declared cut transition indices")
    p_flk.add_argument("--pop-z", type=float, default=4.5)
    p_flk.add_argument("--json", action="store_true")

    p_aud = sub.add_parser("audio", help="Audit BS.1770-4 LUFS, peaks, DC, correlation, clicks & loop seam")
    p_aud.add_argument("wav_path")
    p_aud.add_argument("--no-loop", action="store_true")
    p_aud.add_argument("--min-lufs", type=float, default=-28.0)
    p_aud.add_argument("--max-lufs", type=float, default=-12.0)
    p_aud.add_argument("--max-peak", type=float, default=-1.0)
    p_aud.add_argument("--seam-wave", default=None, help="Optional 1024x256 +/-20ms seam waveform PNG output path")
    p_aud.add_argument("--json", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.command == "seam":
        res = audit_loop_seam(args.first_png, args.second_png, args.last_png)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else f"[qa_delivery seam] {'PASS' if res['passed'] else 'FAIL'} | step_ratio={res['step_ratio']}x | mae={res['seam_mae']} | ssim={res['seam_ssim']}")
        return 0 if res["passed"] else 1

    if args.command == "flicker":
        cuts = [int(c.strip()) for c in args.cuts.split(",") if c.strip()] if args.cuts else []
        res = audit_flicker_sequence(args.frames, cuts=cuts, pop_z_thresh=args.pop_z)
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else f"[qa_delivery flicker] {'PASS' if res['passed'] else 'FAIL'} | frames={res['frame_count']} | max_z={res['max_z']} | luma_pops={len(res['luma_pops'])} chroma_pops={len(res['chroma_pops'])} tile_spikes={len(res['tile_spikes'])}")
        return 0 if res["passed"] else 1

    if args.command == "audio":
        res = audit_audio_master(
            args.wav_path,
            loop=not args.no_loop,
            target_lufs_range=(args.min_lufs, args.max_lufs),
            max_peak_dbfs=args.max_peak,
            seam_wave_out=args.seam_wave,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False) if args.json else f"[qa_delivery audio] {'PASS' if res['passed'] else 'FAIL'} | LUFS={res['integrated_lufs']} | peak={res['peak_dbfs']}dBFS | clicks={res['click_count']} | seam_jump={res['loop_seam_jump']}")
        return 0 if res["passed"] else 1

    ap.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
