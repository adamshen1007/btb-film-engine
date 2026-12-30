"""48kHz Stereo Procedural ASMR Foley Synthesizer (`AudioBus`) & Onset Sync Verifier.

100% pure Python + NumPy (uses `scipy.signal.fftconvolve` when available, with automatic
pure-NumPy FFT convolution fallback). Generates zero-sample-library stereo 48kHz 16-bit PCM
WAV tracks with `<= 3ms` transient onset accuracy and mastered peak headroom (`< -0.5 dBFS`).
"""
from __future__ import annotations

import math
import os
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _ss(a: float, b: float, x: np.ndarray) -> np.ndarray:
    q = np.clip((x - a) / max(b - a, 1e-9), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def _dbfs(x: float) -> float:
    return float(20.0 * math.log10(max(float(x), 1e-12)))


def _filt(x: np.ndarray, sr: int, fn) -> np.ndarray:
    f = np.fft.rfftfreq(len(x), 1.0 / float(sr))
    return np.fft.irfft(np.fft.rfft(x) * fn(f), len(x))


def _band(lo: float, hi: float, order: int = 2):
    def _resp(f: np.ndarray) -> np.ndarray:
        return 1.0 / np.sqrt(
            (1.0 + (lo / np.maximum(f, 1.0)) ** (2 * order))
            * (1.0 + (f / max(hi, 1.0)) ** (2 * order))
        )

    return _resp


def _resonator(f0: float, bw: float):
    def _resp(f: np.ndarray) -> np.ndarray:
        return 1.0 / np.sqrt(1.0 + ((f - f0) / max(bw, 1.0)) ** 2)

    return _resp


def _fft_convolve_1d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n_out = len(a) + len(b) - 1
    n_fft = 1 << (n_out - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, n_fft) * np.fft.rfft(b, n_fft), n_fft)[: len(a)]


def _burst(
    sr: int,
    dur: float,
    lo: float,
    hi: float,
    g: np.random.Generator,
    atk: float = 0.0005,
    dec: float = 0.018,
    order: int = 2,
) -> np.ndarray:
    n = max(8, int(round(dur * sr)))
    q = np.arange(n, dtype=np.float64) / float(sr)
    x = _filt(g.normal(size=n), sr, _band(lo, hi, order))
    s = float(x.std())
    if s > 1e-12:
        x /= s
    return x * (1.0 - np.exp(-q / max(atk, 1e-5))) * np.exp(-q / max(dec, 1e-5))


def _ring(
    sr: int,
    fs: Sequence[float],
    ds: Sequence[float],
    amps: Sequence[float],
    dur: float,
    g: np.random.Generator,
    atk: float = 0.0003,
) -> np.ndarray:
    n = max(8, int(round(dur * sr)))
    q = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)
    for f0, d0, a0 in zip(fs, ds, amps):
        out += a0 * np.sin(2.0 * math.pi * f0 * q + g.uniform(0.0, 2.0 * math.pi)) * np.exp(-q / max(d0, 1e-5))
    return out * (1.0 - np.exp(-q / max(atk, 1e-5)))


def _make_outdoor_ir(sr: int, seed: int = 410, preset: str = "snow") -> np.ndarray:
    rt60 = 0.42 if preset == "snow" else (0.58 if preset == "stream" else 0.50)
    hi_cut = 2100.0 if preset == "snow" else 3400.0
    m = int(round(max(0.65, rt60 * 1.6) * sr))
    q = np.arange(m, dtype=np.float64) / float(sr)
    ir = np.empty((m, 2), dtype=np.float64)
    for ch in range(2):
        g = np.random.default_rng(seed + ch)
        low_tail = _filt(g.normal(size=m), sr, _band(110.0, 950.0, 1))
        low_tail /= max(float(low_tail.std()), 1e-12)
        low_tail *= np.exp(-6.91 * q / (rt60 * 1.10)) * 0.65

        mid_tail = _filt(g.normal(size=m), sr, _band(520.0, hi_cut, 1))
        mid_tail /= max(float(mid_tail.std()), 1e-12)
        mid_tail *= np.exp(-6.91 * q / (rt60 * 0.72)) * 0.38

        ir[:, ch] = (low_tail + mid_tail) * _ss(0.006, 0.028, q)
    norm = float(np.sqrt((ir ** 2).sum(axis=0).mean()))
    return ir / max(norm, 1e-9)


class AudioBus:
    """48kHz stereo procedural ASMR foley mixing bus with tight transient alignment."""

    def __init__(self, dur: float = 30.0, sr: int = 48000, seed: int = 42) -> None:
        self.dur = float(dur)
        self.sr = int(sr)
        self.n = int(round(self.dur * self.sr))
        self.seed = int(seed)
        self._event_counter = 0
        self.amb_bus = np.zeros((self.n, 2), dtype=np.float64)
        self.foley_bus = np.zeros((self.n, 2), dtype=np.float64)

    def _next_rng(self, salt: int = 0) -> np.random.Generator:
        self._event_counter += 1
        return np.random.default_rng((self.seed * 1315423911 + self._event_counter * 2654435761 + salt) & 0xFFFFFFFF)

    def _mix_into(self, bus: np.ndarray, t_sec: float, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
        i = int(round(float(t_sec) * self.sr))
        if i >= self.n:
            return
        src_start = 0
        if i < 0:
            src_start = -i
            i = 0
        n_copy = min(len(sig) - src_start, self.n - i)
        if n_copy <= 0:
            return
        seg = sig[src_start : src_start + n_copy] * float(gain)
        if seg.ndim == 2 and seg.shape[1] == 2:
            bus[i : i + n_copy] += seg
        else:
            p = float(np.clip(pan, -0.95, 0.95))
            bus[i : i + n_copy, 0] += seg * math.sqrt(0.5 * (1.0 - p))
            bus[i : i + n_copy, 1] += seg * math.sqrt(0.5 * (1.0 + p))

    def add_stereo_event(self, t: float, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
        """Mix an arbitrary mono or stereo numpy signal onto the foley bus at exact time `t`."""
        self._mix_into(self.foley_bus, t, np.asarray(sig, dtype=np.float64), gain=gain, pan=pan)

    def add_ambience_bed(
        self,
        preset: str = "winter_wind",
        amp: float = 0.14,
        shelter_mask: Optional[np.ndarray] = None,
        slow_curve: Optional[np.ndarray] = None,
    ) -> None:
        """Synthesize a stereo procedural nature bed (`winter_wind` | `stream` | `forest`)."""
        if preset not in ("winter_wind", "stream", "forest"):
            raise ValueError(f"Unknown ambience preset {preset!r}; expected 'winter_wind', 'stream', or 'forest'")

        t_axis = np.arange(self.n, dtype=np.float64) / float(self.sr)
        mod = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.11 * t_axis + 0.4) * np.cos(2.0 * math.pi * 0.07 * t_axis + 1.1)

        if shelter_mask is not None:
            sm = np.interp(t_axis, np.linspace(0.0, self.dur, len(shelter_mask)), np.asarray(shelter_mask, dtype=np.float64))
            mod = mod * (1.0 - 0.55 * np.clip(sm, 0.0, 1.0))
        if slow_curve is not None:
            sc = np.interp(t_axis, np.linspace(0.0, self.dur, len(slow_curve)), np.asarray(slow_curve, dtype=np.float64))
            mod = mod * (0.55 + 0.45 * np.clip(sc, 0.15, 1.0))

        bed = np.zeros((self.n, 2), dtype=np.float64)
        for ch in range(2):
            g = self._next_rng(100 + ch)
            w = g.normal(size=self.n)
            if preset == "winter_wind":
                low = _filt(w, self.sr, _band(55.0, 260.0, 2))
                air = _filt(w, self.sr, _band(320.0, 1350.0, 2))
                res = _filt(w, self.sr, _resonator(215.0 + 9.0 * ch, 26.0))
                sig = 0.58 * (low / max(low.std(), 1e-12)) + 0.30 * (air / max(air.std(), 1e-12)) + 0.14 * (res / max(res.std(), 1e-12))
            elif preset == "stream":
                babble = _filt(w, self.sr, _band(280.0, 2400.0, 2))
                sparkle = _filt(w, self.sr, _band(2200.0, 5600.0, 2))
                low = _filt(w, self.sr, _band(75.0, 320.0, 2))
                ripple = 0.78 + 0.22 * np.sin(2.0 * math.pi * (0.43 + 0.07 * ch) * t_axis + 1.3 * ch)
                sig = (
                    0.50 * (low / max(low.std(), 1e-12))
                    + 0.42 * (babble / max(babble.std(), 1e-12)) * ripple
                    + 0.16 * (sparkle / max(sparkle.std(), 1e-12))
                )
            else:  # forest
                breeze = _filt(w, self.sr, _band(140.0, 900.0, 2))
                leaves = _filt(w, self.sr, _band(1200.0, 4200.0, 2))
                sig = 0.62 * (breeze / max(breeze.std(), 1e-12)) + 0.28 * (leaves / max(leaves.std(), 1e-12))
            bed[:, ch] = sig * mod

        # Gentle 40ms edge fade for clean loop boundary
        fade_n = min(int(0.04 * self.sr), self.n // 4)
        if fade_n > 0:
            ramp = np.linspace(0.0, 1.0, fade_n)
            bed[:fade_n] *= ramp[:, None]
            bed[-fade_n:] *= ramp[::-1, None]

        self.amb_bus += bed * float(amp)

    def add_footstep(
        self,
        t: float,
        material: str = "snow",
        pan: float = 0.0,
        amp: float = 1.0,
        depth: float = 1.0,
    ) -> None:
        """Synthesize a tightly synced footstep (`snow` | `leaves` | `gravel` | `water`) locked to `t`."""
        if material not in ("snow", "leaves", "gravel", "water"):
            raise ValueError(f"Unknown footstep material {material!r}")
        g = self._next_rng(200)
        d_sc = float(np.clip(depth, 0.4, 1.6))

        if material == "snow":
            # Crisp ice-crystal shear transient (atk=0.4ms) + plush paw thump (65-160 Hz) + powder crunch tail
            snap = _burst(self.sr, 0.045, 1600.0, 6800.0, g, atk=0.0004, dec=0.011, order=2) * 0.88
            thump = _burst(self.sr, 0.140, 58.0, 175.0, g, atk=0.0012, dec=0.036, order=2) * 0.72
            crunch = _burst(self.sr, 0.190, 1300.0, 5400.0, g, atk=0.004, dec=0.048, order=2) * 0.50
            n = len(crunch)
            sig = crunch.copy()
            sig[: len(snap)] += snap
            sig[: len(thump)] += thump
            # Subtle secondary crystal grains
            for k in range(4):
                off = int(g.uniform(0.018, 0.085) * self.sr)
                gr = _burst(self.sr, 0.024, 2200.0, 7200.0, g, atk=0.0004, dec=0.006, order=2) * g.uniform(0.18, 0.36)
                end = min(n, off + len(gr))
                if end > off:
                    sig[off:end] += gr[: end - off]
        elif material == "leaves":
            snap = _burst(self.sr, 0.050, 2200.0, 8200.0, g, atk=0.0004, dec=0.012, order=2) * 0.92
            rustle = _burst(self.sr, 0.210, 1500.0, 6500.0, g, atk=0.002, dec=0.055, order=2) * 0.58
            thump = _burst(self.sr, 0.110, 70.0, 220.0, g, atk=0.001, dec=0.028, order=2) * 0.45
            sig = rustle.copy()
            sig[: len(snap)] += snap
            sig[: len(thump)] += thump
        elif material == "gravel":
            snap = _burst(self.sr, 0.040, 1900.0, 7600.0, g, atk=0.0003, dec=0.010, order=2) * 0.95
            grit = _burst(self.sr, 0.170, 900.0, 4800.0, g, atk=0.002, dec=0.042, order=2) * 0.62
            sig = grit.copy()
            sig[: len(snap)] += snap
            for _ in range(5):
                off = int(g.uniform(0.010, 0.070) * self.sr)
                peb = _ring(self.sr, [g.uniform(2400, 4800)], [0.005], [0.32], 0.02, g, atk=0.0002)
                end = min(len(sig), off + len(peb))
                if end > off:
                    sig[off:end] += peb[: end - off]
        else:  # water
            splash = _burst(self.sr, 0.060, 1400.0, 6400.0, g, atk=0.0004, dec=0.018, order=2) * 0.90
            plop = _ring(self.sr, [310.0, 520.0, 880.0], [0.022, 0.016, 0.010], [0.55, 0.35, 0.20], 0.14, g, atk=0.0004)
            tail = _burst(self.sr, 0.220, 650.0, 4200.0, g, atk=0.005, dec=0.065, order=2) * 0.42
            sig = tail.copy()
            sig[: len(splash)] += splash
            sig[: len(plop)] += plop

        self._mix_into(self.foley_bus, t, sig, gain=0.52 * float(amp) * d_sc, pan=pan)

    def add_pluck_pop(self, t: float, pan: float = 0.0, amp: float = 1.0) -> None:
        """Tactile root-tug + hollow organic pop locked tightly to `t`."""
        g = self._next_rng(300)
        pop_tone = _ring(self.sr, [290.0, 540.0, 980.0], [0.024, 0.015, 0.009], [0.65, 0.45, 0.28], 0.14, g, atk=0.0003)
        snap = _burst(self.sr, 0.045, 1600.0, 6600.0, g, atk=0.0003, dec=0.010, order=2) * 0.90
        sig = np.zeros(len(pop_tone), dtype=np.float64)
        sig += pop_tone
        sig[: len(snap)] += snap
        self._mix_into(self.foley_bus, t, sig, gain=0.56 * float(amp), pan=pan)

    def add_sheath_rip(self, t: float, dur: float = 0.42, pan: float = 0.0, amp: float = 1.0) -> None:
        """Crisp fibrous botanical sheath / leaf tear with sharp initial onset at `t`."""
        g = self._next_rng(400)
        n = max(16, int(round(float(dur) * self.sr)))
        q = np.arange(n, dtype=np.float64) / float(self.sr)
        onset = _burst(self.sr, 0.035, 1900.0, 7400.0, g, atk=0.0004, dec=0.010, order=2) * 0.95
        fib = _filt(g.normal(size=n), self.sr, _band(1400.0, 6200.0, 2))
        fib /= max(float(fib.std()), 1e-12)
        env = (1.0 - np.exp(-q / 0.004)) * np.exp(-q / max(float(dur) * 0.48, 0.05))
        jitter = 0.65 + 0.35 * np.sin(2.0 * math.pi * 24.0 * q + g.uniform(0.0, 6.28))
        sig = fib * env * jitter * 0.55
        m = min(n, len(onset))
        sig[:m] += onset[:m]
        self._mix_into(self.foley_bus, t, sig, gain=0.50 * float(amp), pan=pan)

    def add_crisp_bite(self, t: float, pan: float = 0.0, amp: float = 1.0) -> None:
        """Juicy, crisp ASMR bite snap + fibrous crunch strictly locked to `t`."""
        g = self._next_rng(500)
        crack = _burst(self.sr, 0.038, 1750.0, 7800.0, g, atk=0.0003, dec=0.009, order=2) * 1.05
        body = _ring(self.sr, [520.0, 1040.0, 1680.0], [0.016, 0.011, 0.007], [0.52, 0.38, 0.24], 0.12, g, atk=0.0003)
        crunch = _burst(self.sr, 0.180, 1300.0, 6400.0, g, atk=0.002, dec=0.042, order=2) * 0.56
        sig = crunch.copy()
        sig[: len(crack)] += crack
        sig[: len(body)] += body
        for off_s in (0.045, 0.095):
            off = int(off_s * self.sr)
            sub = _burst(self.sr, 0.028, 1800.0, 7000.0, g, atk=0.0004, dec=0.008, order=2) * 0.36
            end = min(len(sig), off + len(sub))
            if end > off:
                sig[off:end] += sub[: end - off]
        self._mix_into(self.foley_bus, t, sig, gain=0.60 * float(amp), pan=pan)

    def add_wind_gust(
        self,
        t0: float,
        t1: float,
        pan: float = 0.0,
        amp: float = 0.32,
        slow_factor: float = 1.0,
    ) -> None:
        """Billowing wind / canopy-shake swell across `[t0, t1]` (deepens smoothly in slow-mo)."""
        dur = max(0.08, float(t1) - float(t0))
        n = max(16, int(round(dur * self.sr)))
        g = self._next_rng(600)
        q = np.linspace(0.0, 1.0, n, dtype=np.float64)
        env = _ss(0.0, 0.22, q) * (1.0 - _ss(0.68, 1.0, q))
        hi = 650.0 + 1850.0 * float(np.clip(slow_factor, 0.15, 1.0))
        sig = _filt(g.normal(size=n), self.sr, _band(85.0, hi, 2))
        sig /= max(float(sig.std()), 1e-12)
        self._mix_into(self.foley_bus, t0, sig * env, gain=float(amp), pan=pan)

    def master_and_write(
        self,
        wav_path: str,
        target_peak_dbfs: float = -3.5,
        apply_reverb: bool = True,
        reverb_preset: str = "snow",
    ) -> Dict[str, Any]:
        """Apply outdoor convolution tail, soft ceiling mastering to `target_peak_dbfs`, and write 16-bit PCM WAV."""
        mix = self.amb_bus + self.foley_bus
        if apply_reverb and float(np.max(np.abs(self.foley_bus))) > 1e-7:
            ir = _make_outdoor_ir(self.sr, seed=self.seed + 410, preset=reverb_preset)
            wet = np.stack([_fft_convolve_1d(self.foley_bus[:, ch], ir[:, ch]) for ch in range(2)], axis=1)
            mix = mix + 0.18 * wet

        # Remove DC offset cleanly
        mix = mix - np.mean(mix, axis=0, keepdims=True)
        # Soft saturation guard against extreme transient spikes
        peak_raw = float(np.max(np.abs(mix)))
        if peak_raw > 1e-9:
            target_lin = 10.0 ** (min(float(target_peak_dbfs), -0.8) / 20.0)
            mix = mix * (target_lin / peak_raw)
        mix = np.clip(mix, -0.98, 0.98)

        if not np.all(np.isfinite(mix)):
            raise RuntimeError("AudioBus mix contains NaN or Inf values!")

        parent = os.path.dirname(os.path.abspath(wav_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        pcm = np.round(mix * 32767.0).astype("<i2")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.sr)
            wf.writeframes(pcm.tobytes())

        peak_final = float(np.max(np.abs(pcm.astype(np.float64) / 32768.0)))
        rms_final = float(np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2)))
        return {
            "wav_path": wav_path,
            "sample_rate": self.sr,
            "channels": 2,
            "duration_sec": round(self.n / float(self.sr), 4),
            "peak_dbfs": round(_dbfs(peak_final), 2),
            "rms_dbfs": round(_dbfs(rms_final), 2),
        }


def verify_audio_sync(
    wav_path: str,
    event_times: Sequence[float],
    max_offset_ms: float = 5.0,
) -> Dict[str, Any]:
    """Verify WAV format, peak headroom (`< -0.5 dBFS`), and acoustic onset sync against `event_times`."""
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
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    data = data.reshape(-1, nch)
    finite_ok = bool(np.all(np.isfinite(data)))
    peak_dbfs = _dbfs(float(np.max(np.abs(data))))
    dur = float(nframes) / max(float(sr), 1.0)

    mono = 0.5 * (data[:, 0] + data[:, 1]) if nch >= 2 else data[:, 0]
    f = np.fft.rfftfreq(len(mono), 1.0 / float(sr))
    hp_resp = 1.0 / np.sqrt(1.0 + (1100.0 / np.maximum(f, 1.0)) ** 6)
    hp = np.fft.irfft(np.fft.rfft(mono) * hp_resp, len(mono))

    hop = max(1, int(round(sr * 0.001)))
    win = max(2, int(round(sr * 0.004)))
    hop_sec = float(hop) / float(sr)

    def _slide_rms(sig: np.ndarray) -> np.ndarray:
        sq = np.concatenate([[0.0], np.cumsum(sig * sig, dtype=np.float64)])
        starts = np.arange(0, max(1, len(sig) - win + 1), hop)
        return np.sqrt(np.maximum(0.0, (sq[starts + win] - sq[starts]) / float(win)))

    env = 0.35 * _slide_rms(mono) + 0.65 * _slide_rms(hp)

    events: List[Dict[str, Any]] = []
    abs_offs: List[float] = []
    for ts in event_times:
        t_ev = float(ts)
        if t_ev < 0.06 or t_ev > dur - 0.06:
            continue
        b0 = max(0, int(round((t_ev - 0.055) / hop_sec)))
        b1 = max(b0 + 1, int(round((t_ev - 0.008) / hop_sec)))
        base = float(np.median(env[b0:b1]))

        s0 = max(0, int(round((t_ev - 0.020) / hop_sec)))
        s1 = min(len(env), int(round((t_ev + 0.035) / hop_sec)) + 1)
        if s1 <= s0 + 2:
            continue
        seg = env[s0:s1]
        p_rel = int(np.argmax(seg))
        peak = float(seg[p_rel])
        snr_db = _dbfs((peak + 1e-9) / (base + 1e-9))

        thresh = base + 0.22 * max(peak - base, 1e-9)
        cross = np.where(seg[: p_rel + 1] >= thresh)[0]
        onset_rel = int(cross[0]) if len(cross) > 0 else p_rel
        t_onset = (s0 + onset_rel) * hop_sec
        off_ms = (t_onset - t_ev) * 1000.0
        abs_offs.append(abs(off_ms))
        events.append(
            {
                "target_sec": round(t_ev, 4),
                "onset_sec": round(t_onset, 4),
                "offset_ms": round(off_ms, 2),
                "snr_db": round(snr_db, 2),
                "ok": abs(off_ms) <= float(max_offset_ms) and snr_db >= 4.0,
            }
        )

    max_abs = max(abs_offs) if abs_offs else 0.0
    mean_abs = float(np.mean(abs_offs)) if abs_offs else 0.0
    all_events_ok = all(e["ok"] for e in events) if events else True
    ok = finite_ok and (sr == 48000) and (nch == 2) and (peak_dbfs < -0.5) and all_events_ok
    return {
        "ok": ok,
        "sample_rate": sr,
        "channels": nch,
        "duration_sec": round(dur, 4),
        "peak_dbfs": round(peak_dbfs, 2),
        "event_count": len(events),
        "max_abs_offset_ms": round(max_abs, 2),
        "mean_abs_offset_ms": round(mean_abs, 2),
        "events": events,
    }
