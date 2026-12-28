"""Native-48k spectral gate.

Decides whether 48 kHz audio really carries content above 22.05 kHz (i.e. was
not produced by upsampling a 44.1 kHz or lower-bandwidth source).

All metrics are computed from a long-term average power spectrum (Welch-style,
Hann-windowed STFT, 50% overlap) of the decoded file at its NATIVE sample rate.
"""
from __future__ import annotations

import numpy as np

# Bands in Hz (lower inclusive, upper exclusive)
BANDS = {
    "ref_1_10k": (1000.0, 10000.0),
    "b14_16": (14000.0, 16000.0),
    "b16_18": (16000.0, 18000.0),
    "b18_20": (18000.0, 20000.0),
    "b20_21": (20000.0, 21000.0),
    "b21_22": (21000.0, 22000.0),
    "hi_22_23_5": (22100.0, 23500.0),
    "top_23_5_24": (23500.0, 23900.0),
}

DEFAULT_THRESHOLDS = {
    "min_sr": 48000,
    # absolute level of the 22.1-23.5 kHz band, dBFS (mean power, full-scale sine ~ -3 dB)
    # real 48k recordings sit at -55..-95; sharp-resampler stopband / lossy codecs < -140
    "hi_abs_min_dbfs": -100.0,
    # level of hi band relative to 1-10 kHz reference band
    "hi_rel_ref_min_db": -72.0,
    # hi band vs the 20-22 kHz band; resampled 44.1k content with leaky filters
    # (ffmpeg swr default, scipy default) sits <= -10 dB; native 48k >= -6.4
    "hi_gap_min_db": -6.5,
    # estimated cutoff frequency must be above this (kHz)
    "cutoff_min_khz": 22.6,
    # HF excess (dB): level in 22.1-23.5k vs extrapolation from 18.5-21k.
    "hf_excess_min_db": -7.5,
    # "kink": slope(22.2-23.6k) - slope(20.6-21.9k). Leaky resamplers + 16-bit dither
    # stop falling after 22.05k (dither floor) => kink > 2.1; natural 48k spectra are
    # smooth => kink ~ 0. Only applied when hi band is quiet (hi_abs < -85 dBFS).
    "kink_max_db_per_khz": 2.1,
    "kink_hi_abs_max_dbfs": -85.0,
}


def _db(p: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(p, 1e-30))


def long_term_spectrum(x: np.ndarray, sr: int, nfft: int = 8192, hop: int | None = None):
    """Return (freqs, mean_power_per_bin) with power calibrated to dBFS-like scale.

    x: (n,) or (n, ch) float32. Channel powers are averaged.
    """
    if x.ndim == 1:
        x = x[:, None]
    x = x.astype(np.float64, copy=False)
    hop = hop or nfft // 2
    n = x.shape[0]
    if n < nfft:
        x = np.concatenate([x, np.zeros((nfft - n, x.shape[1]))], axis=0)
        n = nfft
    nframes = 1 + (n - nfft) // hop
    if nframes > 8000:  # cap work on long files: stride frames
        step = int(np.ceil(nframes / 8000))
    else:
        step = 1
    win = np.hanning(nfft)
    win_power = float(np.sum(win * win))
    acc = np.zeros(nfft // 2 + 1, dtype=np.float64)
    for c in range(x.shape[1]):
        sig = x[:, c]
        for start in range(0, nframes * hop, hop * step):
            frame = sig[start:start + nfft]
            if len(frame) < nfft:
                break
            S = np.fft.rfft(frame * win, nfft)
            acc += (S.real ** 2 + S.imag ** 2)
    count = 0
    for c in range(x.shape[1]):
        count += len(range(0, nframes, step))
    # mean power per bin, normalized so a full-scale sinusoid -> -3 dBFS
    P = acc / max(count, 1) / win_power / 2.0
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    return freqs, P


def _band_power(freqs, P, lo, hi):
    m = (freqs >= lo) & (freqs < hi)
    if not m.any():
        return 0.0
    return float(np.mean(P[m]))


def compute_metrics(freqs: np.ndarray, P: np.ndarray, sr: int) -> dict:
    m: dict = {"sr": int(sr)}
    P_db = _db(P)
    ref_db = float(_db(_band_power(freqs, P, *BANDS["ref_1_10k"])))
    m["ref_db"] = ref_db
    for name, (lo, hi) in BANDS.items():
        if name == "ref_1_10k":
            continue
        bp = _band_power(freqs, P, lo, hi)
        m[name + "_db"] = float(_db(bp))
        m[name + "_rel_ref_db"] = float(_db(bp) - ref_db)

    hi_db = m["hi_22_23_5_db"]
    m["hi_abs_dbfs"] = hi_db
    m["hi_rel_ref_db"] = hi_db - ref_db
    b20_22 = float(_db(_band_power(freqs, P, 20000.0, 22000.0)))
    m["hi_gap_db"] = hi_db - b20_22

    # cutoff: highest frequency whose smoothed PSD stays above ref - 85 dB and above -125 dBFS
    thr = max(ref_db - 85.0, -125.0)
    # smooth over ~100 Hz
    bin_hz = freqs[1] - freqs[0]
    k = max(1, int(round(100.0 / bin_hz)))
    if k > 1 and len(P_db) > k:
        pad0 = k // 2
        sm = np.convolve(np.pad(P_db, (pad0, k - 1 - pad0), mode="edge"), np.ones(k) / k, mode="valid")
    else:
        sm = P_db
    cap = min(sr / 2.0, 24000.0)
    sel = (freqs >= 1000.0) & (freqs <= cap)
    f_sel = freqs[sel]
    s_sel = sm[sel]
    above = f_sel[s_sel > thr]
    cutoff = float(above.max()) if len(above) else 0.0
    m["cutoff_khz"] = cutoff / 1000.0

    # sharpest cliff in 4k..24k region (largest negative slope over ~300 Hz)
    sel2 = (freqs >= 4000.0) & (freqs <= min(sr / 2.0, 24000.0))
    f2 = freqs[sel2]
    s2 = sm[sel2]
    kk = max(1, int(round(300.0 / bin_hz)))
    if len(s2) > kk:
        grad = (s2[kk:] - s2[:-kk])  # dB change across kk bins
        i = int(np.argmin(grad))
        m["cliff_khz"] = float(f2[i]) / 1000.0
        m["cliff_drop_db"] = float(grad[i])
    else:
        m["cliff_khz"] = 0.0
        m["cliff_drop_db"] = 0.0

    # --- upsampling-signature features -------------------------------------
    # A 44.1 kHz source upsampled to 48 kHz keeps its band edge at 22.05 kHz;
    # any anti-imaging filter leaves a roll-off that steepens near 22-24 kHz.
    # Natural 48 kHz material (even noise-floor-only content) has a nearly
    # constant slope across 18-24 kHz.
    def slope_db_per_khz(f0, f1):
        msk = (freqs >= f0) & (freqs <= f1)
        if msk.sum() < 4:
            return 0.0
        x = freqs[msk] / 1000.0
        y = sm[msk]
        xm = x.mean()
        denom = float(np.sum((x - xm) ** 2))
        if denom <= 0:
            return 0.0
        return float(np.sum((x - xm) * (y - y.mean())) / denom)

    s_low = slope_db_per_khz(18500.0, 20500.0)
    s_high = slope_db_per_khz(21500.0, 23500.0)
    s_top = slope_db_per_khz(22500.0, 23800.0)
    m["slope_18_20_db_per_khz"] = s_low
    m["slope_21_23_db_per_khz"] = s_high
    m["slope_22_23_db_per_khz"] = s_top
    # positive => the spectrum rolls off faster above 21.5 kHz than below 20.5 kHz
    m["steepening_db_per_khz"] = float(s_low - s_high)
    m["drop_18_23_db"] = float(_db(_band_power(freqs, P, 21500.0, 23500.0)) - _db(_band_power(freqs, P, 18500.0, 20500.0)))

    # kink: slope just after the 44.1k band edge (22.2-23.6k) minus slope just before it
    # (20.6-21.9k). Leaky resampling attenuates sharply across ~21-22k, then the
    # content hits the resampler stopband / 16-bit dither floor and goes flat => kink > 0.
    s_pre = slope_db_per_khz(20600.0, 21900.0)
    s_post = slope_db_per_khz(22200.0, 23600.0)
    m["slope_pre_edge_db_per_khz"] = s_pre
    m["slope_post_edge_db_per_khz"] = s_post
    m["kink_db_per_khz"] = float(s_post - s_pre)

    # HF excess: observed 22.1-23.5 kHz band level minus the level predicted by
    # linear extrapolation of the 18.5-21.0 kHz slope. Natural 48 kHz content
    # (smooth spectrum) gives ~0 dB; upsampled 44.1 kHz content (any resampler)
    # falls well below the prediction because of the anti-imaging filter.
    msk_fit = (freqs >= 18500.0) & (freqs <= 21000.0)
    if msk_fit.sum() >= 4:
        xk = freqs[msk_fit] / 1000.0
        yk = sm[msk_fit]
        a, b = np.polyfit(xk, yk, 1)
        pred_hi = float(a * 22.8 + b)
    else:
        pred_hi = ref_db
    m["hf_pred_db"] = pred_hi
    m["hf_excess_db"] = float(hi_db - pred_hi)
    return m


def verdict(metrics: dict, thresholds: dict | None = None) -> tuple[bool, list[str]]:
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons = []
    if metrics.get("sr", 0) < t["min_sr"]:
        reasons.append(f"sr<{t['min_sr']}")
    if metrics.get("hi_abs_dbfs", -999) < t["hi_abs_min_dbfs"]:
        reasons.append("hi_abs")
    if metrics.get("hi_rel_ref_db", -999) < t["hi_rel_ref_min_db"]:
        reasons.append("hi_rel_ref")
    if metrics.get("hi_gap_db", -999) < t["hi_gap_min_db"]:
        reasons.append("hi_gap")
    if metrics.get("cutoff_khz", 0) < t["cutoff_min_khz"]:
        reasons.append("cutoff")
    if metrics.get("hf_excess_db", -999) < t["hf_excess_min_db"]:
        reasons.append("hf_excess")
    if (metrics.get("kink_db_per_khz", -999) > t["kink_max_db_per_khz"]
            and metrics.get("hi_abs_dbfs", 0.0) < t["kink_hi_abs_max_dbfs"]):
        reasons.append("kink")
    return (len(reasons) == 0), reasons


def analyze_file(path: str, thresholds: dict | None = None, max_seconds: float | None = None) -> dict:
    """Full gate on a file: ffprobe -> decode at native rate -> spectral metrics -> verdict."""
    from .probe import decode_pcm, ffprobe_info

    info = ffprobe_info(path)
    sr = info["sample_rate"]
    out = {"path": path, "info": info}
    # decode at native rate; 1 channel is enough for spectrum and faster
    x = decode_pcm(path, sr, channels=1, max_seconds=max_seconds)
    freqs, P = long_term_spectrum(x, sr)
    m = compute_metrics(freqs, P, sr)
    ok, reasons = verdict(m, thresholds)
    out["metrics"] = m
    out["native48"] = ok
    out["reasons"] = reasons
    return out
