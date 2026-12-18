"""H3R Looks audio: phone mic / VHS linear track / Hi8 AFM character on a (channels, samples) float array.

numpy only (FFT filters on the whole clip; clips are seconds long). The duration never changes, so the audio
stays in sync when the picture cadence changes (24 -> 30 fps or 60 fields).
"""
from __future__ import annotations

import math

import numpy as np


def _fft_filter(x, sr, hp=0.0, lp=0.0, order=2, shelf=None):
    """Zero-phase Butterworth-magnitude high / low pass (+ optional (freq, gain_db) high shelf), per channel."""
    n = x.shape[-1]
    nfft = 1 << int(math.ceil(math.log2(max(2, n * 2))))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    H = np.ones_like(f)
    if lp > 0:
        H *= 1.0 / np.sqrt(1.0 + (f / lp) ** (2 * order))
    if hp > 0:
        with np.errstate(divide="ignore"):
            H *= 1.0 / np.sqrt(1.0 + (hp / np.maximum(f, 1e-3)) ** (2 * order))
    if shelf:
        fc, g = shelf
        G = 10 ** (g / 20.0)
        H *= 1.0 + (G - 1.0) / (1.0 + (fc / np.maximum(f, 1e-3)) ** 2)
    X = np.fft.rfft(x, nfft, axis=-1)
    return np.fft.irfft(X * H, nfft, axis=-1)[..., :n]


def _env(x, sr, ms):
    a = math.exp(-1.0 / (sr * ms / 1000.0))
    # one-pole smoother on |x|^2 via a strided cumulative trick (vectorised enough for short clips)
    p = np.mean(x * x, axis=0)
    k = max(1, int(sr * ms / 1000.0))
    ker = np.ones(k) / k
    e = np.sqrt(np.convolve(p, ker, mode="same") + 1e-12)
    del a
    return e


def _compress(x, sr, thr_db=-24.0, ratio=3.0, makeup_db=4.0, ms=60.0):
    e = _env(x, sr, ms)
    thr = 10 ** (thr_db / 20.0)
    gain = np.where(e > thr, (e / thr) ** (1.0 / ratio - 1.0), 1.0)
    # smooth the gain (attack / release ~ 80 ms)
    k = max(1, int(sr * 0.08))
    gain = np.convolve(gain, np.ones(k) / k, mode="same")
    return x * gain[None, :] * 10 ** (makeup_db / 20.0)


def _wow_flutter(x, sr, wow_ms, flutter_ms, seed, wow_hz=0.55, flutter_hz=6.3):
    n = x.shape[-1]
    t = np.arange(n) / sr
    rng = np.random.default_rng([seed, 99])
    d = (wow_ms / 1000.0) * (np.sin(2 * math.pi * wow_hz * rng.uniform(0.85, 1.15) * t + rng.uniform(0, 6.28)) +
                             0.4 * np.sin(2 * math.pi * wow_hz * 1.9 * t + rng.uniform(0, 6.28)))
    d += (flutter_ms / 1000.0) * np.sin(2 * math.pi * flutter_hz * rng.uniform(0.9, 1.1) * t + rng.uniform(0, 6.28))
    src = np.clip((t + d - d.mean()) * sr, 0, n - 1)
    return np.stack([np.interp(src, np.arange(n), ch) for ch in x], 0)


def _hiss(shape, sr, level_db, seed, lp=0.0):
    rng = np.random.default_rng([seed, 7])
    w = rng.standard_normal(shape).astype(np.float64)
    w = _fft_filter(w, sr, hp=1500.0, lp=lp or 0.0, order=1)
    w /= (np.sqrt(np.mean(w * w)) + 1e-12)
    return w * 10 ** (level_db / 20.0)


def process_audio(wave: np.ndarray, sr: int, mode: str, amount: float = 1.0, seed: int = 1) -> np.ndarray:
    """wave: (C, S) float in -1..1. Returns the same shape. amount 0 = untouched, 1 = the preset, up to 2."""
    if mode in ("", "none") or amount <= 0 or wave.size == 0:
        return wave
    x = wave.astype(np.float64)
    a = float(amount)
    if mode == "phone":
        y = _fft_filter(x, sr, hp=110.0 * min(a, 1.5), lp=15500.0, order=2, shelf=(3500.0, 2.0 * a))
        m = y.mean(0, keepdims=True)
        y = m + (y - m) * max(0.0, 1.0 - 0.6 * a)          # MEMS pair: narrow stereo image
        y = _compress(y, sr, thr_db=-26.0, ratio=1.0 + 2.0 * a, makeup_db=7.5 * a)   # phone AGC: loud, flat
        y = y + _hiss(y.shape, sr, -66.0, seed) * a
    elif mode in ("vhs_sp", "vhs_ep"):
        ep = mode == "vhs_ep"
        mono = x.mean(0, keepdims=True)
        y = np.repeat(mono, x.shape[0], 0)                  # linear track: mono
        y = _fft_filter(y, sr, hp=90.0, lp=(4800.0 if ep else 8500.0), order=2)
        y = _wow_flutter(y, sr, (1.6 if ep else 0.7) * a, (0.18 if ep else 0.08) * a, seed)
        y = np.tanh(y * (1.0 + 0.8 * a)) / math.tanh(1.0 + 0.8 * a) * 0.95
        y = y + _hiss(y.shape, sr, (-40.0 if ep else -47.0) + 6 * math.log2(max(a, 0.25)), seed,
                      lp=(6500.0 if ep else 10000.0))
        if ep:   # a faint head-drum / motor buzz
            t = np.arange(y.shape[-1]) / sr
            y = y + 0.002 * a * np.sign(np.sin(2 * math.pi * 29.97 * t))
    elif mode == "hi8":
        m = x.mean(0, keepdims=True)
        y = m + (x - m) * 0.5
        y = _fft_filter(y, sr, hp=70.0, lp=12000.0, order=2)
        y = _wow_flutter(y, sr, 0.25 * a, 0.05 * a, seed)
        y = _compress(y, sr, thr_db=-22.0, ratio=1.0 + 1.5 * a, makeup_db=4.5 * a)   # camcorder ALC
        y = y + _hiss(y.shape, sr, -54.0, seed, lp=11000.0) * a
        t = np.arange(y.shape[-1]) / sr
        y = y + 0.0015 * a * np.sin(2 * math.pi * 30.0 * t) * (1 + 0.5 * np.sin(2 * math.pi * 1.3 * t))  # motor whine
    else:
        return wave
    if a < 1.0:
        y = x * (1 - a) + y * a
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(wave.dtype)
