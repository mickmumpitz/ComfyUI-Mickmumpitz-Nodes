"""Regrain (video).

Lays the grain of the original plate over the whole AI render, so a clean render / upscale sits in the footage
when it is comped back onto the plate. Use it after Grade Match / Plate Align and before the comp.

Per frame the plate (same size as the render - this node does not resize or crop; put Plate Align
'plate (1:1)' in front) is split into detail and noise with a light blur. On flat areas only (low gradient,
`flat_threshold`) the noise is measured per channel and per brightness band (phone footage is noisier in the
shadows), plus its grain size from the pixel-to-pixel correlation. The render's own noise is measured the same
way, and only the missing part is added: sqrt(plate^2 - render^2). The new grain is fresh random noise with
that size and strength, so it lives from frame to frame like real grain.

How the measurement stays honest:
  - Grain is what changes from frame to frame: plate and render are also measured between neighbouring frames
    (global camera move compensated by whole pixels, only still pixels); the plate counts with the smaller
    value. Single images / no usable frames fall back to the single-frame measurement.
  - The grain is the noise floor: std in 16x16 flat blocks, 20th percentile per brightness band, so textured
    patches that pass the flat test do not count. Block variances are clamped to >= 0 and NaN-guarded.
  - Size and strength are calibrated once against synthetic grain run through the same measurement (the high-pass
    sees only part of coarse grain). Safety: auto grain size max 2 px, gain from the calibration max x5.
  - Repeatable: every frame gets its own random stream from (seed, frame), so the same seed gives the same grain
    no matter how the frames are spread over the CPU threads. Keep the seed widget on 'fixed'.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from ._utils import INPLACE_TOOLTIP, check_same, inplace_buffer, inplace_info, progress, rgb

BANDS = 4
MAX_SAMPLES = 200_000      # flat pixels per brightness band used for the noise measurement
AUTO_SIGMA_MAX = 2.0       # auto grain size is capped here (coarser 'grain' is usually texture / compression)
MAX_GAIN = 5.0             # cap for the high-pass -> full grain correction
WORKERS = max(1, min(4, (os.cpu_count() or 2)))
TEMPORAL_EVERY = 2         # frame-to-frame grain is measured on every 2nd frame (filled in between, then smoothed)


def _residual(img, sigma=1.0):
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def _flat(img, thr):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(g, (0, 0), 2.0)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy) < thr, g


def _blur_var_factor(sigma):
    """variance left after cv2.GaussianBlur(sigma) of white noise (same kernel size rule as OpenCV for float)."""
    ks = int(round(sigma * 4 * 2 + 1)) | 1
    k = cv2.getGaussianKernel(ks, sigma, cv2.CV_64F).ravel()
    return float((k ** 2).sum() ** 2)


def make_grain(shape, sigma, rng, mono_share=0.6):
    """unit-std grain per channel; mono_share of it is the same in R, G and B."""
    h, w = shape
    n = rng.standard_normal((h, w, 3), dtype=np.float32)
    mono = rng.standard_normal((h, w, 1), dtype=np.float32)
    n *= np.float32(np.sqrt(1 - mono_share))
    n += np.float32(np.sqrt(mono_share)) * mono
    if sigma > 0.35:
        n = cv2.GaussianBlur(n, (0, 0), sigma)
        n *= np.float32(1.0 / np.sqrt(_blur_var_factor(sigma)))
    return n


def _calibrate():
    """measure synthetic grain of known size with the same high-pass measurement:
    returns sigma grid, lag-1 correlation of the high-pass, and high-pass std per unit grain."""
    rng = np.random.default_rng(1234)
    sig = np.array([0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0])
    rho, k = np.zeros(len(sig)), np.zeros(len(sig))
    for j, s in enumerate(sig):
        g = make_grain((384, 384), s, rng)
        r = _residual(g)[16:-16, 16:-16]
        k[j] = r.std()
        a, c = r[:, :-1].mean(2).ravel(), r[:, 1:].mean(2).ravel()
        rho[j] = np.corrcoef(a, c)[0, 1]
    return sig, rho, k


_CAL = None


def _cal():
    """The calibration (sigma grid, rho, k), computed at first use and kept. Not at import: loading this module
    does no work. Its own fixed random stream, so the values are the same whenever it runs."""
    global _CAL
    if _CAL is None:
        _CAL = _calibrate()
    return _CAL


def sigma_from_rho(rho):
    """grain size (blur sigma, px) from the lag-1 correlation of the high-pass (calibrated, monotonic)."""
    cal_sig, cal_rho, _ = _cal()
    order = np.argsort(cal_rho)
    return float(np.interp(rho, cal_rho[order], cal_sig[order]))


def hp_ratio(sigma):
    """high-pass std of unit grain of this size (how much of the grain the measurement sees)."""
    cal_sig, _, cal_k = _cal()
    return float(np.interp(sigma, cal_sig, cal_k))


def _sample(mask_flat):
    """indices of up to MAX_SAMPLES True pixels, evenly spread (deterministic)."""
    idx = np.flatnonzero(mask_flat)
    if len(idx) > MAX_SAMPLES:
        idx = idx[:: int(np.ceil(len(idx) / MAX_SAMPLES))]
    return idx


def _block_noise(res, luma, mask, block=16, pct=20):
    """Noise floor per brightness band and channel: the std of the residual in 16x16 blocks that are (almost)
    all flat, then the 20th percentile over the blocks of a band. Blocks with texture have a higher std and
    land above the percentile - so texture that slipped through the flat test does not count as grain."""
    m = mask.astype(np.float32)
    bm = cv2.boxFilter(m, -1, (block, block))
    sq = cv2.boxFilter(res * res * m[..., None], -1, (block, block))
    lm = cv2.boxFilter(luma * m, -1, (block, block))
    c = block // 2
    bms = bm[c::block, c::block]
    ok = bms > 0.6
    std = np.zeros((BANDS, 3), np.float32)
    measured = np.zeros(BANDS, bool)
    if ok.sum() < 10:
        return std, measured
    var = (sq[c::block, c::block] / np.maximum(bms, 1e-6)[..., None])[ok]
    L = (lm[c::block, c::block] / np.maximum(bms, 1e-6))[ok]
    band = np.minimum((L * BANDS).astype(np.int32), BANDS - 1)
    for b in range(BANDS):
        sel = band == b
        if sel.sum() >= 10:
            std[b] = np.sqrt(np.maximum(np.percentile(np.maximum(var[sel], 0), pct, axis=0), 0))
            measured[b] = True
    return std, measured


def _fill_bands(std, ok):
    """bands without a value (ok False) take the nearest band that has one."""
    idx = np.where(ok)[0]
    if len(idx):
        for b in range(BANDS):
            if not ok[b]:
                std[b] = std[idx[np.argmin(np.abs(idx - b))]]
    return std


def measure(img, flat_threshold=0.03):
    """Returns (high-pass std per band and channel (BANDS,3), lag-1 correlation of the high-pass or nan)."""
    img = np.asarray(img, np.float32)
    flat, luma = _flat(img, flat_threshold)
    res = _residual(img)
    std, _ = _block_noise(res, luma, flat)
    std = _fill_bands(std, std.max(1) > 0)
    # grain size: lag-1 correlation of the high-pass (channel mean) on flat pixel pairs (every 2nd row)
    rr = res[::2].mean(2)
    fm = (flat[::2, :-1] & flat[::2, 1:]).ravel()
    rho = np.nan
    if fm.sum() > 1000:
        sel = _sample(fm)
        x, y = rr[:, :-1].ravel()[sel], rr[:, 1:].ravel()[sel]
        if x.std() > 1e-6 and y.std() > 1e-6:
            rho = float(np.corrcoef(x, y)[0, 1])
    return std, rho


def measure_temporal(a, b, flat_threshold=0.03, motion_threshold=0.015):
    """Grain that changes from frame a to frame b (static texture / compression cancels out).
    b is moved onto a by a whole-pixel global shift (no interpolation, which would soften the grain); only flat,
    still-matching pixels count. Returns (std per band and channel (BANDS,3) or None, lag-1 correlation or nan)."""
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    h, w = a.shape[:2]
    q = 4 if w > 1500 else 2
    ga = cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (w // q, h // q), interpolation=cv2.INTER_AREA)
    gb = cv2.resize(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), (w // q, h // q), interpolation=cv2.INTER_AREA)
    (dx, dy), _ = cv2.phaseCorrelate(ga.astype(np.float64), gb.astype(np.float64))
    cands = [(0, 0)]
    dx, dy = int(round(dx * q)), int(round(dy * q))
    if (dx, dy) != (0, 0) and abs(dx) <= w // 4 and abs(dy) <= h // 4:
        cands.append((dx, dy))
    best = None
    for dx, dy in cands:   # the camera move, or no move - whichever leaves more still pixels
        # overlap: a[y, x] ~ b[y + dy, x + dx]
        ya, yb = max(0, -dy), max(0, dy)
        xa, xb = max(0, -dx), max(0, dx)
        hh, ww = h - abs(dy), w - abs(dx)
        a2, b2 = a[ya:ya + hh, xa:xa + ww], b[yb:yb + hh, xb:xb + ww]
        sa = cv2.resize(a2, (a2.shape[1] // 2, a2.shape[0] // 2), interpolation=cv2.INTER_AREA)
        sb = cv2.resize(b2, (b2.shape[1] // 2, b2.shape[0] // 2), interpolation=cv2.INTER_AREA)
        D = np.abs(cv2.GaussianBlur(sa, (0, 0), 2) - cv2.GaussianBlur(sb, (0, 0), 2)).max(2)
        D = cv2.resize(D, (a2.shape[1], a2.shape[0]), interpolation=cv2.INTER_NEAREST)
        # threshold well above what the grain itself leaves after the blur (else only low-grain pixels pass)
        thr = max(motion_threshold, 4.0 * 1.4826 * float(np.median(D[::4, ::4])))
        still = D < thr
        if best is None or still.mean() > best[0]:
            best = (still.mean(), a2, b2, still)
    _, a2, b2, still = best
    flat, luma = _flat(a2, flat_threshold)
    m = flat & still
    m[:16] = m[-16:] = False
    m[:, :16] = m[:, -16:] = False
    if m.sum() < 5000:
        return None, np.nan
    d = (_residual(a2) - _residual(b2)) * np.float32(1 / np.sqrt(2))   # grain of one frame (two independent frames)
    std, measured = _block_noise(d, luma, m)
    if not measured.any():
        return None, np.nan
    std = _fill_bands(std, measured)   # measured zero = no grain
    dm = d[::2].mean(2)
    pm = (m[::2, :-1] & m[::2, 1:]).ravel()
    sel = _sample(pm)
    x, y = dm[:, :-1].ravel()[sel], dm[:, 1:].ravel()[sel]
    rho = float(np.corrcoef(x, y)[0, 1]) if len(sel) > 1000 and x.std() > 1e-6 and y.std() > 1e-6 else np.nan
    return std, rho


def _fill(arr, ok):
    """frames without a value take the nearest frame that has one."""
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return arr, False
    for i in np.where(~ok)[0]:
        arr[i] = arr[idx[np.argmin(np.abs(idx - i))]]
    return arr, True


def regrain_frames(images, plates, strength=1.0, flat_threshold=0.03, grain_size=0.0, mono_share=0.6,
                   temporal_smooth=9, seed=0, on_frame=None, out=None):
    """images: (N,H,W,3) render, float 0..1. plates: (M,H',W',3) - frame i uses plate min(i, M-1), same size.
    grain_size 0 = auto (measured). on_frame(step) is called from the calling thread, 2N steps.
    Returns (regrained images, info dict)."""
    n, h, w = images.shape[:3]
    check_same("plate", (h, w), plates.shape[1:3])
    P = np.zeros((n, BANDS, 3), np.float32)
    R = np.zeros_like(P)
    RHO = np.full(n, np.nan)
    PT = np.zeros_like(P)
    RT = np.zeros_like(P)
    RHOT = np.full(n, np.nan)
    okP = np.zeros(n, bool)
    okR = np.zeros(n, bool)

    def meas(i):
        pi = plates[min(i, len(plates) - 1)]
        p, rho = measure(pi, flat_threshold)
        r, _ = measure(images[i], flat_threshold)
        pt = rt = None
        rhot = np.nan
        if n > 1 and (i % TEMPORAL_EVERY == 0 or i == n - 1):
            j = i + 1 if i + 1 < n else i - 1
            pj = plates[min(j, len(plates) - 1)]
            if len(plates) > 1:
                pt, rhot = measure_temporal(pi, pj, flat_threshold)
            rt, _ = measure_temporal(images[i], images[j], flat_threshold)
        return i, p, r, rho, pt, rt, rhot

    with ThreadPoolExecutor(WORKERS) as ex:
        for i, p, r, rho, pt, rt, rhot in ex.map(meas, range(n)):
            P[i], R[i], RHO[i], RHOT[i] = p, r, rho, rhot
            if pt is not None:
                PT[i], okP[i] = pt, True
            if rt is not None:
                RT[i], okR[i] = rt, True
            if on_frame:
                on_frame(i)
    # grain = what changes from frame to frame. Static texture / compression on 'flat' areas is not grain:
    # the plate counts with the smaller of the two measurements (never more than the spatial one),
    # the render with its frame-to-frame value (its static AI texture is not grain either).
    PT, has_pt = _fill(PT, okP)
    RT, has_rt = _fill(RT, okR)
    mode = "temporal" if has_pt else "spatial"
    if has_pt:
        P = np.minimum(P, PT)
        RHO = np.where(np.isfinite(RHOT), RHOT, RHO)
    if has_rt:
        R = RT
    if temporal_smooth > 1 and n > 1:
        k = temporal_smooth // 2
        P = np.stack([P[max(0, i - k):i + k + 1].mean(0) for i in range(n)])
        R = np.stack([R[max(0, i - k):i + k + 1].mean(0) for i in range(n)])
    if grain_size > 0:
        sig = float(grain_size)
    else:
        good = RHO[np.isfinite(RHO)]
        sig = float(np.clip(sigma_from_rho(float(np.median(good))), 0.3, AUTO_SIGMA_MAX)) if len(good) else 0.4
    gain = min(MAX_GAIN, 1.0 / max(hp_ratio(sig), 1e-6))   # measured high-pass std -> full grain std
    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    add = np.nan_to_num(np.sqrt(np.clip(P ** 2 - R ** 2, 0, None)) * strength * gain, nan=0.0, posinf=0.0, neginf=0.0)  # (n,BANDS,3) full grain std to add
    centers = (np.arange(BANDS) + 0.5) / BANDS
    lv = np.linspace(0, 1, 256)
    if out is None:
        out = np.empty(images.shape, np.float32)

    def apply(i):
        img = np.asarray(images[i], np.float32)
        lut = np.stack([np.interp(lv, centers, add[i][:, c]) for c in range(3)], -1).astype(np.float32)  # (256,3)
        luma = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        amp = lut[np.clip(luma * 255 + 0.5, 0, 255).astype(np.uint8)]          # per-pixel grain std
        g = make_grain((h, w), sig, np.random.default_rng([int(seed), i]), mono_share)
        g *= amp
        g += img
        np.clip(g, 0, 1, out=out[i])
        return i

    with ThreadPoolExecutor(WORKERS) as ex:
        for i in ex.map(apply, range(n)):
            if on_frame:
                on_frame(n + i)
    info = {'grain_sigma_px': sig, 'gain': gain, 'mode': mode, 'plate_noise_255': float(P.mean() * 255),
            'render_noise_255': float(R.mean() * 255), 'added_255': float(add.mean() * 255)}
    return out, info


class Regrain:
    """Put the plate's grain on the whole render (after Grade Match / Plate Align, before the comp)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The render (after Grade Match / Plate Align)."}),
                "plate": ("IMAGE", {"tooltip": "Original plate, same size as the render (Plate Align 'plate (1:1)' in front). Not resized. Frame i uses plate frame i (last frame repeated)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "1 = as much grain as the plate. Only the part the render is missing is added. Safe range 0.7-1."}),
                "flat_threshold": ("FLOAT", {"default": 0.03, "min": 0.005, "max": 0.3, "step": 0.005, "tooltip": "Grain is measured only where the image is flat (gradient below this). Lower = stricter, higher = more pixels but texture can count as grain."}),
                "grain_size": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05, "tooltip": "Grain size in pixels (blur sigma). 0 = measured from the plate (max 2 px)."}),
                "mono_share": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Share of the grain that is the same in R, G and B (luma grain). 0 = pure colour noise, 1 = pure luma grain."}),
                "temporal_smooth": ("INT", {"default": 9, "min": 1, "max": 99, "step": 2, "tooltip": "Average the measured grain over this many frames (no pumping)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2 ** 31 - 1, "tooltip": "Same seed = same grain. Set the control below to 'fixed' for repeatable results."}),
            },
            "optional": {
                "in_place": ("BOOLEAN", {"default": False, "tooltip": INPLACE_TOOLTIP}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Comp"
    DESCRIPTION = ("Measures the grain of the plate (per channel and brightness, plus grain size) and adds the missing part "
                   "as fresh grain to the whole render. Use after Grade Match / Plate Align, before the comp.")

    def run(self, images, plate, strength, flat_threshold, grain_size, mono_share, temporal_smooth, seed, in_place=False):
        imgs = rgb(images)
        pl = rgb(plate)
        n = len(imgs)
        buf = inplace_buffer(in_place, images, imgs)   # every frame is measured first, then grained frame by frame
        out, inf = regrain_frames(imgs, pl, strength, flat_threshold, grain_size, mono_share, temporal_smooth, seed,
                                  progress(2 * n), out=buf)
        info = (f"{n} frames · grain measured {inf['mode']} · size {inf['grain_sigma_px']:.2f} px · plate grain {inf['plate_noise_255']:.2f} · "
                f"render grain {inf['render_noise_255']:.2f} · added {inf['added_255']:.2f} (std, 0-255, x{inf['gain']:.2f} "
                f"for the grain the high-pass misses){inplace_info(in_place, buf)}")
        return (images if buf is not None else torch.from_numpy(out), info)


NODE_CLASS_MAPPINGS = {"MickmumpitzRegrain": Regrain}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzRegrain": "Regrain"}
