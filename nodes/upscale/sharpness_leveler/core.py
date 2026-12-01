"""Sharpness Leveler: evens out frame-to-frame sharpness pulsing after AI upscaling.

Same math as the leveler used for the stabilized clips in the Mickmumpitz upscaler benchmark film
(03_TOOLS/stabilizer_v01/stab_common.py, fix_level_stream). Works on a brightness picture (H, W float32, 0..1).

Each picture is split into two fine bands (about 0-1.5 px and 1.5-4 px at 4K). Per band and per place, the strength
of the detail (local rms over about 24 px) is compared with the median of the 2*window+1 pictures around it, and the
band is turned up or down so that its strength matches that median. No picture is ever mixed with another, so it
cannot ghost; the texture stays each picture's own.
"""
import cv2
import numpy as np

# The film's settings (stab_final.py: fix_level_stream(..., k=longest side / 3840, mode="both"), other values default)
DEFAULTS = dict(mode="both", window=3, min_gain=0.6, max_gain=1.4)
BANDS = ((0.0, 1.5), (1.5, 4.0))   # fine bands, px at 4K
STRENGTH_PX = 24.0                  # area over which the detail strength is measured, px at 4K
GRID = 8                            # the strength map is kept at 1/8 size
REFERENCE_SIDE = 3840.0             # all sizes above are for a 4K picture; other sizes scale with the longest side


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT)


def level(get, n, put, k=1.0, mode="both", tw=3, S=STRENGTH_PX, bands=BANDS, gmin=0.6, gmax=1.4, ds=GRID, q=0.5,
          progress=None):
    """get(i) -> brightness picture i (H, W float32 0..1); put(i, picture) is called in order 0..n-1.
    k: size scale (longest side / 3840). mode "down": only turns detail down; "both": also lifts soft pictures.
    Two passes over the clip, one picture in memory at a time (plus a small 1/8-size strength map per picture)."""
    H, W = get(0).shape
    def small(e):
        return cv2.resize(e, (W // ds, H // ds), interpolation=cv2.INTER_AREA)

    def split(y):
        out = []
        for lo, hi in bands:
            a = y if lo <= 0 else _blur(y, lo * k)
            out.append(a - _blur(y, hi * k))
        return out

    E = np.zeros((len(bands), n, H // ds, W // ds), np.float32)
    for t in range(n):
        for b, d in enumerate(split(get(t))):
            E[b, t] = np.sqrt(np.maximum(small(_blur(d * d, S * k)), 0))
        if progress:
            progress(t + 1, 2 * n)
    for t in range(n):
        lo, hi = max(0, t - tw), min(n, t + tw + 1)
        y0 = get(t)
        y = y0.copy()
        for b, d in enumerate(split(y0)):
            T = np.median(E[b, lo:hi], axis=0) if q == 0.5 else np.quantile(E[b, lo:hi], q, axis=0)
            g = (T + 1e-5) / (E[b, t] + 1e-5)
            g = np.clip(g, gmin, 1.0 if mode == "down" else gmax)
            g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
            y += (g - 1) * d
        put(t, y)
        if progress:
            progress(n + t + 1, 2 * n)
