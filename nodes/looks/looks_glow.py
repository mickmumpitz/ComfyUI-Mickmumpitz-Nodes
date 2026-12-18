"""H3R Looks glow / optical-diffusion family (numpy + OpenCV, scene-linear light).

Everything here works on a scene-linear estimate of the plate (the neutral filmic tonescale of looks_core inverted:
mid grey 0.18, a clipped white about 5 stops above it), so bright sources carry the energy they would have had in
front of the lens and dominate the scattering, as in a real filter or lens. Thresholds are in stops above mid
grey (like Video Village Scatter). Diffusion filters, the vintage lens glow, veiling glare and phone smudge are
energy-conserving point-spread functions (light is moved, not added): out = x + s * (K * src - src).
Halation, bloom, streaks and ghosts add light (re-exposure / internal reflections), with an optional energy
balance for bloom.

Order follows the light path: filter in front of the lens -> lens (vintage glow, veiling glare, ghosts,
anamorphic streak, fringing) -> sensor / film (CCD bloom, halation) -> generic bloom.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

GREY = 0.18

# halation radius as a fraction of the frame width: the halo has a roughly constant size on the film
# (light reflected from the base over the base thickness), so smaller gauges show it larger in the picture.
GAUGE_RADIUS = {"65mm": 0.004, "35mm": 0.0075, "16mm": 0.015, "super8": 0.028}

# diffusion filters: scatter fraction per grade, kernel sigmas (fraction of width) and weights, the source
# threshold (None = all light scatters, so shadows lift; a value in stops = only light above it scatters,
# so blacks stay black), veiling share (very wide part) and tint of the scattered light.
GRADES = {"1/8": 0.125, "1/4": 0.25, "1/2": 0.5, "1": 1.0, "2": 2.0}
FILTERS = {
    # white particles scatter everything: soft detail, lower contrast, lifted milky shadows, glow on lights
    "pro_mist": dict(s=0.42, sigmas=[0.0025, 0.009, 0.03, 0.09], weights=[0.25, 0.3, 0.27, 0.18], thr=None,
                     tint=[1.0, 0.99, 0.97], exp=0.6),
    # black particles absorb part of the scatter: same halation around sources, much less veil, blacks kept
    "black_pro_mist": dict(s=0.36, sigmas=[0.002, 0.007, 0.024, 0.06], weights=[0.3, 0.33, 0.25, 0.12], thr=0.5,
                           tint=[1.0, 0.97, 0.92], exp=0.55),
    # glass with fine reflective inclusions: mild diffusion plus sparkle / short rays on speculars
    "glimmerglass": dict(s=0.20, sigmas=[0.0015, 0.005, 0.016], weights=[0.4, 0.4, 0.2], thr=0.0,
                         tint=[1.0, 1.0, 1.0], exp=0.55, sparkle=2.5),
    # CineStill CineBloom: glow around highlights like an old poorly coated lens, warm, wider than Black Pro-Mist
    "cinebloom": dict(s=0.40, sigmas=[0.004, 0.013, 0.04, 0.1], weights=[0.25, 0.35, 0.27, 0.13], thr=0.0,
                      tint=[1.0, 0.94, 0.86], exp=0.6, veil_all=0.18),
    # Schneider Hollywood Black Magic: very fine, mostly skin / detail softening, little flare
    "hollywood_black_magic": dict(s=0.24, sigmas=[0.0012, 0.0035, 0.01], weights=[0.5, 0.35, 0.15], thr=None,
                                  tint=[1.0, 0.99, 0.97], exp=0.6),
}

GLOW_DEFAULTS = dict(
    enabled=False, threshold_offset=0.0, radius_mult=1.0,
    # film halation
    halation=0.0, halation_gauge="35mm", halation_threshold=2.0, halation_hue=0.35, halation_spill=0.7,
    halation_remjet=False,
    # diffusion filter
    diffusion="none", diffusion_grade="1/4", diffusion_amount=0.0,
    # multi-scale bloom
    bloom=0.0, bloom_threshold=1.5, bloom_knee=1.0, bloom_radius=0.012, bloom_levels=6, bloom_falloff=0.7,
    bloom_tint=[1.0, 1.0, 1.0], bloom_conserve=0.5,
    # anamorphic streak
    streak=0.0, streak_threshold=3.0, streak_length=0.35, streak_tint=[0.45, 0.7, 1.0],
    # lens ghosts + veiling glare
    ghosts=0.0, ghost_threshold=3.0, veil=0.0, veil_threshold=2.0,
    # vintage lens (spherical aberration glow) + purple fringing + lateral CA
    vintage=0.0, vintage_radius=0.006, fringe=0.0, ca=0.0,
    # phone smudge (greasy front element), camcorder CCD bloom
    smudge=0.0, smudge_threshold=1.5, smudge_radius=0.12, smudge_streak=0.05,
    ccd_bloom=0.0, ccd_threshold=2.6,
)
GLOW_AMOUNTS = {k: 0.0 for k in ["halation", "diffusion_amount", "bloom", "streak", "ghosts", "veil", "vintage",
                                 "fringe", "ca", "smudge", "ccd_bloom"]}

GLOW_PRESETS = {
    "35mm halation": dict(halation=1.0, halation_gauge="35mm"),
    "16mm halation": dict(halation=1.0, halation_gauge="16mm", halation_threshold=1.8),
    "Super 8 halation": dict(halation=1.0, halation_gauge="super8", halation_threshold=1.6, bloom=0.25,
                             bloom_tint=[1.0, 0.9, 0.8]),
    "CineStill 800T (remjet removed)": dict(halation=1.0, halation_remjet=True, halation_gauge="35mm",
                                            halation_threshold=1.5, halation_hue=0.25),
    "1/8 Black Pro-Mist": dict(diffusion="black_pro_mist", diffusion_grade="1/8", diffusion_amount=1.0),
    "1/4 Black Pro-Mist": dict(diffusion="black_pro_mist", diffusion_grade="1/4", diffusion_amount=1.0),
    "1/2 Pro-Mist dreamy": dict(diffusion="pro_mist", diffusion_grade="1/2", diffusion_amount=1.0),
    "1/4 Glimmerglass": dict(diffusion="glimmerglass", diffusion_grade="1/4", diffusion_amount=1.0),
    "1/4 CineBloom": dict(diffusion="cinebloom", diffusion_grade="1/4", diffusion_amount=1.0),
    "1/4 Hollywood Black Magic": dict(diffusion="hollywood_black_magic", diffusion_grade="1/4", diffusion_amount=1.0),
    "Bloom soft (multi-scale)": dict(bloom=1.0, bloom_threshold=1.5),
    "Bloom warm": dict(bloom=1.0, bloom_threshold=1.2, bloom_tint=[1.0, 0.82, 0.62]),
    "Anamorphic streak blue": dict(streak=1.0, streak_tint=[0.45, 0.7, 1.0], veil=0.3, ghosts=0.4),
    "Anamorphic streak amber": dict(streak=1.0, streak_tint=[1.0, 0.68, 0.32], veil=0.3),
    "Lens ghosts + veiling glare": dict(ghosts=1.0, veil=1.0),
    "Vintage lens glow": dict(vintage=1.0, veil=0.4, fringe=0.5, ca=0.6),
    "Phone smudge": dict(smudge=1.0, ghosts=0.35),
    "Camcorder CCD bloom": dict(ccd_bloom=1.0, veil=0.4, fringe=0.4),
}
GLOW_PRESET_NAMES = list(GLOW_PRESETS)


def _blur(img, sigma):
    """Gaussian blur; large sigmas run on a downsampled copy (sigma stays >= 3 px there)."""
    if sigma < 0.4:
        return img
    h, w = img.shape[:2]
    f = 1
    while sigma / (f * 2) >= 3.0 and min(h, w) // (f * 2) >= 8:
        f *= 2
    if f > 1:
        small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def _knee(x, thr, knee):
    """Soft-knee threshold (quadratic knee around thr), on the max channel; returns the part of x above it."""
    br = (0.8 * _luma(x) + 0.2 * x.max(-1)) if x.ndim == 3 else x
    k = max(knee, 1e-6)
    soft = np.clip(br - thr + k, 0, 2 * k)
    soft = soft * soft / (4 * k)
    c = np.maximum(soft, br - thr) / np.maximum(br, 1e-6)
    c = np.clip(c, 0, 1)
    return x * (c[..., None] if x.ndim == 3 else c)


def _stops(st):
    return GREY * 2.0 ** st


def _luma(x):
    return x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def _smooth(seed, key, t, hz):
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, sum(map(ord, key))])
    return sum(np.sin(2 * math.pi * hz * rng.uniform(0.7, 1.4) * (k + 1) * t + rng.uniform(0, 6.28)) / (k + 1)
               for k in range(3)) / 1.2


class GlowFX:
    def __init__(self, p: dict, W: int, H: int, seed: int, tonescale=None, to_lin=None, to_srgb=None):
        self.p = dict(GLOW_DEFAULTS)
        self.p.update(p)
        self.W, self.H, self.seed = W, H, int(seed)
        self.ts, self.to_lin, self.to_srgb = tonescale, to_lin, to_srgb
        self.rm = float(self.p["radius_mult"])
        self.off = float(self.p["threshold_offset"])
        self._star = None
        self._streak_ang = float(np.random.default_rng([self.seed, 7]).uniform(-35, 35))

    # ----------------------------------------------------------------- helpers
    def _psf(self, src, sigmas, weights):
        acc = np.zeros_like(src)
        tot = float(sum(weights))
        for s, w in zip(sigmas, weights):
            acc += _blur(src, s * self.W * self.rm) * (w / tot)
        return acc

    def _scatter(self, x, src, s, sigmas, weights, tint=(1, 1, 1)):
        """Energy-conserving scatter: a fraction s of src is spread by the PSF."""
        k = self._psf(src, sigmas, weights)
        return x + s * (k * np.asarray(tint, np.float32) - src)

    # ----------------------------------------------------------------- stages
    def diffusion(self, x, t):
        p = self.p
        name = p["diffusion"]
        if name in ("", "none") or p["diffusion_amount"] <= 0 or name not in FILTERS:
            return x
        f = FILTERS[name]
        g = GRADES.get(str(p["diffusion_grade"]), 0.25)
        s = f["s"] * (g ** f["exp"]) * p["diffusion_amount"]
        rs = 0.75 + 0.25 * min(g, 2.0) ** 0.5           # stronger grades also spread a little wider
        sig = [v * rs for v in f["sigmas"]]
        if f["thr"] is None:
            src = x
        else:
            thr = _stops(f["thr"] + self.off)
            src = _knee(x, thr, thr * 0.75)
        out = self._scatter(x, src, s, sig, f["weights"], f["tint"])
        if f.get("veil_all"):
            out = self._scatter(out, x, s * f["veil_all"], [0.06, 0.15], [0.6, 0.4], f["tint"])
        if f.get("sparkle"):
            out = self.sparkle(out, x, s * 1.8 * f["sparkle"], t)
        return out

    def sparkle(self, out, x, a, t):
        """Glimmerglass: thin short rays from specular points (fixed inclusion pattern, slight twinkle)."""
        thr = _stops(2.4 + self.off)
        src = _knee(x, thr, thr * 0.5)
        if src.max() <= 0:
            return out
        f = 2
        L = max(5, int(0.018 * self.W * self.rm / f) | 1)
        if self._star is None:
            rng = np.random.default_rng([self.seed, 11])
            self._star = [(float(rng.uniform(0, 180)), float(rng.uniform(0.5, 1.0))) for _ in range(5)]
        ker = np.zeros((L, L), np.float32)
        c = L // 2
        tw = 4.0 * _smooth(self.seed, "twinkle", t, 0.6)
        for ang, wgt in self._star:
            a_ = math.radians(ang + tw)
            for r in range(1, c + 1):
                v = wgt * math.exp(-3.0 * r / c)
                for sgn in (1, -1):
                    xx = int(round(c + sgn * r * math.cos(a_)))
                    yy = int(round(c + sgn * r * math.sin(a_)))
                    ker[yy, xx] += v
        ker[c, c] += 0.5
        ker /= ker.sum()
        h, w = x.shape[:2]
        small = cv2.resize(src, (w // f, h // f), interpolation=cv2.INTER_AREA)
        rays = cv2.filter2D(small, -1, ker, borderType=cv2.BORDER_CONSTANT)
        rays = cv2.resize(rays, (w, h), interpolation=cv2.INTER_LINEAR)
        return out + a * (rays - src)

    def vintage(self, x):
        """Spherical aberration of an old uncoated / single-coated lens: every point gets a soft halo
        (energy-conserving), which shows as glowing highlights and lower micro-contrast."""
        p = self.p
        if p["vintage"] <= 0:
            return x
        r = p["vintage_radius"]
        s = 0.32 * p["vintage"]
        return self._scatter(x, x, s, [r * 0.4, r, r * 2.5], [0.35, 0.4, 0.25], [1.0, 0.98, 0.95])

    def veil(self, x):
        """Veiling glare: a very wide share of the light from bright sources lifts the blacks around them."""
        p = self.p
        if p["veil"] <= 0:
            return x
        thr = _stops(p["veil_threshold"] + self.off)
        src = _knee(x, thr, thr)
        return self._scatter(x, src, 0.10 * p["veil"], [0.05, 0.14, 0.35], [0.35, 0.4, 0.25])

    def smudge(self, x):
        """Phone lens smudge: wide, streaked veiling glow from everything bright (energy-conserving)."""
        p = self.p
        if p["smudge"] <= 0:
            return x
        thr = _stops(p["smudge_threshold"] + self.off)
        src = _knee(x, thr, thr)
        r = p["smudge_radius"] * self.rm
        glow = _blur(src, r * self.W) * 0.65
        if p["smudge_streak"] > 0:
            f = 8
            h, w = x.shape[:2]
            small = cv2.resize(src, (max(2, w // f), max(2, h // f)), interpolation=cv2.INTER_AREA)
            Ls = max(3, int(p["smudge_streak"] * self.rm * w / f) | 1)
            ker = np.zeros((Ls, Ls), np.float32)
            cv2.line(ker, (0, Ls // 2), (Ls - 1, Ls // 2), 1.0, 1)
            M = cv2.getRotationMatrix2D((Ls / 2 - 0.5, Ls / 2 - 0.5), self._streak_ang, 1.0)
            ker = cv2.warpAffine(ker, M, (Ls, Ls))
            ker /= max(ker.sum(), 1e-6)
            st = cv2.filter2D(cv2.GaussianBlur(small, (0, 0), 1.5), -1, ker, borderType=cv2.BORDER_REFLECT)
            glow = glow + 0.35 * cv2.resize(st, (w, h), interpolation=cv2.INTER_LINEAR)
        s = 0.16 * p["smudge"]
        return x + s * (glow * np.array([1.0, 0.94, 0.86], np.float32) - src)

    def ghosts(self, x):
        """Internal reflections: aperture-shaped, tinted copies of compact bright sources mirrored through the
        optical centre at different scales."""
        p = self.p
        if p["ghosts"] <= 0:
            return x
        thr = _stops(p["ghost_threshold"] + self.off)
        src = self._points(_knee(x, thr, thr * 0.5), 0.03)
        if src.max() <= 0:
            return x
        f = 4
        h, w = x.shape[:2]
        sw, sh = max(2, w // f), max(2, h // f)
        small = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        cx, cy = (sw - 1) / 2, (sh - 1) / 2
        acc = np.zeros_like(small)
        for k, size, tint, gain in ((-0.55, 0.012, (0.5, 1.0, 0.6), 0.8), (-1.25, 0.03, (0.8, 0.55, 1.0), 0.45),
                                    (0.35, 0.02, (1.0, 0.8, 0.45), 0.35), (-2.1, 0.05, (0.45, 0.75, 1.0), 0.25)):
            M = np.array([[k, 0, cx * (1 - k)], [0, k, cy * (1 - k)]], np.float32)
            g = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            r = max(1, int(size * sw * self.rm))
            disc = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
            cv2.circle(disc, (r, r), r, 1.0, -1, cv2.LINE_AA)
            disc /= disc.sum()
            g = cv2.filter2D(g, -1, disc, borderType=cv2.BORDER_CONSTANT)
            acc += g * np.array(tint, np.float32) * gain / max(1.0, abs(k))
        acc = cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)
        return x + 0.08 * p["ghosts"] * acc

    def _points(self, src, frac=0.02):
        """Keep compact sources (lamps, glints), suppress large bright areas (sky): a soft top-hat."""
        bg = _blur(src, frac * self.W)
        return np.maximum(src - 0.92 * bg, 0)

    def streak(self, x):
        """Anamorphic streak: the cylindrical front element spreads bright points into a long horizontal line."""
        p = self.p
        if p["streak"] <= 0:
            return x
        thr = _stops(p["streak_threshold"] + self.off)
        src = self._points(_knee(x, thr, thr * 0.5))
        if src.max() <= 0:
            return x
        h, w = x.shape[:2]
        f = 2
        small = cv2.resize(src, (w // f, h // f), interpolation=cv2.INTER_AREA)
        L = p["streak_length"] * self.rm * (w // f)
        acc = np.zeros_like(small)
        for frac, wt in ((0.04, 0.45), (0.15, 0.32), (0.45, 0.23)):   # exponential-ish falloff along the line
            s = max(1.0, frac * L)
            k = int(s * 3) * 2 + 1
            acc += cv2.GaussianBlur(small, (k, 1), sigmaX=s, sigmaY=1e-6) * wt
        acc = cv2.GaussianBlur(acc, (1, 3), sigmaX=1e-6, sigmaY=0.7)
        acc = cv2.resize(acc, (w, h), interpolation=cv2.INTER_LINEAR)
        lum = _luma(acc)[..., None]
        return x + 0.7 * p["streak"] * lum * np.array(p["streak_tint"], np.float32)

    def fringe_ca(self, x):
        p = self.p
        out = x
        if p["ca"] > 0:
            o2 = out.copy()
            cx, cy = (self.W - 1) / 2, (self.H - 1) / 2
            for ch, sgn in ((0, 1), (2, -1)):
                s = 1 + sgn * 0.0012 * p["ca"]
                M = np.array([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]], np.float32)
                o2[..., ch] = cv2.warpAffine(out[..., ch], M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REFLECT)
            out = o2
        if p["fringe"] > 0:
            # purple fringing: longitudinal CA / sensor blooming on the dark side of very bright edges
            thr = _stops(2.5 + self.off)
            hm = np.clip(_luma(_knee(out, thr, thr * 0.5)) / (thr * 2), 0, 1)
            spread = _blur(hm, max(1.0, 1.6 * self.W / 1920 * self.rm))
            fr = np.clip(spread - hm, 0, 1)[..., None]
            out = out + 0.5 * p["fringe"] * fr * np.array([0.35, 0.02, 0.6], np.float32)
        return out

    def ccd_bloom(self, x):
        """CCD blooming: charge overflows from saturated photosites, mostly along the column."""
        p = self.p
        if p["ccd_bloom"] <= 0:
            return x
        thr = _stops(p["ccd_threshold"] + self.off)
        src = _knee(x, thr, thr * 0.4)
        if src.max() <= 0:
            return x
        k = self.W / 1920 * self.rm
        v = cv2.GaussianBlur(src, (0, 0), sigmaX=max(0.6, 1.5 * k), sigmaY=max(1.0, 7.0 * k))
        r = _blur(src, 4.0 * k)
        return x + 0.6 * p["ccd_bloom"] * (0.6 * v + 0.4 * r)

    def halation(self, x):
        """Film halation: light passing the emulsion reflects off the base (no or a leaky anti-halation layer)
        and re-exposes the red layer first (red halo); very bright sources also reach green (orange core)."""
        p = self.p
        if p["halation"] <= 0:
            return x
        remjet = bool(p["halation_remjet"]) if not isinstance(p["halation_remjet"], str) else \
            p["halation_remjet"].lower() in ("1", "true", "yes")
        r = GAUGE_RADIUS.get(str(p["halation_gauge"]).lower().replace(" ", ""), 0.0075) * self.W * self.rm
        thr = _stops(p["halation_threshold"] + self.off - (0.7 if remjet else 0.0))
        src = _knee(x, thr, thr * 0.6)
        e = 0.8 * src[..., 0] + 0.2 * src[..., 1]
        if remjet:   # no anti-halation backing at all: a wide, strong red ring
            red = 0.35 * _blur(e, r * 0.6) + 0.4 * _blur(e, r * 1.8) + 0.25 * _blur(e, r * 4.0)
            gain = 2.3
        else:
            red = 0.6 * _blur(e, r * 0.5) + 0.4 * _blur(e, r * 1.5)
            gain = 1.0
        hi = _knee(x, thr * 4, thr * 2)
        eg = 0.5 * hi[..., 0] + 0.5 * hi[..., 1]
        grn = _blur(eg, r * 0.45)
        sp = float(p["halation_spill"])
        red = np.maximum(red - sp * e, 0)
        grn = np.maximum(grn - sp * eg, 0)
        a = 0.55 * p["halation"] * gain
        out = x.copy()
        out[..., 0] += a * red
        out[..., 1] += a * (p["halation_hue"] * grn + 0.06 * red)
        out[..., 2] += a * 0.02 * red
        return out

    def bloom(self, x):
        """Multi-scale bloom with a soft knee: a pyramid of blurs, each level wider and weaker."""
        p = self.p
        if p["bloom"] <= 0:
            return x
        thr = _stops(p["bloom_threshold"] + self.off)
        src = _knee(x, thr, thr * max(0.05, p["bloom_knee"]) * 0.5)
        if src.max() <= 0:
            return x
        n = int(p["bloom_levels"])
        ws = [p["bloom_falloff"] ** i for i in range(n)]
        sig = [p["bloom_radius"] * (2.0 ** i) for i in range(n)]
        g = self._psf(src, sig, ws)
        a = 0.5 * p["bloom"]
        return x + a * (g * np.array(p["bloom_tint"], np.float32) - p["bloom_conserve"] * src)

    # ----------------------------------------------------------------- run
    def apply_linear(self, x, t=0.0, i=0):
        x = np.maximum(x, 0).astype(np.float32, copy=False)
        x = self.diffusion(x, t)       # filter in front of the lens
        x = self.vintage(x)            # lens
        x = self.smudge(x)
        x = self.veil(x)
        x = self.ghosts(x)
        x = self.streak(x)
        x = self.fringe_ca(x)
        x = self.ccd_bloom(x)          # sensor / film
        x = self.halation(x)
        x = self.bloom(x)
        return np.maximum(x, 0)

    def _scene(self, d):
        Y = np.clip(_luma(d), 1e-5, 1.0)
        return d * (self.ts.inv(Y, cap=self.ts.xw) / Y)[..., None]

    def _display(self, x):
        Y = np.maximum(_luma(x), 1e-6)
        out = x * (self.ts.fwd(Y) / Y)[..., None]
        # out-of-gamut / over-white: roll towards white instead of clipping channels apart
        m = out.max(-1, keepdims=True)
        over = np.clip(m - 1.0, 0, None)
        out = np.where(m > 1.0, out / m + (1 - out / m) * np.clip(over, 0, 1), out)
        return np.clip(out, 0, 1)

    def apply_display(self, img, t=0.0, i=0):
        d = self.to_lin(img)
        x = self._scene(d)
        x = self.apply_linear(x, t, i)
        return self.to_srgb(self._display(x))

    def apply_delta(self, x, d, t=0.0, i=0):
        """For the cinema chain, whose own scene estimate is per channel: run the glow on the luminance-based
        estimate of the same display-linear frame d and add the change in light to x."""
        xl = self._scene(d)
        y = self.apply_linear(xl, t, i)
        return np.maximum(x + (y - xl), 0)
