"""H3R Looks engine: phone video, VHS / Hi8 and cinema-camera looks for frame sequences (numpy + OpenCV).

No ComfyUI or torch import here; nodes.py wraps this for ComfyUI and the test harness calls it directly.

    from looks_core import build_config, run_look
    cfg = build_config("Phone | iPhone indoor-night", strength=1.0, groups={"glow": 0.5}, overrides="phone_tone.ltm=0.1")
    out_u8, fps_out, info = run_look(frames_float_rgb, cfg, seed=1, fps_in=24.0)

frames: float32 array (N, H, W, 3) in 0..1 (display-referred Rec709 / sRGB, like a ComfyUI IMAGE batch).
Returns uint8 (M, H', W', 3), the output fps (cadence may change it: 30 for phones, 30i for tape) and an info dict.

Temporal design: every random quantity is drawn from a generator seeded by (seed, stage key, sample index), so
grain and noise are new each frame and identical between runs; shake, weave, drift, tracking and AE are smooth
seeded curves of time in seconds (sums of sines), so they do not depend on the batch length.
"""
from __future__ import annotations

import copy
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zlib

import cv2
import numpy as np

try:
    from .looks_presets import DEFAULTS, PRESETS, AMOUNTS, GROUPS, STAGE_ORDER
except ImportError:  # imported as a plain module (harness / CLI)
    from looks_presets import DEFAULTS, PRESETS, AMOUNTS, GROUPS, STAGE_ORDER

# --------------------------------------------------------------------------------------------- small helpers


def _key(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0x7FFFFFFF


def frame_rng(seed: int, key: str, i: int) -> np.random.Generator:
    return np.random.default_rng([int(seed) & 0x7FFFFFFF, _key(key), int(i) & 0x7FFFFFFF])


def smooth_curve(seed: int, key: str, t, hz: float, n: int = 4):
    """Zero-mean, roughly unit-RMS smooth random signal of time t (seconds), energy around `hz` and above."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, _key(key)])
    t = np.asarray(t, np.float64)
    y = np.zeros_like(t)
    tot = 0.0
    for i in range(n):
        f = hz * (1.0 + 0.85 * i) * rng.uniform(0.75, 1.3)
        a = 1.0 / (1.0 + i)
        y = y + a * np.sin(2 * math.pi * f * t + rng.uniform(0, 2 * math.pi))
        tot += a * a
    return y / math.sqrt(tot / 2.0)


def events(seed: int, key: str, duration: float, rate_per_s: float, min_gap: float = 0.0):
    """Deterministic Poisson event times in [0, duration)."""
    if rate_per_s <= 0:
        return []
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, _key(key)])
    t, out = 0.0, []
    while True:
        t += rng.exponential(1.0 / rate_per_s) + min_gap
        if t >= duration:
            return out
        out.append(t)


def luma(img):
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def big_blur(img, sigma: float):
    if sigma < 0.3:
        return img
    f = int(max(1, sigma // 4))
    if f > 1:
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(2, w // f), max(2, h // f)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / f)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def hblur(img, sigma: float):
    """Horizontal-only Gaussian (along the scan line)."""
    if sigma < 0.2:
        return img
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(img, (k, 1), sigmaX=sigma, sigmaY=1e-6)


def srgb_to_lin(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def skin_mask(img):
    """Soft skin likelihood (0..1) from YCrCb; covers light to deep skin, also catches some orange fabric."""
    ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    m = np.exp(-((cr - 0.59) / 0.055) ** 2 - ((cb - 0.44) / 0.06) ** 2)
    m *= np.clip((y - 0.05) / 0.08, 0, 1) * np.clip((0.97 - y) / 0.1, 0, 1)
    return m.astype(np.float32)


def find_ffmpeg(explicit: str = "") -> str | None:
    cands = [explicit, os.environ.get("H3R_LOOKS_FFMPEG", "")]
    cands.append(os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages", "imageio_ffmpeg",
                              "binaries", "ffmpeg-win-x86_64-v7.1.exe"))
    for c in cands:
        if c and os.path.exists(c):
            return c
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    return shutil.which("ffmpeg")


# --------------------------------------------------------------------------------------------- config


def build_config(preset: str, strength: float = 1.0, groups: dict | None = None, overrides: str = "") -> dict:
    """Merge DEFAULTS + preset, then scale every amount by strength x its group multiplier, then apply
    `overrides` (lines or ';'-separated `stage.param=value`, applied after scaling, i.e. absolute)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {list(PRESETS)}")
    cfg = copy.deepcopy(DEFAULTS)
    pre = PRESETS[preset]
    for stage, vals in pre["stages"].items():
        cfg[stage].update(vals)
        cfg[stage]["enabled"] = vals.get("enabled", True)
    cfg["_preset"] = preset
    cfg["_family"] = pre.get("family", "")
    groups = groups or {}
    for stage, amounts in AMOUNTS.items():
        g = float(groups.get(GROUPS[stage], 1.0))
        s = float(strength) * g
        for k, neutral in amounts.items():
            v = cfg[stage][k]
            cfg[stage][k] = neutral + (v - neutral) * s
    # compression: the amount is the inverse of the bitrate (strength 0.5 = twice the bitrate, 0 = off)
    sc = float(strength) * float(groups.get("compression", 1.0))
    if sc <= 0.02:
        cfg["compression"]["enabled"] = False
    else:
        cfg["compression"]["bitrate_mbps_1080p30"] /= sc
    cfg["_strength"] = strength
    cfg["_groups"] = dict(groups)
    return apply_overrides(cfg, overrides)


def apply_overrides(cfg: dict, overrides: str) -> dict:
    """Absolute `stage.param=value` settings (lines or ';'-separated) on a built config."""
    for line in (overrides or "").replace(";", "\n").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if "." not in k:
            raise ValueError(f"override {k!r}: use stage.param=value")
        st, pk = k.split(".", 1)
        if st not in cfg or not isinstance(cfg[st], dict):
            raise ValueError(f"override {k!r}: unknown stage {st!r} (stages: {STAGE_ORDER})")
        if pk not in cfg[st]:
            raise ValueError(f"override {k!r}: unknown parameter (have {sorted(cfg[st])})")
        cur = cfg[st][pk]
        if isinstance(cur, list):
            cfg[st][pk] = [float(u) for u in v.replace("[", "").replace("]", "").split(",")]
        elif isinstance(cur, bool):
            cfg[st][pk] = v.lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
            cfg[st][pk] = type(cur)(float(v)) if isinstance(cur, int) else float(v)
        else:
            cfg[st][pk] = v
    return cfg


def single_stage_config(stage: str, params: dict, extra_enabled: dict | None = None) -> dict:
    """Config with only `stage` enabled (used by the per-stage nodes)."""
    cfg = copy.deepcopy(DEFAULTS)
    for st in STAGE_ORDER:
        cfg[st]["enabled"] = False
    cfg[stage].update(params)
    cfg[stage]["enabled"] = True
    for st, vals in (extra_enabled or {}).items():
        cfg[st].update(vals)
        cfg[st]["enabled"] = True
    cfg["_preset"] = f"stage:{stage}"
    cfg["_family"] = "custom"
    return cfg


# --------------------------------------------------------------------------------------------- frame sampler


class Sampler:
    """Returns the plate at any time t (s): source frame, blend, or optical-flow interpolation (DIS)."""

    def __init__(self, frames, fps: float, mode: str = "flow"):
        self.f = frames
        self.N = len(frames)
        self.fps = float(fps)
        self.mode = mode
        self.H, self.W = frames.shape[1:3]
        self._gray = {}
        self._flow = {}
        self._dis = None
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.xx, self.yy = xx, yy

    def gray(self, i):
        if i not in self._gray:
            g = cv2.cvtColor((np.clip(self.f[i], 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            self._gray[i] = cv2.resize(g, (self.W // 2, self.H // 2), interpolation=cv2.INTER_AREA)
            if len(self._gray) > 8:
                self._gray.pop(next(iter(self._gray)))
        return self._gray[i]

    def flow(self, i, j):
        key = (i, j)
        if key not in self._flow:
            if self._dis is None:
                self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            fl = self._dis.calc(self.gray(i), self.gray(j), None)
            fl = cv2.resize(fl, (self.W, self.H), interpolation=cv2.INTER_LINEAR) * 2.0
            self._flow[key] = fl
            if len(self._flow) > 6:
                self._flow.pop(next(iter(self._flow)))
        return self._flow[key]

    def index_at(self, t):
        return int(np.clip(round(t * self.fps), 0, self.N - 1))

    def at(self, t: float):
        pos = float(np.clip(t * self.fps, 0, self.N - 1))
        i = int(math.floor(pos))
        a = pos - i
        if i >= self.N - 1 or a < 0.02:
            return self.f[min(i, self.N - 1)]
        if a > 0.98:
            return self.f[i + 1]
        if self.mode == "dup":
            return self.f[int(round(pos))]
        if self.mode == "blend":
            return self.f[i] * (1 - a) + self.f[i + 1] * a
        fab = self.flow(i, i + 1)
        fba = self.flow(i + 1, i)
        A = cv2.remap(self.f[i], self.xx - a * fab[..., 0], self.yy - a * fab[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)
        B = cv2.remap(self.f[i + 1], self.xx - (1 - a) * fba[..., 0], self.yy - (1 - a) * fba[..., 1],
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return A * (1 - a) + B * a

    def motion_blur(self, img, t, amount: float, samples: int = 7):
        """180-degree-shutter style blur along the local flow (amount 1 = half the frame-to-frame motion)."""
        if amount <= 0 or self.N < 2:
            return img
        i = min(self.index_at(t), self.N - 2)
        fl = self.flow(i, i + 1)
        acc = np.zeros_like(img)
        for s in np.linspace(-0.25, 0.25, samples) * amount:
            acc += cv2.remap(img, self.xx + s * fl[..., 0], self.yy + s * fl[..., 1], cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        return acc / samples


# --------------------------------------------------------------------------------------------- filmic tonescale


class Tonescale:
    """y = s1 * (x / (x + s0))^p, then a toe y^2 (1+t) / (y + t). Grey g_in -> g_out, x_white -> 1 (display linear)."""

    def __init__(self, p: float, x_white: float, toe: float, g_in: float = 0.18, g_out: float = 0.18):
        self.p, self.xw, self.t = float(p), float(x_white), float(max(toe, 1e-5))
        yg = self._untoe(g_out)
        lo, hi = math.log(1e-5), math.log(1e4)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            s0 = math.exp(mid)
            f = self.p * (math.log(g_in / (g_in + s0)) - math.log(self.xw / (self.xw + s0))) - math.log(yg)
            if f > 0:
                lo = mid
            else:
                hi = mid
        self.s0 = math.exp(0.5 * (lo + hi))
        self.s1 = 1.0 / (self.xw / (self.xw + self.s0)) ** self.p

    def _toe(self, y):
        return y * y * (1 + self.t) / (y + self.t)

    def _untoe(self, z):
        t = self.t
        return (z + np.sqrt(z * z + 4 * (1 + t) * z * t)) / (2 * (1 + t))

    def fwd(self, x):
        x = np.maximum(x, 0)
        y = self.s1 * np.power(x / (x + self.s0), self.p)
        return np.clip(self._toe(y), 0, 1).astype(np.float32)

    def inv(self, z, cap: float = 0.0):
        z = np.clip(z, 0, 1)
        y = self._untoe(z)
        u = np.power(np.clip(y / self.s1, 0, 1), 1.0 / self.p)
        u = np.minimum(u, self.xw / (self.xw + self.s0))
        x = self.s0 * u / np.maximum(1 - u, 1e-6)
        if cap > 0:
            x = np.minimum(x, cap)
        return x.astype(np.float32)


# --------------------------------------------------------------------------------------------- the look


class Look:
    def __init__(self, cfg: dict, seed: int, W: int, H: int, fps_sample: float, duration: float):
        self.c = cfg
        self.seed = int(seed)
        self.W, self.H = W, H
        self.k = max(W, H) / 1920.0          # pixel scale against 1080p (all px parameters are at 1080p)
        self.fps = fps_sample
        self.duration = duration
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.xx, self.yy = xx, yy
        cx, cy = (W - 1) / 2, (H - 1) / 2
        self.cx, self.cy = cx, cy
        r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2) / math.sqrt(2)
        self.rnorm = np.clip(r, 0, 1).astype(np.float32)
        self.state = {}
        self.first_face = None
        self.prev_small = None
        self.pan_v = (0.0, 0.0)
        ft = cfg["film_tone"]
        self.ts_neutral = Tonescale(ft["neutral_p"], ft["neutral_white"], ft["neutral_toe"])
        self.ts_look = Tonescale(ft["neutral_p"] * ft["contrast"], ft["neutral_white"] * 2 ** ft["shoulder"],
                                 ft["toe"])
        self._ae = self._build_ae()
        self.gfx = None
        if cfg.get("glowfx", {}).get("enabled"):
            try:
                from .looks_glow import GlowFX
            except ImportError:
                from looks_glow import GlowFX
            self.gfx = GlowFX(cfg["glowfx"], W, H, seed, self.ts_neutral, srgb_to_lin, lin_to_srgb)

    def on(self, st):
        return self.c[st].get("enabled", False)

    # ---------------------------------------------------------------- tracks
    def _build_ae(self):
        e = self.c["exposure"]
        sd = self.seed

        def ev(t):
            v = smooth_curve(sd, "ae", t, e["ae_hz"]) * e["ae_ev"]
            if e["ae_step"] > 0:
                v = np.round(v / e["ae_step"]) * e["ae_step"]
            for j, t0 in enumerate(events(sd, "ae_ev", self.duration, e["ae_events"] / max(self.duration, 1e-3))[:3]):
                sgn = 1.0 if (_key(f"{sd}{j}") % 2) else -1.0
                x = np.clip((t - t0) / max(0.1, e["ae_ramp_s"]), 0, 1)
                v = v + sgn * e["ae_reweight_ev"] * (x * x * (3 - 2 * x))
            return float(v)
        return ev

    # ---------------------------------------------------------------- geometry stages
    def shake_weave(self, img, t, i):
        """Phone EIS float / camcorder handheld / film gate weave + rolling shutter, as one remap."""
        W, H, k, sd = self.W, self.H, self.k, self.seed
        dx = dy = 0.0
        roll = 0.0
        zoom = 1.0
        margin = 0.0
        shear_x = shear_y = 0.0
        if self.on("shake"):
            s = self.c["shake"]
            hz = s["drift_hz"]
            dx += (smooth_curve(sd, "shx", t, hz) * s["drift_px"]) * k
            dy += (smooth_curve(sd, "shy", t, hz * 1.1) * s["drift_px"] * 0.8) * k
            dx += smooth_curve(sd, "trx", t, 6.0, 5) * s["tremor_px"] * k
            dy += smooth_curve(sd, "try", t, 6.5, 5) * s["tremor_px"] * k
            roll += smooth_curve(sd, "roll", t, 0.3) * s["roll_deg"]
            zoom += smooth_curve(sd, "zoom", t, 0.2) * s["zoom"]
            margin = s["margin"]
            # rolling shutter: shake velocity x jello + measured plate pan x readout
            dt = 1.0 / self.fps
            vx = (smooth_curve(sd, "shx", t, hz) - smooth_curve(sd, "shx", t - dt, hz)) * s["drift_px"] * k
            vy = (smooth_curve(sd, "shy", t, hz * 1.1) - smooth_curve(sd, "shy", t - dt, hz * 1.1)) * s["drift_px"] * k
            vx += (smooth_curve(sd, "trx", t, 6.0, 5) - smooth_curve(sd, "trx", t - dt, 6.0, 5)) * s["tremor_px"] * k
            px, py = self.pan_v
            shear_x = vx * s["jello"] + px * s["rs_readout"]
            shear_y = vy * s["jello"] + py * s["rs_readout"]
        if self.on("weave"):
            w = self.c["weave"]
            dx += smooth_curve(sd, "wvx", t, w["hz"]) * w["amp_px"] * k
            dy += smooth_curve(sd, "wvy", t, w["hz"] * 0.8) * w["amp_px"] * 0.6 * k
            r = frame_rng(sd, "wvj", i)
            dx += r.standard_normal() * w["jitter_px"] * k
            dy += r.standard_normal() * w["jitter_px"] * k
            margin = max(margin, w["margin"])
        if abs(dx) < 1e-3 and abs(dy) < 1e-3 and roll == 0 and zoom == 1.0 and margin == 0 and shear_x == 0:
            return img
        rr = math.radians(roll)
        sc = 1.0 / (zoom * (1 + margin))
        cosr, sinr = math.cos(rr) * sc, math.sin(rr) * sc
        x = self.xx - self.cx
        y = self.yy - self.cy
        if shear_x or shear_y:
            rowfrac = self.yy / (H - 1) - 0.5
            x = x + shear_x * rowfrac
            y = y + shear_y * rowfrac
        mapx = cosr * x - sinr * y + self.cx + dx
        mapy = sinr * x + cosr * y + self.cy + dy
        return cv2.remap(img, mapx.astype(np.float32), mapy.astype(np.float32), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)

    def measure_pan(self, img):
        small = cv2.resize(luma(img), (self.W // 8, self.H // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        if self.prev_small is not None and self.prev_small.shape == small.shape:
            (dx, dy), resp = cv2.phaseCorrelate(self.prev_small, small)
            v = (-dx * 8.0, -dy * 8.0) if resp > 0.05 else (0.0, 0.0)
            self.pan_v = (0.5 * self.pan_v[0] + 0.5 * v[0], 0.5 * self.pan_v[1] + 0.5 * v[1])
        self.prev_small = small

    # ---------------------------------------------------------------- exposure / WB / focus
    def exposure(self, img, t, i):
        e = self.c["exposure"]
        g = 2.0 ** self._ae(t)
        out = img * g
        if e["wb_drift"] > 0:
            c = smooth_curve(self.seed, "wb", t, e["wb_hz"]) * e["wb_drift"]
            out = out * np.array([1 + 0.06 * c, 1.0, 1 - 0.06 * c], np.float32)
        if e["face_priority"] > 0:
            small = cv2.resize(np.clip(out, 0, 1), (self.W // 4, self.H // 4), interpolation=cv2.INTER_AREA)
            m = skin_mask(small)
            h, w = m.shape
            yy, xx = np.mgrid[0:h, 0:w]
            m = m * np.exp(-(((xx - w / 2) / (0.45 * w)) ** 2 + ((yy - h * 0.45) / (0.5 * h)) ** 2))
            if m.mean() > 0.01:
                if self.first_face is None:
                    self.first_face = t
                lock = float(np.clip((t - self.first_face) / max(0.05, e["face_lock_s"]), 0, 1))
                fl = float((luma(small) * m).sum() / (m.sum() + 1e-6))
                gain = (e["face_target"] / max(0.05, fl)) ** e["face_priority"]
                gain = float(np.clip(gain, 0.9, 1.18))
                out = out * (1.0 + lock * 0.5 * (gain - 1.0))
        return out

    def focus(self, img, t):
        L = self.c["lens"]
        if L["focus_events"] <= 0:
            return img
        s = 0.0
        for t0 in events(self.seed, "focus", self.duration, L["focus_events"] / max(self.duration, 1e-3), 0.5):
            u = (t - t0) / max(0.1, L["focus_len_s"])
            if 0 <= u <= 1:
                s = max(s, math.sin(math.pi * u) ** 1.5)
        s *= L["focus_sigma"] * self.k
        return cv2.GaussianBlur(img, (0, 0), s) if s > 0.25 else img

    # ---------------------------------------------------------------- lens (display domain, phone / camcorder)
    def lens(self, img):
        L = self.c["lens"]
        out = img
        if L["softness"] > 0 or L["soft_global"] > 0:
            bl = cv2.GaussianBlur(out, (0, 0), max(0.5, 1.6 * self.k))
            w = np.clip(L["soft_global"] + L["softness"] * self.rnorm ** 2 * 1.6, 0, 1)[..., None]
            out = out * (1 - w) + bl * w
        if L["ca"] > 0:
            o2 = out.copy()
            for ch, sgn in ((0, 1), (2, -1)):
                s = 1 + sgn * L["ca"]
                M = np.array([[s, 0, self.cx * (1 - s)], [0, s, self.cy * (1 - s)]], np.float32)
                o2[..., ch] = cv2.warpAffine(out[..., ch], M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REFLECT)
            out = o2
        if L["vignette"] > 0:
            out = out * (1.0 - L["vignette"] * self.rnorm ** 2.2)[..., None]
        return out

    # ---------------------------------------------------------------- phone glow (smudge, bloom, ghost)
    def glow(self, img):
        p, W, H = self.c["glow"], self.W, self.H
        Y = luma(img)
        out = img
        if p["smudge"] > 0:
            lo = np.clip((Y - p["smudge_threshold"]) / max(1e-3, 1 - p["smudge_threshold"]), 0, 1) ** 1.5
            if lo.max() > 0:
                f = 8
                small = cv2.resize(img * lo[..., None], (max(2, W // f), max(2, H // f)), interpolation=cv2.INTER_AREA)
                glow = cv2.GaussianBlur(small, (0, 0), p["smudge_radius"] * W / f)
                if p["streak"] > 0:
                    Ls = max(3, int(p["streak"] * W / f) | 1)
                    ker = np.zeros((Ls, Ls), np.float32)
                    cv2.line(ker, (0, Ls // 2), (Ls - 1, Ls // 2), 1.0, 1)
                    ang = float(np.random.default_rng([self.seed, 7]).uniform(-35, 35))
                    M = cv2.getRotationMatrix2D((Ls / 2 - 0.5, Ls / 2 - 0.5), ang, 1.0)
                    ker = cv2.warpAffine(ker, M, (Ls, Ls))
                    ker /= max(ker.sum(), 1e-6)
                    streak = cv2.filter2D(cv2.GaussianBlur(small, (0, 0), 1.5), -1, ker, borderType=cv2.BORDER_REFLECT)
                    glow = glow * 0.65 + streak * 0.35
                glow = cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR)
                out = out + glow * p["smudge"] * np.array([1.0, 0.92, 0.82], np.float32)
        hi = np.clip((Y - p["bloom_threshold"]) / max(1e-3, 1 - p["bloom_threshold"]), 0, 1)
        if hi.max() <= 0:
            return out
        src = img * hi[..., None]
        if p["bloom"] > 0:
            bloom = big_blur(src, 0.012 * W) * 0.6 + big_blur(src, 0.05 * W) * 0.4
            out = out + bloom * p["bloom"] * np.array([1.0, 0.95, 0.9], np.float32)
        if p["ghost"] > 0:
            m = (hi > 0.2).astype(np.uint8)
            ksz = int(0.03 * W) | 1
            closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
            n, labels, st, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
            keep = np.zeros(n, bool)
            keep[1:] = st[1:, cv2.CC_STAT_AREA] < 0.004 * W * H
            compact = hi * (keep[labels] & (m > 0))
            if compact.max() > 0.05:
                ghost = cv2.flip(img * compact[..., None], -1)
                ghost = cv2.GaussianBlur(ghost, (0, 0), 2.0 * self.k)
                tint = np.array(p["ghost_tint"], np.float32)
                out = out + ghost * p["ghost"] * tint
        return out

    # ---------------------------------------------------------------- phone ISP tone / colour / NR / noise / sharpen
    def phone_tone(self, img):
        p = self.c["phone_tone"]
        if "ptlut" not in self.state:
            x = np.linspace(0, 1, 1024, dtype=np.float32)
            y = x + p["shadow_lift"] * (np.sqrt(x) - x) * (1 - x) ** 2 * 1.6
            y = y - p["highlight_knee"] * np.clip(y - 0.6, 0, 1) ** 2 * 0.9
            y = y + p["contrast"] * np.sin(2 * math.pi * (y - 0.5)) * 0.5
            self.state["ptlut"] = np.clip(y, 0, 1).astype(np.float32)
        lut = self.state["ptlut"]
        if p["ltm"] > 0:
            Y = np.clip(luma(img), 1e-4, None)
            base = big_blur(Y, 0.06 * self.W)
            base_c = 0.45 + (base - 0.45) * (1 - p["ltm"])
            ratio = np.clip((base_c + (Y - base)) / Y, 0.5, 2.0)
            img = img * ratio[..., None]
        Y = np.clip(luma(img), 0, 1)
        y2 = lut[np.clip(Y * 1023, 0, 1023).astype(np.int32)]
        ratio = np.clip(y2 / np.maximum(Y, 1e-3), 0, 4)[..., None]
        out_l = np.clip(img * ratio, 0, 1)
        out_c = lut[np.clip(img * 1023, 0, 1023).astype(np.int32)]
        w = np.clip(1.0 - Y / 0.35, 0, 1)[..., None] * 0.75 + 0.25
        return out_l * (1 - w) + out_c * w

    def phone_color(self, img):
        p = self.c["phone_color"]
        wb = p["wb_warm"]
        out = img * np.array([1 + 0.045 * wb, 1 + 0.005 * wb, 1 - 0.035 * wb], np.float32)
        hsv = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        skin = np.exp(-((h - 22) / 14) ** 2) * np.clip(s * 4, 0, 1)
        green = np.exp(-((h - 110) / 35) ** 2)
        blue = np.exp(-((h - 215) / 30) ** 2)
        h = h + skin * 3.0 * p["skin_warm"]
        s = s * (1 + 0.10 * p["skin_warm"] * skin + p["green_sat"] * green + p["blue_sat"] * blue)
        s = s * (p["saturation"] + (1 - p["saturation"]) * 0.5 * skin)   # skin keeps half of its saturation trim
        s = s * (1 - p["shadow_desat"] * np.clip(1 - v / 0.4, 0, 1) * 0.8)
        s = s * (1 - p["highlight_desat"] * np.clip((v - 0.70) / 0.30, 0, 1) ** 1.5)
        hsv = np.stack([np.mod(h, 360), np.clip(s, 0, 1), v], -1).astype(np.float32)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    def phone_nr(self, img):
        p, k = self.c["phone_nr"], self.k
        out = img
        if p["bilateral"] > 0:
            d = int(5 + 4 * k)
            out = cv2.bilateralFilter(np.ascontiguousarray(out, np.float32), d, 0.035 * p["bilateral"] + 0.01, 3.0 * k)
        if p["chroma_blur"] > 0:
            ycc = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
            sig = p["chroma_blur"] * k
            ycc[..., 1] = cv2.GaussianBlur(ycc[..., 1], (0, 0), sig)
            ycc[..., 2] = cv2.GaussianBlur(ycc[..., 2], (0, 0), sig)
            out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        if p["tnr"] > 0:
            prev = self.state.get("tnr_prev")
            if prev is not None and prev.shape == out.shape:
                d = cv2.GaussianBlur(np.abs(luma(out) - luma(prev)), (0, 0), 2.0 * k)
                still = np.clip(1.0 - d / 0.06, 0, 1)[..., None]
                w = p["tnr"] * (0.25 + 0.75 * still)
                out = out * (1 - w) + prev * w
            self.state["tnr_prev"] = out
        return out

    def phone_noise(self, img, i):
        p, H, W, k = self.c["phone_noise"], self.H, self.W, self.k
        if p["luma"] <= 0 and p["chroma"] <= 0:
            return img
        rng = frame_rng(self.seed, "pnoise", i)
        Y = luma(img)
        w = (1 - p["shadow_bias"] * np.sqrt(np.clip(Y, 0, 1)))[..., None]
        nl = rng.standard_normal((H, W), dtype=np.float32)
        cs = p["corr"] * k
        if cs > 0.3:
            nl = cv2.GaussianBlur(nl, (0, 0), cs)
            nl /= (nl.std() + 1e-9)
        nc = cv2.resize(rng.standard_normal((H // 4, W // 4, 2), dtype=np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        nc = cv2.GaussianBlur(nc, (0, 0), 1.5 * k)
        nc /= (nc.std() + 1e-9)
        field = np.concatenate([nl[..., None] * (p["luma"] / 255), nc * (p["chroma"] / 255)], -1)
        prev = self.state.get("pnoise_prev")
        if p["temporal"] > 0 and prev is not None:
            field = p["temporal"] * prev + (1 - p["temporal"]) * field
        self.state["pnoise_prev"] = field
        ycc = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2YCrCb)
        ycc = ycc + field * w
        return cv2.cvtColor(ycc.astype(np.float32), cv2.COLOR_YCrCb2RGB)

    def sharpen(self, img):
        p, k = self.c["sharpen"], self.k
        if p["amount"] <= 0:
            return img
        bl = cv2.GaussianBlur(img, (0, 0), p["radius"] * k)
        m = img - bl
        if p["threshold"] > 0:
            gate = np.clip(np.abs(luma(m)) / p["threshold"], 0, 1)[..., None]
            m = m * (0.35 + 0.65 * gate)
        return img + p["amount"] * m

    # ---------------------------------------------------------------- camcorder (video knee, CCD smear, AWB)
    def camcorder(self, img):
        p = self.c["camcorder"]
        out = np.clip(img, 0, None)
        if p["ccd_smear"] > 0:
            Y = luma(out)
            # only point sources smear: tiny, clipped and much brighter than their surroundings (lamps, sun
            # glints). Sunlit walls, skies and white clothes do not.
            hot = np.clip((Y - 0.96) / 0.04, 0, 1)
            m = (hot > 0.3).astype(np.uint8)
            n, labels, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(n, bool)
            if n > 1:
                surround = cv2.blur(Y, (int(0.03 * self.W) | 1, int(0.03 * self.W) | 1))
                small = (st[1:, cv2.CC_STAT_AREA] < 0.0008 * self.W * self.H) & (st[1:, cv2.CC_STAT_WIDTH] < 0.012 * self.W)
                cx = np.clip(st[1:, cv2.CC_STAT_LEFT] + st[1:, cv2.CC_STAT_WIDTH] // 2, 0, self.W - 1)
                cy = np.clip(st[1:, cv2.CC_STAT_TOP] + st[1:, cv2.CC_STAT_HEIGHT] // 2, 0, self.H - 1)
                dark = surround[cy, cx] < 0.6
                ok = np.where(small & dark)[0]
                if len(ok) > 4:   # at most the four biggest sources
                    ok = ok[np.argsort(-st[1:, cv2.CC_STAT_AREA][ok])[:4]]
                keep[ok + 1] = True
            hot = hot * keep[labels]
            col = hot.sum(0) / (0.01 * self.H)   # light per column, saturating at 1 % of the column
            # visible against a dark scene only (in daylight the iris closes and the smear drowns in the image)
            col = np.clip(col, 0, 1) ** 0.8 * float(np.clip((0.45 - Y.mean()) / 0.25, 0, 1))
            col = cv2.GaussianBlur(col[None, :].astype(np.float32), (0, 0), max(0.6, 1.2 * self.k)).ravel()
            out = out + p["ccd_smear"] * col[None, :, None] * np.array([1.0, 0.95, 1.0], np.float32)
        Y = luma(out)
        knee, slope = p["knee"], p["knee_slope"]
        Yk = np.where(Y > knee, knee + (Y - knee) * slope, Y)
        Yk = np.minimum(Yk, p["clip"])
        Yk = np.clip((Yk - p["crush"]) / max(1e-3, 1 - p["crush"]), 0, None)
        ratio = (Yk / np.maximum(Y, 1e-4))[..., None]
        out = out * ratio
        # chroma to the clipped highlights goes too (video knee desaturates)
        Yo = luma(out)[..., None]
        sat = p["saturation"] * (1 - 0.6 * np.clip((Yo - knee) / max(1e-3, 1 - knee), 0, 1))
        out = Yo + (out - Yo) * sat
        out = out * np.array(p["tint"], np.float32)
        return np.clip(out, 0, 1)

    # ---------------------------------------------------------------- cinema: linear-domain film / digital chain
    def film(self, img, t, i, do_lens=True, do_color=True, do_glowfx=True):
        ft, ha, bl, fc = self.c["film_tone"], self.c["halation"], self.c["bloom"], self.c["film_color"]
        L = self.c["lens"]
        d = srgb_to_lin(img)
        x = self.ts_neutral.inv(d, cap=self.ts_neutral.xw)          # scene-linear estimate
        d_in = d
        x = x * (2.0 ** ft["exposure"])
        if ft["wb"] != 0 or ft["tint"] != 0:
            x = x * np.array([1 + 0.08 * ft["wb"], 1 - 0.04 * ft["tint"], 1 - 0.08 * ft["wb"]], np.float32)
        if do_glowfx and self.gfx is not None:     # glow / halation / diffusion family, scene-linear
            x = self.gfx.apply_delta(x, d_in * (2.0 ** ft["exposure"]), t, i)
        if self.on("halation") and ha["amount"] > 0:
            Yx = luma(x)
            hl = np.clip(Yx - ha["threshold"], 0, 3.0)[..., None] * (x / np.maximum(Yx[..., None], 1e-4))
            hl = np.clip(hl, 0, 3.0)
            h1 = big_blur(hl, ha["radius"] * self.W * 0.35)
            h2 = big_blur(hl, ha["radius"] * self.W)
            hal = (0.55 * h1 + 0.45 * h2)
            # only the light that spills past the source: a fringe around lamps / bright edges, no cast inside them
            hal = np.maximum(luma(hal) - 0.85 * luma(hl), 0)[..., None] * np.array(ha["tint"], np.float32)
            x = x + ha["amount"] * hal
        if self.on("bloom") and bl["amount"] > 0:
            wide = big_blur(x, bl["radius"] * self.W)
            x = x * (1 - bl["amount"]) + wide * bl["amount"]
        if do_lens and self.on("lens"):
            if L["softness"] > 0 or L["soft_global"] > 0:
                b = cv2.GaussianBlur(x, (0, 0), max(0.5, 1.6 * self.k))
                w = np.clip(L["soft_global"] + L["softness"] * self.rnorm ** 2 * 1.6, 0, 1)[..., None]
                x = x * (1 - w) + b * w
            if L["ca"] > 0:
                o2 = x.copy()
                for ch, sgn in ((0, 1), (2, -1)):
                    s = 1 + sgn * L["ca"]
                    M = np.array([[s, 0, self.cx * (1 - s)], [0, s, self.cy * (1 - s)]], np.float32)
                    o2[..., ch] = cv2.warpAffine(x[..., ch], M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                                                 borderMode=cv2.BORDER_REFLECT)
                x = o2
            if L["vignette"] > 0:
                x = x * (1.0 - L["vignette"] * self.rnorm ** 2.5)[..., None]
        if self.on("weave") and self.c["weave"]["flicker"] > 0:
            r = frame_rng(self.seed, "flick", i)
            x = x * float(1.0 + self.c["weave"]["flicker"] * r.standard_normal())
        # path to white: desaturate towards white as the luminance climbs into the shoulder
        if fc["path_to_white"] > 0:
            Yx = luma(x)[..., None]
            w = np.clip((np.log2(np.maximum(Yx, 1e-4) / 0.18) - 2.5) / 3.0, 0, 1) * fc["path_to_white"]
            x = x * (1 - w) + Yx * w
        y = self.ts_look.fwd(x)
        out = lin_to_srgb(y)
        if ft["black"] > 0:
            out = ft["black"] + (1 - ft["black"]) * out
        return self.film_color(out) if do_color else out

    def film_color(self, img):
        p = self.c["film_color"]
        if not self.on("film_color"):
            return img
        hsv = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        skinw = np.exp(-((h - 24) / 16) ** 2) * np.clip((s - 0.08) / 0.12, 0, 1) * np.clip((0.85 - s) / 0.2, 0, 1)
        # skin line: compress the skin hues towards one warm hue (no shift of the centre)
        h = h + (24 - h) * p["skin_compress"] * skinw
        # greens towards olive, slightly less saturated
        g = np.exp(-((h - 115) / 40) ** 2) * (1 - skinw)
        h = h - p["green_shift"] * g
        s = s * (1 - p["green_desat"] * g)
        # global / subtractive saturation (dense colours get darker, like a print)
        s2 = np.clip(s * p["saturation"], 0, 1)
        if p["sat_rolloff"] > 0:   # film gamut: the most saturated colours compress first
            s2 = s2 * (1 - p["sat_rolloff"] * np.clip((s2 - 0.45) / 0.55, 0, 1) ** 2 * 0.25)
        v = v * (1 - p["subtractive"] * 0.35 * np.clip(s2 - 0.25, 0, 1))
        hsv = np.stack([np.mod(h, 360), s2, v], -1).astype(np.float32)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        # split tone: cool / teal shadows, warm highlights (weighted away from skin)
        if p["split_shadows"] > 0 or p["split_highlights"] > 0:
            Y = luma(out)[..., None]
            ws = np.clip(1 - Y / 0.4, 0, 1) ** 1.5 * p["split_shadows"]
            wh = np.clip((Y - 0.55) / 0.45, 0, 1) ** 1.2 * p["split_highlights"]
            out = out + ws * np.array([-0.035, 0.008, 0.03], np.float32) + wh * np.array([0.022, 0.012, -0.022], np.float32)
        return np.clip(out, 0, 1)

    def grain(self, img, i):
        p, H, W = self.c["grain"], self.H, self.W
        if p["amount"] <= 0:
            return img
        rng = frame_rng(self.seed, "grain", i)
        size = max(0.3, p["size"] * W / 1344.0)
        n = rng.standard_normal((H, W, 4), dtype=np.float32)
        fine = cv2.GaussianBlur(n, (0, 0), size * 0.55)
        coarse = cv2.GaussianBlur(rng.standard_normal((H, W, 4), dtype=np.float32), (0, 0), size * 1.5)
        fine /= fine.std(axis=(0, 1), keepdims=True) + 1e-6
        coarse /= coarse.std(axis=(0, 1), keepdims=True) + 1e-6
        nn = 0.75 * fine + 0.45 * coarse
        nn /= nn.std(axis=(0, 1), keepdims=True) + 1e-6
        c = p["color"]
        g = nn[..., 3:4] * math.sqrt(1 - c * c) + nn[..., :3] * c
        g = np.sign(g) * np.abs(g) ** 1.15          # clumpier tails than a Gaussian
        Y = np.clip(luma(img), 0, 1)[..., None]
        if p["response"] == "print":   # mid-tone peak; dense print blacks and paper whites hide it
            w = 0.08 + 0.92 * (4 * Y * (1 - Y)) ** 1.2
        elif p["response"] == "neg":
            w = 0.25 + 0.75 * (1 - Y) ** 1.2
        else:  # digital sensor: shot noise, larger in shadows, almost none in highlights
            w = 0.15 + 0.85 * np.clip(1 - np.sqrt(Y), 0, 1)
        return img + p["amount"] * w * g

    def dust(self, img, i):
        p = self.c["damage"]
        if p["dust"] <= 0 and p["scratch"] <= 0:
            return img
        rng = frame_rng(self.seed, "dust", i)
        out = img
        n = rng.poisson(p["dust"])
        if n:
            m = np.zeros((self.H, self.W), np.float32)
            for _ in range(n):
                x, y = int(rng.uniform(0, self.W)), int(rng.uniform(0, self.H))
                if rng.uniform() < 0.3:     # a hair: a short curved polyline
                    pts = [(x, y)]
                    ang = rng.uniform(0, 2 * math.pi)
                    for _s in range(int(rng.uniform(4, 10))):
                        ang += rng.normal(0, 0.5)
                        x += int(6 * self.k * math.cos(ang) * 2)
                        y += int(6 * self.k * math.sin(ang) * 2)
                        pts.append((x, y))
                    cv2.polylines(m, [np.array(pts, np.int32)], False, float(rng.uniform(0.5, 0.9)), 1, cv2.LINE_AA)
                else:
                    r = max(1, int(rng.uniform(0.8, 3.5) * self.k * 1.4))
                    cv2.ellipse(m, (x, y), (r, max(1, int(r * rng.uniform(0.5, 1.0)))), rng.uniform(0, 180), 0, 360,
                                float(rng.uniform(0.5, 1.0)), -1, cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), 0.7)[..., None]
            out = out * (1 - 0.85 * m)          # print dirt is dark
        if p["scratch"] > 0 and rng.uniform() < p["scratch"]:
            xs = int(self.W * (0.2 + 0.6 * (smooth_curve(self.seed, "scr", i / 24.0, 0.1) * 0.25 + 0.5)))
            m = np.zeros((self.H, self.W), np.float32)
            cv2.line(m, (xs, 0), (xs + int(rng.normal(0, 3)), self.H), 1.0, 1, cv2.LINE_AA)
            m = cv2.GaussianBlur(m, (0, 0), 0.6)[..., None]
            out = out + 0.25 * m
        return out

    # ---------------------------------------------------------------- per-sample camera chain
    def camera(self, img, t, i):
        """All full-resolution stages for one sample (frame or field) at time t, sample index i."""
        img = img.astype(np.float32, copy=False)
        if self.on("shake") and self.c["shake"]["rs_readout"] > 0:
            self.measure_pan(img)
        img = self.shake_weave(img, t, i)
        fam = self.c["_family"]
        if self.on("exposure"):
            img = self.exposure(img, t, i)
        if self.on("lens") and self.c["lens"]["focus_events"] > 0:
            img = self.focus(img, t)
        if fam == "cinema" or self.on("film_tone"):
            if self.on("film_tone") or self.on("halation") or self.on("bloom"):
                img = self.film(img, t, i)
            elif self.gfx is not None:
                img = self.gfx.apply_display(img, t, i)
            elif self.on("film_color"):
                img = self.film_color(img)
            if self.on("grain"):
                img = self.grain(img, i)
            if self.on("damage"):
                img = self.dust(img, i)
            return np.clip(img, 0, 1)
        if self.on("lens"):
            img = self.lens(img)
        if self.on("glow"):
            img = self.glow(img)
        if self.gfx is not None:
            img = self.gfx.apply_display(img, t, i)
        if self.on("camcorder"):
            img = self.camcorder(img)
        if self.on("phone_tone"):
            img = self.phone_tone(img)
        if self.on("phone_color"):
            img = self.phone_color(img)
        if self.on("film_color"):
            img = self.film_color(img)
        if self.on("phone_nr"):
            img = self.phone_nr(img)
        if self.on("phone_noise"):
            img = self.phone_noise(img, i)
        if self.on("sharpen"):
            img = self.sharpen(img)
        if self.on("halation") or self.on("bloom"):
            img = self.film(img, t, i, do_lens=False, do_color=False, do_glowfx=False)
        if self.on("grain"):
            img = self.grain(img, i)
        if self.on("damage"):
            img = self.dust(img, i)
        return np.clip(img, 0, 1)


# --------------------------------------------------------------------------------------------- VHS / Hi8 tape


RGB2YIQ = np.array([[0.299, 0.587, 0.114], [0.5959, -0.2746, -0.3213], [0.2115, -0.5227, 0.3112]], np.float32)
YIQ2RGB = np.linalg.inv(RGB2YIQ).astype(np.float32)


class Tape:
    """Field-level VHS / Hi8 signal chain at 640 px active width (YIQ, horizontal-only filters)."""

    SDW = 640

    def __init__(self, cfg: dict, seed: int, duration: float, in_w: int, in_h: int):
        self.p = cfg["vhs"]
        self.seed = int(seed)
        self.duration = duration
        self.in_w, self.in_h = in_w, in_h
        ar = self.p["aspect"]
        self.sdh = 480
        self.sdw = self.SDW
        if ar == "keep":                    # 16:9 squeezed onto the 4:3 raster, stretched back on output
            self.out_ar = in_w / in_h
        else:
            self.out_ar = 4 / 3
        xx = np.arange(self.sdw, dtype=np.float32)
        self.fx = np.tile(xx[None, :], (240, 1))
        self.fy = np.tile(np.arange(240, dtype=np.float32)[:, None], (1, self.sdw))
        self.track_ev = events(self.seed, "trk", duration, self.p["tracking_rate"], 0.6)

    # 16:9 plate -> 640x480 raster
    def to_raster(self, img):
        ar = self.p["aspect"]
        H, W = img.shape[:2]
        if ar == "crop_4_3":
            cw = int(round(H * 4 / 3))
            x0 = int(round((W - cw) * self.p["crop_x"]))
            img = img[:, max(0, x0):max(0, x0) + cw]
            return cv2.resize(img, (self.sdw, self.sdh), interpolation=cv2.INTER_AREA)
        if ar == "letterbox":
            h = int(round(self.sdw * H / W))
            h -= h % 2
            inner = cv2.resize(img, (self.sdw, h), interpolation=cv2.INTER_AREA)
            out = np.zeros((self.sdh, self.sdw, 3), np.float32)
            y0 = (self.sdh - h) // 2
            out[y0:y0 + h] = inner
            return out
        return cv2.resize(img, (self.sdw, self.sdh), interpolation=cv2.INTER_AREA)

    def date_stamp(self, raster, t):
        p = self.p
        if not p["date_stamp"]:
            return raster
        txt1 = p["date_text"]
        base = p["time_start_s"] + int(t)
        hh, mm, ss = (base // 3600) % 12 or 12, (base // 60) % 60, base % 60
        txt2 = f"PM {hh}:{mm:02d}:{ss:02d}"
        out = raster.copy()
        for k, txt in enumerate([txt2, txt1]):
            y = self.sdh - 40 - (1 - k) * 34
            x = self.sdw - 215
            for dx, dy, col in ((2, 2, (0.05, 0.05, 0.05)), (0, 0, (1.0, 0.82, 0.25))):
                # OpenCV 5 putText needs uint8 (float32 rasters assert): draw into a uint8 mask, paint the colour through it
                layer = np.zeros(out.shape[:2], np.uint8)
                cv2.putText(layer, txt, (x + dx, y + dy), cv2.FONT_HERSHEY_DUPLEX, 0.85, 255, 2, cv2.LINE_8)
                out[layer > 0] = np.asarray(col, out.dtype)[: out.shape[2]] if out.ndim == 3 else col[0]
        return out

    def _shift_rows(self, img, dx):
        """Shift each row of a (240, W, C) field by dx[y] px (positive = right)."""
        mapx = (self.fx - dx[:, None]).astype(np.float32)
        return cv2.remap(img, mapx, self.fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def field(self, f_rgb, t, j, parity, gen: int = 0):
        """One field (240 x 640 RGB float) through the tape. j = field index (for the RNG)."""
        p = self.p
        sd = self.seed
        g = 1.0 if gen == 0 else p["generation_scale"]
        rng = frame_rng(sd, f"fld{gen}", j)
        h, w = f_rgb.shape[:2]
        yiq = f_rgb.reshape(-1, 3) @ RGB2YIQ.T
        yiq = yiq.reshape(h, w, 3).astype(np.float32)
        Y, I, Q = yiq[..., 0], yiq[..., 1], yiq[..., 2]
        # --- luma: FM bandwidth (horizontal), playback sharpening, ringing echo
        Y = hblur(Y, p["luma_sigma"] * g)
        if p["sharpen"] > 0:
            Y = Y + p["sharpen"] * g * (Y - hblur(Y, 2.2))
        if p["ringing"] > 0:
            ker = np.zeros((1, 25), np.float32)
            ker[0, 12] = 1.0
            for n, a in ((3, -0.5), (6, 0.25), (9, -0.12)):
                ker[0, 12 - n] += a * p["ringing"] * g   # filter2D correlates: tap at -n echoes the edge n px right
            ker[0, 12] -= ker.sum() - 1.0
            Y = cv2.filter2D(Y, -1, ker, borderType=cv2.BORDER_REPLICATE)
        # --- chroma: colour-under bandwidth, delay, vertical blend, saturation, phase noise, noise streaks
        cs = p["chroma_sigma"] * g
        I = hblur(hblur(I, cs * 0.7), cs * 0.7)
        Q = hblur(hblur(Q, cs * 0.8), cs * 0.8)
        if p["chroma_vblend"] > 0:
            I = I * (1 - p["chroma_vblend"]) + np.roll(I, 1, 0) * p["chroma_vblend"]
            Q = Q * (1 - p["chroma_vblend"]) + np.roll(Q, 1, 0) * p["chroma_vblend"]
        csat = 1.0 - (1.0 - p["chroma_sat"]) * g
        I *= csat
        Q *= csat
        hue = p["hue_shift_deg"] if gen == 0 else 0.0
        if p["phase_noise_deg"] > 0:
            ph = rng.standard_normal(h).astype(np.float32)
            ph = np.convolve(ph, np.ones(3) / 3, mode="same") * math.radians(p["phase_noise_deg"] * g) * 1.6
            ph += math.radians(hue)
            c, s_ = np.cos(ph)[:, None], np.sin(ph)[:, None]
            I, Q = I * c - Q * s_, I * s_ + Q * c
        elif hue != 0:
            a = math.radians(hue)
            I, Q = I * math.cos(a) - Q * math.sin(a), I * math.sin(a) + Q * math.cos(a)
        if p["chroma_noise"] > 0:
            cn = rng.standard_normal((h, w // 14 + 2, 2)).astype(np.float32)
            cn = cv2.resize(cn, (w, h), interpolation=cv2.INTER_LINEAR)
            I = I + cn[..., 0] * p["chroma_noise"] * g
            Q = Q + cn[..., 1] * p["chroma_noise"] * g
        cd = p["chroma_delay_px"]
        if cd:
            M = np.array([[1, 0, cd], [0, 1, 0]], np.float32)
            I = cv2.warpAffine(I, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            Q = cv2.warpAffine(Q, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # --- luma noise: FM noise is streaky along the line, worse in the dark
        if p["luma_noise"] > 0:
            ln = hblur(rng.standard_normal((h, w)).astype(np.float32), 1.3)
            ln /= ln.std() + 1e-6
            Y = Y + ln * p["luma_noise"] * g * (1.25 - 0.6 * np.clip(Y, 0, 1))
        if p["snow"] > 0:   # snow = expected white specks per field
            for _ in range(int(rng.poisson(p["snow"] * g))):
                ys, xs = int(rng.integers(0, h)), int(rng.integers(0, w - 8))
                ln_ = int(rng.integers(2, 7))
                Y[ys, xs:xs + ln_] += float(rng.uniform(0.3, 0.8))
        yiq = np.stack([Y, I, Q], -1)
        if gen > 0:
            return yiq
        # --- timebase: wobble of every line (all components), top skew, edge wave
        tt = t
        yy = np.arange(h, dtype=np.float32)
        dx = smooth_curve(sd, "tbc", yy / h * 2.0 + tt * 1.3, 1.0) * p["timebase_px"]
        dx += rng.standard_normal(h).astype(np.float32) * p["line_jitter_px"]
        if p["skew_top_px"] > 0:
            top = np.clip(1 - yy / (0.06 * h), 0, 1) ** 2
            dx += top * p["skew_top_px"] * (1 + 0.3 * smooth_curve(sd, "skew", tt, 2.0))
        if p["edge_wave_px"] > 0:
            dx += smooth_curve(sd, "ewave", yy / 7.0 + tt * 11.0, 1.0) * p["edge_wave_px"]
        # --- head switching at the bottom of the field
        hl = max(1, int(round(p["head_switch_lines"])))
        if p["head_switch_px"] > 0:
            y0 = h - hl - int(rng.integers(0, 2))
            u = np.clip((yy - y0) / hl, 0, 1)
            dx += (u ** 1.3) * p["head_switch_px"] * (1 + 0.25 * rng.standard_normal())
        # --- tracking error band
        trk_int = 0.0
        for t0 in self.track_ev:
            u = (t - t0) / max(0.2, p["tracking_len_s"])
            if 0 <= u <= 1:
                trk_int = max(trk_int, math.sin(math.pi * u) ** 0.7)
        trk_int = max(trk_int, p["tracking_floor"])
        band = None
        if trk_int > 0.01:
            yc = (0.55 + 0.4 * smooth_curve(sd, "trky", t, 0.25)) * h
            yc = (yc - t * p["tracking_roll"] * h) % h
            bh = p["tracking_height"] * (0.6 + 0.4 * trk_int)
            band = np.exp(-((yy - yc) / max(1.0, bh / 2)) ** 2).astype(np.float32) * trk_int
            tear = rng.standard_normal(h).astype(np.float32)
            tear = np.convolve(tear, np.ones(2) / 2, mode="same")
            dx += band * (p["tracking_shift_px"] * (0.6 + 0.6 * np.abs(tear)))
        yiq = self._shift_rows(yiq, dx.astype(np.float32))
        Y, I, Q = yiq[..., 0], yiq[..., 1], yiq[..., 2]
        # head-switch noise band
        if p["head_switch_px"] > 0:
            nb = rng.standard_normal((hl + 1, w)).astype(np.float32)
            nb = hblur(nb, 2.0)
            Y[h - hl - 1:] += nb[: Y[h - hl - 1:].shape[0]] * 0.12
            I[h - hl - 1:] *= 0.4
            Q[h - hl - 1:] *= 0.4
        if band is not None:
            bm = band[:, None]
            sn = (rng.uniform(size=(h, w)) < 0.06).astype(np.float32)
            sn = hblur(sn, 2.5) * 2.5
            Y = Y * (1 - 0.35 * bm) + bm * (sn * 0.9 + hblur(rng.standard_normal((h, w)).astype(np.float32), 2.0) * 0.12)
            I = I * (1 - 0.7 * bm)
            Q = Q * (1 - 0.7 * bm)
        # dropouts: white streaks with a tail, or the dropout compensator repeating the line above
        nd = rng.poisson(p["dropouts"] / 60.0)
        for _ in range(int(nd)):
            yd = int(rng.integers(2, h - 2))
            x0 = int(rng.integers(0, w - 10))
            ln = int(min(w - x0 - 1, rng.exponential(35) + 6))
            if rng.uniform() < 0.55:
                prof = np.ones(ln, np.float32)
                prof[-min(ln, 12):] = np.linspace(1, 0, min(ln, 12))
                Y[yd, x0:x0 + ln] = np.maximum(Y[yd, x0:x0 + ln], 0.75 + 0.25 * prof) * prof + Y[yd, x0:x0 + ln] * (1 - prof)
                I[yd, x0:x0 + ln] *= 0.2
                Q[yd, x0:x0 + ln] *= 0.2
            else:
                Y[yd, x0:x0 + ln] = Y[yd - 1, x0:x0 + ln]
                I[yd, x0:x0 + ln] = I[yd - 1, x0:x0 + ln]
                Q[yd, x0:x0 + ln] = Q[yd - 1, x0:x0 + ln]
        # levels: setup / black lift and the white clip of the playback
        Y = p["black"] + np.clip(Y, -0.05, 1.2) * (p["white"] - p["black"])
        Y = np.where(Y > p["white_clip"], p["white_clip"] + (Y - p["white_clip"]) * 0.15, Y)
        return np.stack([Y, I, Q], -1)

    def blanking(self, yiq480, t, j):
        """Black, ragged left / right edges like a capture of the full line."""
        p = self.p
        if p["blank_px"] <= 0:
            return yiq480
        h = yiq480.shape[0]
        rng = frame_rng(self.seed, "blank", j)
        yy = np.arange(h, dtype=np.float32)
        left = p["blank_px"] + smooth_curve(self.seed, "bl", yy / h * 3 + t, 1.0) * 0.8 + rng.standard_normal(h) * 0.4
        right = p["blank_px"] * 0.6 + rng.standard_normal(h) * 0.3
        xx = np.arange(yiq480.shape[1], dtype=np.float32)[None, :]
        m = ((xx >= left[:, None]) & (xx < yiq480.shape[1] - right[:, None])).astype(np.float32)
        out = yiq480.copy()
        out[..., 0] = out[..., 0] * m + (1 - m) * 0.0
        out[..., 1] *= m
        out[..., 2] *= m
        return out

    def finish(self, yiq480, out_h):
        rgb = (yiq480.reshape(-1, 3) @ YIQ2RGB.T).reshape(yiq480.shape).astype(np.float32)
        rgb = np.clip(rgb, 0, 1)
        if self.p["overscan"] > 0:
            h, w = rgb.shape[:2]
            o = self.p["overscan"]
            rgb = rgb[int(h * o * 0.5):h - int(h * o * 0.5), int(w * o * 0.5):w - int(w * o * 0.5)]
        oh = out_h if out_h > 0 else 480
        ow = int(round(oh * self.out_ar))
        ow -= ow % 2
        return cv2.resize(rgb, (ow, oh), interpolation=cv2.INTER_CUBIC)


# --------------------------------------------------------------------------------------------- codec round trip


def codec_roundtrip(frames_u8, fps: float, comp: dict, ffmpeg: str | None):
    """Encode + decode through ffmpeg at a bitrate. Retries once, then falls back to JPEG blocking."""
    last = None
    if ffmpeg is not None and comp["codec"] != "jpeg":
        for _attempt in range(2):
            try:
                return _codec_roundtrip(frames_u8, fps, comp, ffmpeg)
            except Exception as e:  # noqa: BLE001  (out of memory / pipe errors on a busy machine)
                last = e
        comp = dict(comp, codec="jpeg", jpeg_quality=max(20, int(comp.get("jpeg_quality", 60))))
    out, info = _codec_roundtrip(frames_u8, fps, comp, None)
    return out, info + (f" (ffmpeg failed: {str(last)[:120]})" if last else "")


def _codec_roundtrip(frames_u8, fps: float, comp: dict, ffmpeg: str | None):
    M, H, W = frames_u8.shape[:3]
    br = comp["bitrate_mbps_1080p30"] * (W * H) / (1920 * 1080) * (fps / 30.0) ** 0.6
    br = max(0.3, br)
    codec = comp["codec"]
    if ffmpeg is None or codec == "jpeg":
        q = int(np.clip(comp["jpeg_quality"], 5, 100))
        out = np.empty_like(frames_u8)
        for i in range(M):
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(frames_u8[i], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
            out[i] = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return out, f"jpeg q{q} (ffmpeg not found)" if ffmpeg is None else f"jpeg q{q}"
    pw, ph = W + (W % 2), H + (H % 2)
    tmp = tempfile.mkdtemp(prefix="h3r_looks_")
    path = os.path.join(tmp, "rt.mp4" if codec != "mpeg2" else "rt.mpg")
    gop = max(1, int(round(fps * comp["gop_s"])))
    if codec == "hevc":
        venc = ["-c:v", "libx265", "-preset", "medium", "-x265-params",
                f"keyint={gop}:min-keyint={gop}:bframes=2:ref=2:aq-mode=1:log-level=error"]
    elif codec == "mpeg2":
        venc = ["-c:v", "mpeg2video", "-g", str(gop), "-bf", "2"]
    else:
        venc = ["-c:v", "libx264", "-preset", "medium", "-g", str(gop), "-bf", "2"]
    venc += ["-b:v", f"{br:.2f}M", "-maxrate", f"{br * 1.4:.2f}M", "-bufsize", f"{br * 2:.2f}M", "-pix_fmt", "yuv420p"]
    try:
        cmd = [ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:g}",
               "-i", "pipe:0"]
        if (pw, ph) != (W, H):
            cmd += ["-vf", f"pad={pw}:{ph}"]
        cmd += venc + [path]
        r = subprocess.run(cmd, input=np.ascontiguousarray(frames_u8).tobytes(), capture_output=True)
        if r.returncode != 0 or not os.path.exists(path) or os.path.getsize(path) < 1024:
            raise RuntimeError("encode: " + r.stderr.decode("utf-8", "replace")[-400:])
        cmd = [ffmpeg, "-v", "error", "-i", path, "-vf", f"crop={W}:{H}:0:0", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "pipe:1"]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace")[-400:])
        buf = np.frombuffer(r.stdout, np.uint8)
        n = buf.size // (W * H * 3)
        out = buf[: n * W * H * 3].reshape(n, H, W, 3).copy()
        if n < M:
            out = np.concatenate([out, np.repeat(out[-1:], M - n, 0)], 0)
        return out[:M], f"{codec} {br:.2f} Mbit/s gop {gop}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------------------------- run


def output_timing(cfg, N, fps_in):
    """Returns (fps_out, list of per-output-frame sample descriptions)."""
    duration = N / fps_in
    vhs_on = cfg["vhs"].get("enabled", False)
    cad = cfg["cadence"]
    if vhs_on:
        fm = cfg["vhs"]["field_mode"]
        if fm == "pulldown":
            # 2:3 pulldown of the 24p plate onto 60 fields, woven into 30 frames
            seq = []
            k = 0
            while len(seq) < int(round(duration * 60)):
                seq += [k] * (2 if (k % 2 == 0) else 3)
                k += 1
            M = len(seq) // 2
            frames = [("pd", seq[2 * m], seq[2 * m + 1]) for m in range(M)]
            return 30.0, frames
        if fm == "bob":
            M = int(round(duration * 60))
            return 60.0, [("bob", m / 60.0, m % 2) for m in range(M)]
        if fm in ("weave", "blend"):
            M = int(round(duration * 30))
            return 30.0, [(fm, m / 30.0, m / 30.0 + 1 / 60.0) for m in range(M)]
        M = int(round(duration * 30))
        return 30.0, [("prog", m / 30.0) for m in range(M)]
    fo = cad["fps"]
    fps_out = fps_in if (fo in ("keep", "", None) or not cad.get("enabled", True)) else float(fo)
    M = max(1, int(round(duration * fps_out)))
    return fps_out, [("frame", m / fps_out) for m in range(M)]


def run_look(frames, cfg: dict, seed: int = 1, fps_in: float = 24.0, progress=None, ffmpeg: str = ""):
    frames = np.asarray(frames, np.float32)
    N, H, W = frames.shape[:3]
    duration = N / float(fps_in)
    fps_out, plan = output_timing(cfg, N, fps_in)
    vhs_on = cfg["vhs"].get("enabled", False)
    sample_fps = 60.0 if (vhs_on and cfg["vhs"]["field_mode"] in ("weave", "blend", "bob", "pulldown")) else fps_out
    sampler = Sampler(frames, fps_in, cfg["cadence"]["mode"])
    look = Look(cfg, seed, W, H, sample_fps, duration)
    tape = Tape(cfg, seed, duration, W, H) if vhs_on else None
    out_h = cfg["vhs"]["out_height"] if vhs_on else H
    if vhs_on and out_h <= 0:
        out_h = H
    shutter = cfg["shutter"]["amount"] if cfg["shutter"].get("enabled") else 0.0
    results = []
    s_idx = 0

    def sample(t):
        nonlocal s_idx
        img = sampler.at(t)
        if shutter > 0:
            img = sampler.motion_blur(img, t, shutter)
        out = look.camera(img, t, s_idx)
        s_idx += 1
        return out

    def tape_field(rgb_full, t, j, parity):
        r = tape.to_raster(rgb_full)
        r = tape.date_stamp(r, t)
        f = cv2.resize(r, (tape.sdw, 240), interpolation=cv2.INTER_AREA)
        for gtn in range(1, max(1, int(cfg["vhs"]["generations"]))):
            yiq = tape.field(f, t, j, parity, gen=gtn)
            f = np.clip((yiq.reshape(-1, 3) @ YIQ2RGB.T).reshape(yiq.shape), 0, 1).astype(np.float32)
        return tape.field(f, t, j, parity)

    for m, desc in enumerate(plan):
        kind = desc[0]
        if kind == "frame":
            out = sample(desc[1])
            mt = cfg["lens"].get("matte", 0.0) if cfg["lens"].get("enabled") else 0.0
            if mt and mt > W / H:   # scope / flat matte: black bars, the picture is not rescaled
                bar = int(round((H - W / mt) / 2))
                out = out.copy()
                out[:bar] = 0
                out[H - bar:] = 0
        elif kind in ("weave", "blend"):
            f1 = tape_field(sample(desc[1]), desc[1], 2 * m, 0)
            f2 = tape_field(sample(desc[2]), desc[2], 2 * m + 1, 1)
            if kind == "weave":
                fr = np.empty((480, tape.sdw, 3), np.float32)
                fr[0::2], fr[1::2] = f1, f2
            else:
                fr = 0.5 * (cv2.resize(f1, (tape.sdw, 480), interpolation=cv2.INTER_LINEAR) +
                            cv2.resize(f2, (tape.sdw, 480), interpolation=cv2.INTER_LINEAR))
            fr = tape.blanking(fr, desc[1], m)
            out = tape.finish(fr, out_h)
        elif kind == "pd":
            t1, t2 = desc[1] / fps_in, desc[2] / fps_in
            fA = tape_field(look.camera(frames[min(desc[1], N - 1)], t1, s_idx), m / 30.0, 2 * m, 0)
            s_idx += 1
            fB = tape_field(look.camera(frames[min(desc[2], N - 1)], t2, s_idx), m / 30.0 + 1 / 60, 2 * m + 1, 1)
            s_idx += 1
            fr = np.empty((480, tape.sdw, 3), np.float32)
            fr[0::2], fr[1::2] = fA, fB
            fr = tape.blanking(fr, m / 30.0, m)
            out = tape.finish(fr, out_h)
        elif kind == "bob":
            f1 = tape_field(sample(desc[1]), desc[1], m, desc[2])
            fr = cv2.resize(f1, (tape.sdw, 480), interpolation=cv2.INTER_LINEAR)
            if desc[2]:
                fr = np.roll(fr, 1, 0)
            fr = tape.blanking(fr, desc[1], m)
            out = tape.finish(fr, out_h)
        else:  # progressive tape: one field line-doubled
            f1 = tape_field(sample(desc[1]), desc[1], m, 0)
            fr = cv2.resize(f1, (tape.sdw, 480), interpolation=cv2.INTER_LINEAR)
            fr = tape.blanking(fr, desc[1], m)
            out = tape.finish(fr, out_h)
        results.append((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
        if progress:
            progress(m + 1, len(plan))
    out_u8 = np.stack(results, 0)
    comp_info = "off"
    comp = cfg["compression"]
    if comp.get("enabled") and comp["bitrate_mbps_1080p30"] > 0:
        out_u8, comp_info = codec_roundtrip(out_u8, fps_out, comp, find_ffmpeg(ffmpeg))
    info = {"preset": cfg.get("_preset"), "family": cfg.get("_family"), "strength": cfg.get("_strength"),
            "groups": cfg.get("_groups"), "seed": seed, "in": [N, W, H, fps_in],
            "out": [int(out_u8.shape[0]), int(out_u8.shape[2]), int(out_u8.shape[1]), fps_out],
            "compression": comp_info,
            "stages": [s for s in STAGE_ORDER if cfg[s].get("enabled")]}
    return out_u8, fps_out, info
