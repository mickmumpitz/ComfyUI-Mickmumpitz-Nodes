"""H3R Color: stateless colour grading with presets (numpy + OpenCV).

    from looks_color import build_color_config, grade_frame, COLOR_PRESET_NAMES
    cfg = build_color_config("Film | Kodak Portra 400", strength=1.0, groups={"saturation": 0.8}, overrides="color.temperature=0.1")
    out = grade_frame(frame_float_rgb, cfg)         # frame: float32 (H, W, 3) in 0..1, display-referred sRGB / Rec709

Design
* Display-referred in, display-referred out, float32 all the way (no 8-bit quantisation between nodes).
* Every parameter has a neutral value. Strength 0 is an exact identity: stages whose parameters are all neutral are skipped.
* Stateless, so there is nothing to carry between frames and no flicker: the same pixel always gets the same grade.
* Order: exposure + white balance (linear light) -> black & white mix -> contrast (luma, hue-preserving) -> ASC CDL
  (slope / offset / power / saturation) -> shadow / mid / highlight colour balance (chroma-only, luma-neutral) ->
  saturation, vibrance, shadow / highlight saturation, gamut roll-off -> skin hue pull, 8 hue bands, dye density ->
  fade (black lift, white level) and highlight knee -> skin protection (blend back on skin).
* Reuse: the skin mask, the sRGB curves and the luma weights are the ones of the Look engine (looks_core.py). The
  skin hue pull is the same formula as the `film_color` stage, so a preset can reproduce its skin handling. The presets
  of H3R Look, and their output, are untouched; this module is separate and only adds.
* The presets are characterisations by description (what the stock or grade is known for), not measured stock data
  or LUTs. They are starting points; every number can be changed with `overrides` or the stage nodes.
"""
from __future__ import annotations

import copy
import math

import cv2
import numpy as np

# ------------------------------------------------------------------------------------------------ parameters
BANDS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta"]
BAND_HUE = [0.0, 28.0, 58.0, 115.0, 180.0, 225.0, 275.0, 325.0]   # HSV hue centres in degrees (red -> yellow -> green ...)
BAND_SIGMA = 26.0

COLOR_DEFAULTS = dict(
    # exposure and white balance (linear light)
    exposure=0.0,            # stops
    temperature=0.0,         # -1 cool .. +1 warm (+-1 is about +-0.4 stop on R and B)
    tint=0.0,                # -1 green .. +1 magenta
    # black & white
    mono=0.0,                # 0 colour .. 1 monochrome
    mono_r=0.30, mono_g=0.59, mono_b=0.11,   # channel mix of the monochrome (a colour filter on the lens)
    # contrast
    contrast=1.0,            # symmetric power curve around `pivot` on luma, hue preserving
    pivot=0.42,
    # ASC CDL, per channel, in the display domain
    slope_r=1.0, slope_g=1.0, slope_b=1.0,
    offset_r=0.0, offset_g=0.0, offset_b=0.0,
    power_r=1.0, power_g=1.0, power_b=1.0,
    cdl_sat=1.0,
    # colour balance, chroma only (the luma of the tint is removed so it changes colour, not brightness)
    shadow_hue=210.0, shadow_amt=0.0,
    mid_hue=40.0, mid_amt=0.0,
    high_hue=40.0, high_amt=0.0,
    balance=0.0,             # -1 .. 1 moves the shadow / highlight split point
    # saturation
    saturation=1.0, vibrance=0.0, shadow_sat=1.0, high_sat=1.0, sat_rolloff=0.0, density=0.0,
    # skin
    skin_pull=0.0,           # compress skin hues towards one warm hue
    skin_protect=0.0,        # 0 .. 1: blend the grade back to the original on skin
    # fade and highlights
    black_lift=0.0, white_level=1.0, hi_knee=0.78, hi_comp=0.0,
)
for _b in BANDS:
    COLOR_DEFAULTS[f"hue_{_b}"] = 0.0     # degrees
    COLOR_DEFAULTS[f"sat_{_b}"] = 1.0     # multiplier
    COLOR_DEFAULTS[f"lum_{_b}"] = 1.0     # multiplier

# parameters that move from their neutral value to the preset value with strength x group
_BAND_SAT = [f"sat_{b}" for b in BANDS]
_BAND_LUM = [f"lum_{b}" for b in BANDS]
_BAND_HUE = [f"hue_{b}" for b in BANDS]
COLOR_GROUPS = {
    "balance": ["temperature", "tint", "slope_r", "slope_g", "slope_b", "offset_r", "offset_g", "offset_b",
                "power_r", "power_g", "power_b", "cdl_sat", "shadow_amt", "mid_amt", "high_amt"],
    "tone": ["exposure", "contrast", "black_lift", "white_level", "hi_comp"],
    "saturation": ["mono", "saturation", "vibrance", "shadow_sat", "high_sat", "sat_rolloff", "density"] + _BAND_SAT + _BAND_LUM,
    "hue": ["skin_pull"] + _BAND_HUE,
}
COLOR_GROUP_NAMES = list(COLOR_GROUPS)
_NEUTRAL = {k: COLOR_DEFAULTS[k] for g in COLOR_GROUPS.values() for k in g}


def _band(**kw):
    """{'orange': (hue, sat, lum)} -> flat band parameters."""
    out = {}
    for name, v in kw.items():
        h, s, l = (list(v) + [0.0, 1.0, 1.0][len(v):])[:3]
        out[f"hue_{name}"], out[f"sat_{name}"], out[f"lum_{name}"] = h, s, l
    return out


def _p(desc, protect=0.0, **kw):
    d = dict(kw)
    d["skin_protect"] = protect
    return dict(desc=desc, params=d)


# ------------------------------------------------------------------------------------------------ presets
# 16 presets. The set is
# realistic and flat-leaning first, matching the pack's phone-look taste (no punchy HDR); the strong ones are labelled.
# For a blank start use strength 0 with `overrides` / the shift inputs.
COLOR_PRESETS = {
    # ------------------------------------------------------------------------------------------ natural
    "Natural | Cool morning": _p(
        "Early light: cooler white balance, blue-leaning shadows, warm skin kept.",
        protect=0.35, temperature=-0.26, saturation=0.95, contrast=1.0, shadow_hue=215, shadow_amt=0.020,
        high_hue=45, high_amt=0.006, black_lift=0.010),
    # ------------------------------------------------------------------------------------------ phone
    "Phone | iPhone warm": _p(
        "Smart-HDR rendering of an ordinary scene: slightly warm white, warm skin, flat desaturated highlights, "
        "lifted shadows that lose colour, restrained greens and blues (the phone_look.py colour, tuned by eye).",
        temperature=0.16, saturation=0.93, contrast=1.0, black_lift=0.014, high_sat=0.80, shadow_sat=0.85,
        hi_comp=0.16, hi_knee=0.72, skin_pull=0.15, **_band(orange=(-1.5, 1.02, 1.0), blue=(0, 0.95, 1.0))),
    "Phone | Samsung vivid": _p(
        "The punchy one: cooler white, enhanced blues and greens, bright saturated colour. Strong on purpose; "
        "use strength 0.5 if it is too much.",
        protect=0.4, temperature=-0.10, saturation=1.12, vibrance=0.10, contrast=1.08,
        **_band(blue=(0, 1.15, 1.0), green=(0, 1.12, 1.0), cyan=(0, 1.1, 1.0))),
    "Phone | HLG flat (SDR playback)": _p(
        "What an HLG / Dolby Vision phone clip looks like on an SDR screen: low contrast, milky blacks, flat grey "
        "highlights, muted colour.",
        contrast=0.88, saturation=0.82, black_lift=0.040, white_level=0.97, hi_comp=0.24, hi_knee=0.62,
        high_sat=0.60, shadow_sat=0.80),
    # ------------------------------------------------------------------------------------------ film stills
    "Film | Kodak Gold 200": _p(
        "Consumer negative: warm yellow cast, rich reds and yellows, slightly green shadows, nostalgic and sunny.",
        temperature=0.34, contrast=1.05, saturation=1.04, black_lift=0.012, hi_comp=0.10,
        shadow_hue=125, shadow_amt=0.010, high_hue=55, high_amt=0.020,
        **_band(red=(0, 1.10, 1.0), yellow=(-3, 1.10, 1.0), blue=(0, 0.88, 0.96))),
    "Film | Fuji 400H (pastel green)": _p(
        "Airy, pale and cool: lifted exposure, soft cyan-green shadows, pink-white highlights, gentle greens.",
        protect=0.30, exposure=0.12, temperature=-0.08, tint=-0.04, contrast=0.90, saturation=0.88,
        black_lift=0.028, hi_comp=0.18, hi_knee=0.70, shadow_hue=170, shadow_amt=0.016, high_hue=345,
        high_amt=0.008, skin_pull=0.2, **_band(green=(8, 0.90, 1.04), cyan=(0, 0.90, 1.0), orange=(3, 1.0, 1.02))),
    "Film | Kodachrome 64": _p(
        "Slide-film richness: deep reds, strong blues, warm white, high contrast, dense saturated colour that "
        "stays pleasant on skin.",
        protect=0.15, temperature=0.14, contrast=1.14, saturation=1.08, black_lift=0.0, hi_comp=0.10, hi_knee=0.84,
        density=0.30, **_band(red=(0, 1.16, 0.97), blue=(2, 1.10, 0.96), green=(-4, 0.96, 0.96))),
    # ------------------------------------------------------------------------------------------ cinema
    "Cinema | Teal & orange (restrained)": _p(
        "The blockbuster split, kept in check: teal shadows, warm highlights, skin protected so it stays human.",
        protect=0.45, contrast=1.06, saturation=1.0, black_lift=0.008, shadow_hue=195, shadow_amt=0.040,
        high_hue=35, high_amt=0.032, mid_hue=30, mid_amt=0.006, skin_pull=0.2,
        **_band(orange=(0, 1.04, 1.0), blue=(-6, 0.98, 0.94), cyan=(0, 1.04, 0.96))),
    "Cinema | Bleach bypass": _p(
        "Skipped bleach step: high contrast, heavily desaturated colour, deep blacks, silvery highlights.",
        protect=0.15, contrast=1.24, saturation=0.52, black_lift=0.0, hi_comp=0.08, hi_knee=0.82, high_sat=0.7,
        shadow_sat=0.8),
    "Cinema | Muted drama": _p(
        "Serious, quiet colour: low saturation, olive greens, cool grey blues, slightly cool balance, firm contrast.",
        protect=0.30, temperature=-0.03, contrast=1.12, saturation=0.68, black_lift=0.006, skin_pull=0.15,
        **_band(green=(-9, 0.72, 0.94), blue=(4, 0.78, 0.94), orange=(0, 1.08, 1.0), cyan=(0, 0.8, 0.95))),
    "Cinema | Golden hour glow": _p(
        "Sunset in the whole frame: warm balance, amber highlights and mids, soft blacks, blues turned teal.",
        protect=0.0, temperature=0.50, saturation=1.04, contrast=1.04, black_lift=0.012, high_hue=40, high_amt=0.040,
        mid_hue=36, mid_amt=0.014, shadow_hue=20, shadow_amt=0.008, hi_comp=0.12,
        **_band(blue=(6, 0.88, 0.95))),
    "Cinema | Day for night": _p(
        "Daylight made into night: two stops under, cold blue, desaturated, deep blue shadows, skin kept alive.",
        protect=0.3, exposure=-1.0, temperature=-0.55, saturation=0.58, contrast=1.10, shadow_hue=225,
        shadow_amt=0.030, high_hue=215, high_amt=0.012, black_lift=0.006, hi_comp=0.10),
    # ------------------------------------------------------------------------------------------ black and white
    "B&W | Soft documentary": _p(
        "Panchromatic black and white with gentle contrast and lifted blacks, like a fine-grain 400 ISO negative.",
        mono=1.0, mono_r=0.32, mono_g=0.56, mono_b=0.12, contrast=1.04, black_lift=0.018, white_level=0.985,
        hi_comp=0.12, hi_knee=0.80),
    "B&W | Noir contrast": _p(
        "Hard black and white: deep blacks, bright whites, orange-leaning filter that darkens skies and lightens skin.",
        mono=1.0, mono_r=0.50, mono_g=0.42, mono_b=0.08, contrast=1.30, black_lift=0.0, hi_comp=0.06, hi_knee=0.86),
    "B&W | Sepia print": _p(
        "Toned print: monochrome with brown mids and warm highlights, faded blacks and paper white.",
        mono=1.0, contrast=0.98, black_lift=0.034, white_level=0.955, mid_hue=34, mid_amt=0.085, high_hue=44,
        high_amt=0.040, shadow_hue=26, shadow_amt=0.040),
    # ------------------------------------------------------------------------------------------ eras and media
    "Era | Cross-process": _p(
        "E-6 slide film developed in C-41: green-cyan shadows, yellow highlights, high contrast, strong colour shifts.",
        protect=0.2, contrast=1.20, saturation=1.14, slope_r=1.06, slope_b=0.94, power_r=0.93, power_b=1.08,
        shadow_hue=165, shadow_amt=0.040, high_hue=62, high_amt=0.034, black_lift=0.010),
}
COLOR_PRESET_NAMES = list(COLOR_PRESETS)
DEFAULT_COLOR_PRESET = "Phone | iPhone warm"

# ------------------------------------------------------------------------------------------------ config


def build_color_config(preset: str, strength: float = 1.0, groups: dict | None = None, overrides: str = "",
                       skin_protect_extra: float = 0.0, shifts: dict | None = None) -> dict:
    """Preset values moved from neutral by strength x group multiplier, then `shifts` (additive tweaks on the
    result: exposure / temperature / tint), then `overrides` (absolute `color.param=value` lines)."""
    if preset not in COLOR_PRESETS:
        raise ValueError(f"unknown colour preset {preset!r}; choose from {COLOR_PRESET_NAMES}")
    p = dict(COLOR_DEFAULTS)
    p.update(COLOR_PRESETS[preset]["params"])
    groups = groups or {}
    for gname, keys in COLOR_GROUPS.items():
        s = float(strength) * float(groups.get(gname, 1.0))
        for k in keys:
            n = _NEUTRAL[k]
            p[k] = n + (p[k] - n) * s
    p["hi_comp"] = float(np.clip(p["hi_comp"], 0.0, 0.5))
    p["skin_protect"] = float(np.clip(max(p["skin_protect"], skin_protect_extra), 0.0, 1.0))
    for k, v in (shifts or {}).items():
        p[k] = p[k] + float(v)
    cfg = dict(color=p, _preset=preset, _strength=float(strength), _desc=COLOR_PRESETS[preset]["desc"])
    return apply_color_overrides(cfg, overrides)


def apply_color_overrides(cfg: dict, overrides: str) -> dict:
    for line in (overrides or "").replace(";", "\n").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = (u.strip() for u in line.split("=", 1))
        if k.startswith("color."):
            k = k[6:]
        if k not in cfg["color"]:
            raise ValueError(f"override {k!r}: unknown colour parameter (have {sorted(cfg['color'])})")
        cfg["color"][k] = float(v)
    return cfg


def stage_color_config(params: dict) -> dict:
    """Config for the stage nodes: neutral everything, then `params` as given (absolute values)."""
    p = dict(COLOR_DEFAULTS)
    for k, v in params.items():
        if k not in p:
            raise ValueError(f"unknown colour parameter {k!r}")
        p[k] = float(v)
    return dict(color=p, _preset="stage", _strength=1.0, _desc="custom stage")


def is_identity(cfg: dict) -> bool:
    p = cfg["color"]
    return all(abs(float(p[k]) - float(COLOR_DEFAULTS[k])) < 1e-9 for k in COLOR_DEFAULTS
               if k not in ("pivot", "hi_knee", "skin_protect", "mono_r", "mono_g", "mono_b", "shadow_hue",
                            "mid_hue", "high_hue", "balance"))


# ------------------------------------------------------------------------------------------------ engine
try:   # reuse the helpers of the Look engine (same skin mask and sRGB curves as the film_color / phone_color stages)
    from .looks_core import skin_mask, srgb_to_lin as _srgb_to_lin, lin_to_srgb as _lin_to_srgb, luma as _luma
except ImportError:  # imported as a plain module (harness / CLI)
    from looks_core import skin_mask, srgb_to_lin as _srgb_to_lin, lin_to_srgb as _lin_to_srgb, luma as _luma

_RGB_W = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _hue_vec(h_deg):
    """Unit chroma vector of a hue: the RGB of that hue with its luma removed, scaled to peak 1."""
    hsv = np.array([[[h_deg % 360.0, 1.0, 1.0]]], np.float32)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
    v = rgb - float(np.dot(rgb, _RGB_W))
    return (v / max(float(np.abs(v).max()), 1e-6)).astype(np.float32)


def _wb_gains(t, tint):
    g = np.array([2.0 ** (0.40 * t + 0.125 * tint), 2.0 ** (-0.25 * tint), 2.0 ** (-0.40 * t + 0.125 * tint)], np.float32)
    return g / float(np.dot(g, _RGB_W))


def _smooth(x):
    return x * x * (3 - 2 * x)


def grade_frame(img, cfg):
    """Grade one frame. img: float32 (H, W, 3) 0..1. Returns float32 (H, W, 3) 0..1."""
    p = cfg["color"]
    d = COLOR_DEFAULTS
    x0 = np.ascontiguousarray(img[..., :3], np.float32)
    if is_identity(cfg):
        return x0
    x = x0

    def changed(*keys):
        return any(abs(float(p[k]) - float(d[k])) > 1e-9 for k in keys)

    # 1. exposure + white balance, in linear light
    if changed("exposure", "temperature", "tint"):
        lin = _srgb_to_lin(x) * np.float32(2.0 ** p["exposure"])
        if changed("temperature", "tint"):
            lin = lin * _wb_gains(p["temperature"], p["tint"])
        x = _lin_to_srgb(lin)

    # 2. black and white (a channel mix, like a colour filter on the lens)
    if p["mono"] > 1e-6:
        mix = np.array([p["mono_r"], p["mono_g"], p["mono_b"]], np.float32)
        mix = mix / max(float(mix.sum()), 1e-6)
        m = np.clip(np.tensordot(x, mix, axes=([-1], [0])), 0, 1)[..., None]
        x = x * (1 - p["mono"]) + m * p["mono"]

    # 3. contrast on luma around the pivot (hue preserving): symmetric power curve, black and white stay fixed
    if changed("contrast"):
        Y = np.clip(_luma(x), 1e-4, 1.0)
        pv, c = float(p["pivot"]), float(p["contrast"])
        lo = pv * (Y / pv) ** c
        hi = 1.0 - (1.0 - pv) * ((1.0 - Y) / (1.0 - pv)) ** c
        Y2 = np.where(Y < pv, lo, hi)
        x = x * (Y2 / Y)[..., None]

    # 4. ASC CDL
    if changed("slope_r", "slope_g", "slope_b", "offset_r", "offset_g", "offset_b", "power_r", "power_g", "power_b",
               "cdl_sat"):
        slope = np.array([p["slope_r"], p["slope_g"], p["slope_b"]], np.float32)
        offset = np.array([p["offset_r"], p["offset_g"], p["offset_b"]], np.float32)
        power = np.array([p["power_r"], p["power_g"], p["power_b"]], np.float32)
        x = np.power(np.clip(x * slope + offset, 0, 1), power)
        if changed("cdl_sat"):
            Yc = _luma(x)[..., None]
            x = Yc + (x - Yc) * np.float32(p["cdl_sat"])

    # 5. colour balance (chroma only, luma-neutral), weighted by tone
    if changed("shadow_amt", "mid_amt", "high_amt"):
        Y = np.clip(_luma(x), 0, 1)
        piv = 0.5 + 0.25 * float(p["balance"])
        ws = np.clip(1.0 - Y / piv, 0, 1) ** 1.5
        wh = np.clip((Y - piv) / (1.0 - piv), 0, 1) ** 1.2
        wm = np.clip(1.0 - ws - wh, 0, 1)
        add = np.zeros_like(x)
        if abs(p["shadow_amt"]) > 1e-9:
            add += (ws * p["shadow_amt"])[..., None] * _hue_vec(p["shadow_hue"])
        if abs(p["mid_amt"]) > 1e-9:
            add += (wm * p["mid_amt"])[..., None] * _hue_vec(p["mid_hue"])
        if abs(p["high_amt"]) > 1e-9:
            add += (wh * p["high_amt"])[..., None] * _hue_vec(p["high_hue"])
        x = x + add

    # 6. saturation, vibrance, tone-dependent saturation, gamut roll-off (on luma / chroma)
    if changed("saturation", "vibrance", "shadow_sat", "high_sat", "sat_rolloff"):
        x = np.clip(x, 0, 1)
        Y = _luma(x)
        C = x - Y[..., None]
        sat = np.full(Y.shape, np.float32(p["saturation"]), np.float32)
        if changed("shadow_sat"):
            sat = sat * (1.0 + (p["shadow_sat"] - 1.0) * np.clip(1.0 - Y / 0.4, 0, 1) ** 1.3)
        if changed("high_sat"):
            sat = sat * (1.0 + (p["high_sat"] - 1.0) * np.clip((Y - 0.6) / 0.4, 0, 1) ** 1.2)
        if changed("vibrance"):
            mag = np.clip(x.max(-1) - x.min(-1), 0, 1)
            sat = sat * (1.0 + p["vibrance"] * (1.0 - mag) ** 1.5)
        if changed("sat_rolloff"):
            mag = np.clip(x.max(-1) - x.min(-1), 0, 1)
            sat = sat * (1.0 - p["sat_rolloff"] * np.clip((mag - 0.45) / 0.55, 0, 1) ** 2 * 0.25)
        x = Y[..., None] + C * np.maximum(sat, 0)[..., None]

    # 7. skin hue pull, hue bands, dye density (HSV)
    band_keys = [f"{a}_{b}" for a in ("hue", "sat", "lum") for b in BANDS]
    if changed("skin_pull", "density", *band_keys):
        hsv = cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        gate = np.clip(s / 0.12, 0, 1)
        if changed("skin_pull"):
            skinw = np.exp(-((h - 24) / 16) ** 2) * np.clip((s - 0.08) / 0.12, 0, 1) * np.clip((0.85 - s) / 0.2, 0, 1)
            h = h + (24 - h) * p["skin_pull"] * skinw
        if changed(*band_keys):
            wsum = np.zeros_like(h)
            nh = np.zeros_like(h)
            ns = np.zeros_like(h)
            nl = np.zeros_like(h)
            for b, c in zip(BANDS, BAND_HUE):
                dh = np.mod(h - c + 180.0, 360.0) - 180.0
                w = np.exp(-(dh / BAND_SIGMA) ** 2)
                wsum += w
                nh += w * p[f"hue_{b}"]
                ns += w * (p[f"sat_{b}"] - 1.0)
                nl += w * (p[f"lum_{b}"] - 1.0)
            norm = np.maximum(wsum, 1.0)
            h = h + nh / norm * gate
            s = s * (1.0 + ns / norm * gate)
            v = v * (1.0 + nl / norm * gate)
        if changed("density"):
            v = v * (1.0 - p["density"] * 0.35 * np.clip(s - 0.25, 0, 1))
        hsv = np.stack([np.mod(h, 360.0), np.clip(s, 0, 1), np.clip(v, 0, 1)], -1).astype(np.float32)
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # 8. fade (black lift, white level) and the highlight knee
    if changed("black_lift", "white_level", "hi_comp"):
        x = np.clip(x, 0, 1)
        if p["hi_comp"] > 0:
            k = float(p["hi_knee"])
            t = np.clip((x - k) / max(1.0 - k, 1e-3), 0, 1)
            x = x - p["hi_comp"] * (1.0 - k) * t * t
        lift, wl = float(p["black_lift"]), float(p["white_level"])
        x = lift + x * (wl - lift)

    x = np.clip(x, 0, 1)

    # 9. skin protection: blend the whole grade back on skin
    if p["skin_protect"] > 1e-6:
        m = (skin_mask(x0) * p["skin_protect"])[..., None]
        x = x * (1 - m) + np.clip(x0, 0, 1) * m
    return x.astype(np.float32)
