"""Grade Match (video).

Matches the colours of a generated video back to the plate it was made from.
Per frame and per channel it fits  result * gain + offset ~= plate  on the pixels that should be
unchanged (the set), then applies that grade to the whole frame. Subjects that were changed on
purpose (creature, costume) are excluded from the measurement with an optional mask, or ignored
automatically by a robust fit (pixels that differ a lot from the plate are dropped).

Fit "curve": instead of the straight line, a smooth monotone tone curve per channel measured on the unchanged set
(median plate value per render-value band, robust pixels only). A render often has a stronger tone curve than its
plate; a straight line then lifts every black and caps every white, the curve does not.
protect_black_white: outside the tonal range the set was measured on (2nd to 98th percentile) the grade runs out
to pure black / pure white, so tones darker or brighter than anything in the set keep their black / white.

The grade is measured on an area-averaged proxy (long edge 640 px) and applied at full resolution as a per-frame
lookup curve (65 points per channel), smoothed over time. No hidden resize: the plate must have exactly the size
of the result (Plate Align with output 'plate (1:1)' in front); the optional mask may be smaller but must have
the same aspect ratio.
"""
import cv2
import numpy as np
import torch

from ._utils import INPLACE_TOOLTIP, check_same, inplace_buffer, inplace_info, mask_np, progress, rgb

PROXY_LONG_EDGE = 640   # the grade is measured on a proxy of this size (area-averaged); applied at full res
GRID = np.linspace(0.0, 1.0, 65)


def _fit_all(a, b, offset_only):
    """least squares b = g*a + o for all 3 channels at once (closed form). a, b: (P,3). Returns (3,2)."""
    ma, mb = a.mean(0), b.mean(0)
    p = np.empty((3, 2))
    if offset_only:
        p[:, 0] = 1.0
    else:
        da = a - ma
        var = (da * da).mean(0)
        cov = (da * (b - mb)).mean(0)
        g = np.where(var > 1e-8, cov / np.maximum(var, 1e-12), 1.0)
        p[:, 0] = np.clip(g, 0.5, 2.0)
    p[:, 1] = mb - p[:, 0] * ma
    return p


def _proxy(x, pw, ph):
    if x.shape[1] == pw and x.shape[0] == ph:
        return np.asarray(x, np.float32)
    return cv2.resize(np.asarray(x, np.float32), (pw, ph), interpolation=cv2.INTER_AREA)


def _robust_set(img, ref, valid, offset_only=False, robust=True):
    """img, ref: (h,w,3) float proxies; valid: (h,w) bool or None.
    Returns line params (3,2) [gain, offset], the share of measured pixels that match the plate within 0.05
    after the grade, and the pixels the fit trusted (render, plate) - for the curve."""
    a, b = img.reshape(-1, 3), ref.reshape(-1, 3)
    if valid is not None:
        v = valid.reshape(-1)
        if v.sum() > 500:
            a, b = a[v], b[v]
    keep = np.ones(len(a), bool)
    p = _fit_all(a, b, offset_only)
    if robust:
        for _ in range(3):
            res = np.abs(a * p[:, 0] + p[:, 1] - b).max(1)
            thr = max(0.02, 2.5 * np.median(res[keep]) * 1.4826)
            nk = res < thr
            if nk.sum() < 500:
                break
            keep = nk
            p = _fit_all(a[keep], b[keep], offset_only)
    res = np.abs(a * p[:, 0] + p[:, 1] - b).max(1)
    return p, float((res < 0.05).mean()), a[keep], b[keep]


def _lut(p, A, B, curve, protect, bands=24):
    """Lookup curve (3, len(GRID)) for one frame. p = line params (3,2); A, B = trusted render / plate pixels."""
    lut = np.empty((3, len(GRID)))
    for c in range(3):
        g_, o_ = p[c]
        a, b = A[:, c], B[:, c]
        f = g_ * GRID + o_
        if curve and len(a) > 2000:
            qs = np.unique(np.percentile(a, np.linspace(0.5, 99.5, bands + 1)))
            xs, ys = [], []
            for lo, hi in zip(qs[:-1], qs[1:]):
                m = (a >= lo) & (a < hi)
                if m.sum() >= 30:
                    xs.append(float(np.median(a[m])))
                    ys.append(float(np.median(b[m])))
            if len(xs) >= 4:
                xs, ys = np.array(xs), np.maximum.accumulate(np.array(ys))      # monotone
                inside = np.interp(GRID, xs, ys)
                f = np.where(GRID < xs[0], ys[0] + g_ * (GRID - xs[0]),
                             np.where(GRID > xs[-1], ys[-1] + g_ * (GRID - xs[-1]), inside))
        if protect > 0 and len(a) > 100:
            xl = float(np.clip(np.percentile(a, 2), 0.02, 0.3))
            xh = float(np.clip(np.percentile(a, 98), max(0.7, xl + 0.1), 0.98))
            fl, fh = np.interp(xl, GRID, f), np.interp(xh, GRID, f)
            lo = np.clip(fl, 0, 1) * GRID / xl
            hi = np.clip(fh, 0, 1) + (GRID - xh) * (1 - np.clip(fh, 0, 1)) / (1 - xh)
            f = np.where(GRID < xl, f + (lo - f) * protect, np.where(GRID > xh, f + (hi - f) * protect, f))
        lut[c] = np.clip(f, 0, 1)
    return lut


def grade_match_frames(images, refs, masks=None, mask_grow=24, offset_only=False, robust=True,
                       temporal_smooth=9, strength=1.0, min_match=0.7, on_frame=None, out=None,
                       curve=False, protect=1.0):
    """images: (N,H,W,3) float 0..1 (result). refs: (M,H',W',3) float 0..1 (plate), same size as images (no resize);
    frame i uses ref min(i, M-1). masks: None or (K,H,W) - white = changed on purpose, excluded.
    min_match: share of the set that has to match the plate after the grade. Below it the set has changed
    (relight, new environment): the frame takes the median grade of the matching frames; if fewer than half
    of the frames match, the clip is returned unchanged.
    curve: monotone tone curve instead of the straight line. protect: keep black / white beyond the set's range.
    out: optional (N,H,W,3) float32 buffer for the result. on_frame(step): 2N steps.
    Returns (graded images, line params (N,3,2), match (N,), applied: bool)."""
    n, h, w = images.shape[:3]
    check_same("plate", (h, w), refs.shape[1:3])
    if masks is not None:
        check_same("mask", (h, w), masks.shape[1:3], exact=False)
    s = min(1.0, PROXY_LONG_EDGE / max(h, w))
    pw, ph = max(1, round(w * s)), max(1, round(h * s))
    g = int(round(mask_grow * s))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2) if g > 0 else None
    params = np.zeros((n, 3, 2))
    luts = np.zeros((n, 3, len(GRID)))
    match = np.zeros(n)
    for i in range(n):
        valid = None
        if masks is not None:
            m = (_proxy(masks[min(i, len(masks) - 1)], pw, ph) > 0.5).astype(np.uint8)
            if k is not None:
                m = cv2.dilate(m, k)
            valid = m == 0
        params[i], match[i], A, B = _robust_set(_proxy(images[i], pw, ph), _proxy(refs[min(i, len(refs) - 1)], pw, ph),
                                                valid, offset_only, robust)
        luts[i] = _lut(params[i], A, B, curve and not offset_only, protect)
        if on_frame:
            on_frame(i)
    good = match >= min_match
    if good.mean() < 0.5:
        if on_frame:
            on_frame(2 * n - 1)
        return images, np.tile([1.0, 0.0], (n, 3, 1)), match, False
    params[~good] = np.median(params[good], axis=0)
    luts[~good] = np.median(luts[good], axis=0)
    if temporal_smooth > 1 and n > 1:
        r_ = temporal_smooth // 2
        sm, sl = np.empty_like(params), np.empty_like(luts)
        for i in range(n):
            sm[i] = params[max(0, i - r_):i + r_ + 1].mean(0)
            sl[i] = luts[max(0, i - r_):i + r_ + 1].mean(0)
        params, luts = sm, sl
    ident = np.array([1.0, 0.0])
    params = ident + (params - ident) * strength
    luts = GRID + (luts - GRID) * strength
    if out is None:
        out = np.empty(images.shape, np.float32)
    for i in range(n):
        src = np.asarray(images[i], np.float32)
        for c in range(3):
            out[i][..., c] = np.interp(src[..., c], GRID, luts[i, c])
        if on_frame:
            on_frame(n + i)
    return out, params, match, True


class GradeMatch:
    """Grade the AI result back to the plate's colours (for shots where the set stays the same)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "AI result (any length)."}),
                "plate": ("IMAGE", {"tooltip": "Original plate, same size as the result (no resize - use Plate Align 'plate (1:1)' first); frame i uses plate frame i (last frame repeated)."}),
                "fit": (["gain + offset", "offset only", "curve"], {"default": "gain + offset", "tooltip": "curve (recommended): smooth tone curve per channel measured on the set - follows the render's stronger contrast without lifting blacks / capping whites. gain + offset: straight line. offset only: colour shift only."}),
                "robust": ("BOOLEAN", {"default": True, "tooltip": "Ignore pixels that differ a lot from the plate (the changed subject). Lets the node work without a mask."}),
                "temporal_smooth": ("INT", {"default": 9, "min": 1, "max": 99, "step": 2, "tooltip": "Average the grade over this many frames (no flicker)."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "mask_grow": ("INT", {"default": 24, "min": 0, "max": 256, "tooltip": "Extra margin around the mask that is left out of the measurement."}),
                "min_match": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Safety: share of the frame that has to match the plate after the grade. If the set was changed on purpose (relight, new environment) fewer pixels match and the clip passes through unchanged."}),
            },
            "optional": {
                "in_place": ("BOOLEAN", {"default": False, "tooltip": INPLACE_TOOLTIP}),
                "changed_mask": ("MASK", {"tooltip": "White = changed on purpose (creature, costume). Left out of the measurement. Optional."}),
                "protect_black_white": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = tones darker / brighter than anything in the set keep their black / white (new smoke, fire, sparks keep their contrast). 0 = the grade continues as measured (blacks lifted / whites capped when the gain is below 1)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Comp"
    DESCRIPTION = ("Matches the colours of a generated video back to its plate: fits a grade (line or tone curve) per frame and "
                   "channel on the unchanged set and applies it to the whole frame. For shots where the set stays the same.")

    def run(self, images, plate, fit, robust, temporal_smooth, strength, mask_grow, min_match, in_place=False, changed_mask=None, protect_black_white=1.0):
        imgs = rgb(images)
        refs = rgb(plate)
        buf = inplace_buffer(in_place, images, imgs)   # shares memory with the incoming tensor - overwritten frame by frame
        out, p, match, applied = grade_match_frames(imgs, refs, mask_np(changed_mask), mask_grow, fit == "offset only", robust,
                                                    temporal_smooth, strength, min_match, progress(2 * len(imgs)), out=buf,
                                                    curve=(fit == "curve"), protect=protect_black_white)
        if not applied:
            info = (f"NOT APPLIED - only {np.median(match) * 100:.0f}% of the frame matches the plate (min {min_match * 100:.0f}%): "
                    f"the set was changed on purpose (relight / new environment). Output = input.")
        else:
            g = p[:, :, 0].mean(0)
            o = p[:, :, 1].mean(0) * 255
            info = (f"{len(out)} frames · plate match {np.median(match) * 100:.0f}% · mean gain R {g[0]:.3f} G {g[1]:.3f} B {g[2]:.3f} · "
                    f"mean offset R {o[0]:+.1f} G {o[1]:+.1f} B {o[2]:+.1f} (0-255) · {int((match < min_match).sum())} frames used the clip grade · fit {fit} · black/white protect {protect_black_white:.2f}")
        info += inplace_info(in_place, buf)
        return (images if buf is not None else torch.from_numpy(out), info)


NODE_CLASS_MAPPINGS = {"MickmumpitzGradeMatch": GradeMatch}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzGradeMatch": "Grade Match"}
