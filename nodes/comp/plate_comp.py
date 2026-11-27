"""Plate Comp (video).

Puts the plate back wherever the AI result should not change anything: result inside the mask, plate outside.
The mask is grown and feathered; with use_mask_if_given on (default) and a mask connected that is all.

Otherwise the changed areas are detected and added: per frame it blurs plate and result slightly, takes their difference and keeps everything above a
threshold as "changed". The difference falls apart into separate blobs; with a mask connected only the
blobs that touch the mask are kept, so the mask grows exactly where the AI made the subject bigger
(a longer car, arms swinging out) while noise elsewhere in the set (leaves, facades, grain) is ignored.
Mask + kept blobs are grown and feathered and returned at the size of the result.

The measurement runs at a reduced width (analysis_width) - fast and light on RAM even for 2688 px upscales.

No hidden resize or crop: the plate must have exactly the size of the result (Plate Align with output
'plate (1:1)' in front does that); a mask may be smaller but must have the same aspect ratio.

Comp is the first output: a bypassed node hands the input in the same slot to each output, so a bypass
passes the render through instead of the plate.
"""
import cv2
import numpy as np
import torch

from ._utils import INPLACE_TOOLTIP, check_same, inplace_buffer, inplace_info, mask_np, progress, rgb


def _prep(img, w, h, blur):
    x = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    if blur > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur)
    return x


def _grow_feather(m, W, H, g, feather):
    """uint8 mask at analysis size -> grown, scaled up to (W, H), feathered, float 0..1."""
    if g > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return np.clip(m, 0, 1)


def comp_mask_frame(result, plate, mask=None, threshold=0.18, blur=2.0, touch_only=True,
                      min_blob=40, grow=24, feather=8.0, analysis_width=1344, mask_only=False):
    """result, plate: (H,W,3) float 0..1 (plate must have the same size); mask: (H',W') float or None.
    Returns the comp mask (H,W) float 0..1 at the size of the result (white = take the result)."""
    H, W = result.shape[:2]
    aw = min(analysis_width, W)
    ah = max(1, round(H * aw / W))
    g = int(round(grow * (aw / W)))
    if mask_only and mask is not None:
        m = (cv2.resize(mask, (aw, ah), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255
        return _grow_feather(m, W, H, g, feather)
    r = _prep(result, aw, ah, blur)
    p = _prep(plate, aw, ah, blur)
    diff = (np.abs(r - p).max(2) > threshold).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    base = None
    if mask is not None:
        base = cv2.resize(mask, (aw, ah), interpolation=cv2.INTER_LINEAR) > 0.5
    n, lab, st, _ = cv2.connectedComponentsWithStats(diff, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= min_blob
    keep[0] = False
    if base is not None and touch_only:
        t = np.zeros(n, bool)
        t[np.unique(lab[base & (lab > 0)])] = True
        keep &= t
    m = keep[lab]
    if base is not None:
        m |= base
    return _grow_feather(m.astype(np.uint8) * 255, W, H, g, feather)


def comp_mask_frames(results, plates, masks=None, on_frame=None, **kw):
    """results: (N,H,W,3); plates: (M,H',W',3) - frame i uses plate min(i, M-1); masks: None or (K,H'',W'').
    Returns (N,H,W) float 0..1."""
    n, H, W = results.shape[:3]
    out = np.empty((n, H, W), np.float32)
    for i in range(n):
        pl = plates[min(i, len(plates) - 1)]
        check_same("plate", (H, W), pl.shape[:2])
        mk = masks[min(i, len(masks) - 1)] if masks is not None else None
        if mk is not None:
            check_same("mask", (H, W), mk.shape[:2], exact=False)
        out[i] = comp_mask_frame(results[i], pl, mk, **kw)
        if on_frame:
            on_frame(i)
    return out


class PlateComp:
    """Comp from plate vs. AI result: plate where nothing changed, result inside your mask + touching changes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "AI result (e.g. the upscaled RAW). The mask comes out at this size."}),
                "plate": ("IMAGE", {"tooltip": "Original plate, same size, framing and timing as the result (no resize - use Plate Align 'plate (1:1)' first); frame i uses plate frame i (last frame repeated)."}),
                "threshold": ("FLOAT", {"default": 0.18, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "How different a pixel has to be to count as changed (0.18 ≈ 45 of 255). Higher = only clear changes."}),
                "touch_only": ("BOOLEAN", {"default": True, "tooltip": "Only keep changed areas that touch the mask (needs a mask). Ignores noise elsewhere in the set."}),
                "grow": ("INT", {"default": 24, "min": 0, "max": 512, "tooltip": "Grow the final mask by this many pixels (at the size of the result)."}),
                "feather": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 128.0, "step": 0.5, "tooltip": "Soft edge (blur radius in pixels)."}),
                "blur": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.5, "tooltip": "Blur before comparing (at analysis size) - hides grain and compression noise."}),
                "min_blob": ("INT", {"default": 40, "min": 0, "max": 100000, "tooltip": "Ignore changed spots smaller than this (pixels at analysis size)."}),
                "analysis_width": ("INT", {"default": 1344, "min": 256, "max": 8192, "step": 16, "tooltip": "Width the comparison runs at. 1344 is fast and light on RAM; the mask is scaled back up."}),
                "use_mask_if_given": ("BOOLEAN", {"default": True, "tooltip": "On: with a mask connected the comp uses only that mask (grown + feathered, the classic comp); without a mask the changed areas are detected automatically. Off: always add the detected changes to the mask."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "White = the subject that may change (car, creature). Always part of the result. Optional - without it every changed area counts."}),
                "in_place": ("BOOLEAN", {"default": False, "tooltip": INPLACE_TOOLTIP}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("comp", "mask", "info")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Comp"
    DESCRIPTION = ("Comp from plate vs. AI result: plate where the mask is black, result where it is white. The mask is your mask "
                   "plus every changed area that touches it, grown and feathered. Bypassing the node passes the render through.")

    def run(self, images, plate, threshold, touch_only, grow, feather, blur, min_blob, analysis_width, use_mask_if_given, mask=None, in_place=False):
        res = rgb(images)
        pl = rgb(plate)
        mk = mask_np(mask)
        n = len(res)
        tick = progress(2 * n)
        m = comp_mask_frames(res, pl, mk, on_frame=tick, threshold=threshold, blur=blur,
                               touch_only=touch_only and mk is not None, min_blob=min_blob, grow=grow,
                               feather=feather, analysis_width=analysis_width,
                               mask_only=use_mask_if_given and mk is not None)
        buf = inplace_buffer(in_place, images, res)
        comp = res if buf is not None else np.empty_like(res)
        for i in range(n):              # the mask is complete before the first frame is overwritten
            a = m[i][..., None]
            comp[i] = res[i] * a + pl[min(i, len(pl) - 1)] * (1 - a)
            tick(n + i)
        info = (f"{n} frames · mask covers {float(m.mean()) * 100:.1f}% of the frame on average · "
                f"{('your mask only' if use_mask_if_given else 'grown from your mask') if mk is not None else 'no mask: changes detected automatically'}"
                f"{' (touching areas only)' if touch_only and mk is not None and not use_mask_if_given else ''}"
                f"{inplace_info(in_place, buf)}")
        return (images if buf is not None else torch.from_numpy(comp), torch.from_numpy(m), info)


NODE_CLASS_MAPPINGS = {"MickmumpitzPlateComp": PlateComp}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzPlateComp": "Plate Comp"}
