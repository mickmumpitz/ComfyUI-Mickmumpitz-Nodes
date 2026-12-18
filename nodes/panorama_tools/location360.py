"""H3R 360 nodes (imported from the stand-alone ComfyUI-H3R-Location360 pack): the CPU parts of the H3R-360 workflow (leftover-green
check, rectilinear camera views, wrap padding for upscalers, photo -> ERP canvas, boundary harmonize). Math in erp360_core.py
(numpy + OpenCV). Images are ComfyUI IMAGE tensors [B, H, W, 3] float 0..1; the first image of a batch is used.

The node IDs (H3R360...), input names, defaults and outputs are those of the stand-alone pack, so saved workflows keep loading;
only the menu category moved from H3R/360 to Mickmumpitz/Panorama.

H3R360CanvasFromPhoto and H3R360Harmonize are numpy ports of two nodes this pack already has in nodes.py (Perspective to Pano Warp,
MickmumpitzPanoWarp, and Harmonize Boundary, MickmumpitzPanoHarmonizeBoundary) with fewer inputs and other input / output names."""
import numpy as np
import torch

from . import erp360_core as ec

CATEGORY = "Mickmumpitz/Panorama"


def _np(img):
    return (img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)


def _t(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0)[None]


class H3R360CanvasFromPhoto:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "width": ("INT", {"default": 1408, "min": 256, "max": 8192, "step": 16, "tooltip": "1408 x 704 = the ERP LoRA's training size."}),
            "height": ("INT", {"default": 704, "min": 128, "max": 4096, "step": 16}),
            "h_fov_deg": ("FLOAT", {"default": 75.0, "min": 10.0, "max": 170.0, "step": 0.5,
                                    "tooltip": "Horizontal field of view of the photo (75 = a 16:9 H3-Image still; 35 mm photo = 54)."}),
        }, "optional": {
            "yaw_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0}),
            "pitch_deg": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("canvas", "known_mask", "info")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = "Perspective photo -> 2:1 equirect canvas, everything else pure #00ff00 (the ERP LoRA's 'Picture 1')."

    def build(self, image, width, height, h_fov_deg, yaw_deg=0.0, pitch_deg=0.0):
        canvas, known, info = ec.canvas_from_photo(_np(image), width, height, h_fov_deg, yaw_deg, pitch_deg)
        note = f"{info['known_pct']:.1f} % of the canvas is the photo" + (" (below ~5 %: weak case, use a wider hFOV or a wider photo)"
                                                                         if info["known_pct"] < 5 else "")
        print(f"[H3R-360] canvas: {note}")
        return (_t(canvas), torch.from_numpy(known.astype(np.float32))[None], note)


class H3R360Harmonize:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pano": ("IMAGE",), "canvas": ("IMAGE",), "known_mask": ("MASK",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("pano", "info")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Removes the colour / brightness step between the placed photo and the generated rest (smooth field, wraps the seam)."

    def run(self, pano, canvas, known_mask, strength):
        out, mx = ec.harmonize_boundary(_np(pano), _np(canvas), known_mask[0].cpu().numpy() > 0.5, strength)
        return (_t(out), f"max correction {mx}/255")


class H3R360GreenCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pano": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "BOOLEAN", "FLOAT")
    RETURN_NAMES = ("report", "ok", "green_pct")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Leftover #00ff00 fill in the pano (a top band can stay green): ok = False -> new seed or a scene line."

    def run(self, pano):
        r = ec.green_check(_np(pano))
        txt = ("OK: " if r["ok"] else "GREEN LEFT, try another SEED: ") + r["why"] + \
            f" (all {r['green_pct']} %, top {r['top_band_pct']} %, bottom {r['bottom_band_pct']} %)"
        print(f"[H3R-360] {txt}")
        return (txt, bool(r["ok"]), float(r["green_pct"]))


class H3R360View:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pano": ("IMAGE",),
            "yaw_deg": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 1.0,
                                  "tooltip": "0 = the photo's direction (pano centre), + = turn right, 180 = reverse angle."}),
            "focal_mm": ("FLOAT", {"default": 50.0, "min": 10.0, "max": 300.0, "step": 1.0,
                                   "tooltip": "Full-frame equivalent on the long side: 35 = wide (54 deg), 50 = medium (40 deg), 65 = close."}),
            "width": ("INT", {"default": 1344, "min": 64, "max": 8192, "step": 16}),
            "height": ("INT", {"default": 768, "min": 64, "max": 8192, "step": 16}),
        }, "optional": {
            "shift_y": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Lens shift (+ = frame moves up), keeps verticals straight. Prefer over pitch."}),
            "pitch_deg": ("FLOAT", {"default": 0.0, "min": -89.0, "max": 89.0, "step": 1.0, "tooltip": "Tilt: verticals converge. Keep 0."}),
            "allow_wide": ("BOOLEAN", {"default": False, "tooltip": "Below 28 mm only when this is on (wide-angle look)."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("view", "info")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "A true rectilinear camera view out of the 360 pano (straight lines stay straight), for a shot's reference or start frame."

    def run(self, pano, yaw_deg, focal_mm, width, height, shift_y=0.0, pitch_deg=0.0, allow_wide=False):
        if focal_mm < ec.MIN_FOCAL_MM and not allow_wide:
            print(f"[H3R-360] view: {focal_mm} mm is below {ec.MIN_FOCAL_MM} mm, using {ec.MIN_FOCAL_MM} mm (switch allow_wide on for wider)")
            focal_mm = ec.MIN_FOCAL_MM
        v, info = ec.erp_view(_np(pano), yaw_deg, pitch_deg, focal_mm, width, height, shift_y=shift_y, allow_wide=allow_wide)
        txt = (f"yaw {info['yaw_deg']:+.0f} | {focal_mm:g} mm = {info['hfov_deg']:.1f} deg | {width}x{height} | "
               f"{info['src_px_per_out_px_centre']:.2f} pano px per view px" + (" (soft: fine as a background, the video redraws the detail)" if info["src_px_per_out_px_centre"] < 0.35 else ""))
        return (_t(v), txt)


class H3R360WrapPad:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"pano": ("IMAGE",), "pad": ("INT", {"default": 64, "min": 0, "max": 1024, "step": 8})}}

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("padded", "pad")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Wraps the left/right seam into a margin so an upscaler sees both sides; cut it off with H3R360WrapCrop."

    def run(self, pano, pad):
        p = int(pad)
        return (torch.cat([pano[:, :, -p:], pano, pano[:, :, :p]], 2) if p else pano, p)


class H3R360WrapCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "pad": ("INT", {"default": 64, "min": 0, "max": 1024}),
                             "original": ("IMAGE", {"tooltip": "The pano before padding (sets the scale)."})}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("pano",)
    FUNCTION = "run"
    CATEGORY = CATEGORY

    def run(self, image, pad, original):
        p = int(pad)
        s = image.shape[2] / (original.shape[2] + 2 * p)
        x0 = int(round(p * s))
        return (image[:, :, x0: x0 + int(round(original.shape[2] * s))],)


NODE_CLASS_MAPPINGS = {
    # Kept for workflows saved with the stand-alone pack (H3R-360). Same job as MickmumpitzPanoWarp (fill #00ff00) and
    # MickmumpitzPanoHarmonizeBoundary, with the stand-alone pack's inputs and outputs.
    "H3R360CanvasFromPhoto": H3R360CanvasFromPhoto,
    "H3R360Harmonize": H3R360Harmonize,
    "H3R360GreenCheck": H3R360GreenCheck,
    "H3R360View": H3R360View,
    "H3R360WrapPad": H3R360WrapPad,
    "H3R360WrapCrop": H3R360WrapCrop,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3R360CanvasFromPhoto": "H3R 360 · Canvas from Photo",
    "H3R360Harmonize": "H3R 360 · Harmonize Boundary",
    "H3R360GreenCheck": "H3R 360 · Leftover Green Check",
    "H3R360View": "H3R 360 · Camera View (rectilinear)",
    "H3R360WrapPad": "H3R 360 · Wrap Pad (for upscalers)",
    "H3R360WrapCrop": "H3R 360 · Wrap Crop",
}
