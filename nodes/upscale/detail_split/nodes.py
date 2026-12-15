"""ComfyUI node: Detail Split. See core.py for how it works."""
import torch

import comfy.model_management as mm
import comfy.utils

from .core import auto_sigma, split


class DetailSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "upscaled": ("IMAGE", {"tooltip": "The upscaler's result (e.g. SeedVR2). Only its fine detail is used."}),
                "source": ("IMAGE", {"tooltip": "The clip the upscaler started from, at any size, frame for frame the "
                                                "same as 'upscaled'. It is enlarged with Lanczos to the upscale's size "
                                                "and gives shapes, colour and light."}),
                "sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 32.0, "step": 0.05,
                                    "tooltip": "Border between coarse and fine layer, in px of the output. 0 = auto: "
                                               "longer side / 1920 (2 at 4K). Bigger lets more of the upscaler's "
                                               "re-drawing back in. Works below 1 too."}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                     "tooltip": "0 = plain Lanczos, 1 = the full split. Mick's settings: 1.0 for 3-4x, "
                                                "0.5 for 2x real footage, 0.7 for 2x AI clips."}),
                "brightness_only": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                              "tooltip": "1 = the detail adds light and dark only, all colour comes "
                                                         "from Lanczos (best: no colour speckle or fringes). 0 = the "
                                                         "upscaler's colour detail too."}),
                "mid_band": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "0 = off. Also takes the mid band (sigma .. 2 x sigma) from the "
                                                  "upscaler: more texture, less faithful. 0.3-0.6 only for crisp "
                                                  "textures from very low-res sources."}),
                "smooth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": "0 = off. Smooths the coarse layer (blur at 4 x sigma), retouch-style; "
                                                "the fine detail goes back on top. Whole frame, no mask: 0.2-0.3."}),
                "frames_per_step": ("INT", {"default": 8, "min": 1, "max": 256, "step": 1,
                                            "tooltip": "Frames worked on at once. Lower uses less GPU memory; the "
                                                       "result is the same."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_TOOLTIPS = ("Lanczos's shapes and colour with the upscaler's fine detail.",)
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale"
    DESCRIPTION = ("Mick's detail split as one node: coarse layer (shapes, colour, light, motion) from a Lanczos "
                   "enlargement of the source, fine layer (edges, pores, hair) from the upscaler. Throws away the "
                   "upscaler's colour shift, re-drawing and coarse flicker. Same result as the detail-split workflow "
                   "v02 chain, a few frames at a time.")

    def run(self, upscaled, source, sigma, detail, brightness_only, mid_band, smooth, frames_per_step):
        n, h, w, _ = upscaled.shape
        if source.shape[0] != n:
            raise ValueError(f"Detail Split: 'source' has {source.shape[0]} frames, 'upscaled' has {n}. "
                             "They must be the same frames.")
        s = sigma if sigma > 0 else auto_sigma(w, h)
        device = mm.get_torch_device()
        out = torch.empty((n, h, w, 3), dtype=torch.float32)
        bar = comfy.utils.ProgressBar(n)
        for i in range(0, n, frames_per_step):
            mm.throw_exception_if_processing_interrupted()
            j = min(n, i + frames_per_step)
            src = source[i:j, ..., :3].movedim(-1, 1)
            lanczos = comfy.utils.common_upscale(src, w, h, "lanczos", "disabled")  # = ImageScale, lanczos
            up = upscaled[i:j, ..., :3].movedim(-1, 1)
            res = split(lanczos.to(device, torch.float32), up.to(device, torch.float32), s,
                        detail, brightness_only, mid_band, smooth)
            out[i:j] = res.movedim(1, -1).to("cpu", torch.float32)
            bar.update_absolute(j, n)
        return (out,)


NODE_CLASS_MAPPINGS = {"MickmumpitzDetailSplit": DetailSplit}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzDetailSplit": "Detail Split (Lanczos shapes + upscaler detail)"}
