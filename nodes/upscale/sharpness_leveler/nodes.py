"""ComfyUI node: Sharpness Leveler. See core.py for how it works."""
import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils

from .core import DEFAULTS, REFERENCE_SIDE, level

# brightness from RGB (BT.709, the HD / 4K standard). The change is added to R, G and B equally, which changes
# brightness only: colour (Cb, Cr) stays exactly as it was, like the film's brightness-plane-only leveler.
_LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


class SharpnessLeveler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Video frames whose sharpness pulses from frame to frame "
                                                "(some frames crisper or softer than their neighbours)."}),
                "mode": (["both", "down"], {"default": DEFAULTS["mode"],
                                            "tooltip": "both = turn too-sharp frames down AND lift too-soft frames "
                                                       "up to their neighbours' level (the film's setting). "
                                                       "down = only ever turn detail down."}),
                "window": ("INT", {"default": DEFAULTS["window"], "min": 1, "max": 12, "step": 1,
                                   "tooltip": "How many frames before and after each frame set the target level. "
                                              "3 (seven frames in all) is the film's setting."}),
                "min_gain": ("FLOAT", {"default": DEFAULTS["min_gain"], "min": 0.1, "max": 1.0, "step": 0.05,
                                       "tooltip": "The most a frame's fine detail may be turned down "
                                                  "(0.6 = to 60 %)."}),
                "max_gain": ("FLOAT", {"default": DEFAULTS["max_gain"], "min": 1.0, "max": 3.0, "step": 0.05,
                                       "tooltip": "The most a frame's fine detail may be turned up "
                                                  "(1.4 = to 140 %). Not used in mode 'down'."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    OUTPUT_TOOLTIPS = ("The frames with even sharpness. Colour and big shapes are unchanged.",)
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale"
    DESCRIPTION = ("Evens out sharpness that pulses from frame to frame after AI upscaling. Each frame's own finest "
                   "detail is turned up or down to match its neighbours; frames are never mixed, so nothing ghosts. "
                   "Brightness only, colour untouched. Runs on the CPU. In the benchmark film it ran after the "
                   "Detail Stabilizer (full strength).")

    def run(self, images, mode, window, min_gain, max_gain):
        n, h, w, _ = images.shape
        src = images[..., :3].to("cpu", torch.float32)
        out = torch.empty_like(src)
        k = max(h, w) / REFERENCE_SIDE          # sizes are for 4K; other sizes scale with the longest side
        bar = comfy.utils.ProgressBar(2 * n)

        def get(i):
            return np.ascontiguousarray(src[i].numpy() @ _LUMA)

        def put(i, y):
            delta = torch.from_numpy(y - get(i)).unsqueeze(-1)
            out[i] = (src[i] + delta).clamp_(0.0, 1.0)

        def progress(i, total):
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(i, total)

        level(get, n, put, k=k, mode=mode, tw=window, gmin=min_gain, gmax=max_gain, progress=progress)
        return (out,)


NODE_CLASS_MAPPINGS = {"MickmumpitzSharpnessLeveler": SharpnessLeveler}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzSharpnessLeveler": "Sharpness Leveler (even out sharpness pulsing)"}
