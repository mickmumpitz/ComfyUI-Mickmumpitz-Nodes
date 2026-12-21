"""ComfyUI node: Detail Stabilizer. See core.py for how it works."""
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils

from .core import DEFAULTS, stabilize


class DetailStabilizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The upscaled video frames whose fine detail flickers."}),
                "radius": ("INT", {"default": DEFAULTS["radius"], "min": 0, "max": 12, "step": 1,
                                   "tooltip": "How many frames before and after are blended in. More = steadier but "
                                              "slower. 4 is right for most upscalers. 0 = off."}),
                "strength": ("FLOAT", {"default": DEFAULTS["strength"], "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "0 = leave the video as it is, 1 = full stabilizing."}),
                "detail_size": ("FLOAT", {"default": DEFAULTS["detail_size"], "min": 0.5, "max": 16.0, "step": 0.5,
                                          "tooltip": "What counts as 'fine detail' (blur radius, scaled for a picture "
                                                     "whose short side is 1440; upright clips need no other value). "
                                                     "Bigger also steadies larger blobs of texture, but risks "
                                                     "touching real shapes."}),
                "protection": ("FLOAT", {"default": DEFAULTS["protection"], "min": 0.1, "max": 5.0, "step": 0.1,
                                         "tooltip": "How quickly the node gives up and keeps a frame's own detail "
                                                    "(fast motion, mouths, things appearing). Raise it if you see "
                                                    "ghosting, lower it if flicker remains."}),
                "keep_sharpness": ("FLOAT", {"default": DEFAULTS["keep_sharpness"], "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Blending makes detail softer. 1 = bring it back to the "
                                                        "original crispness, 0 = leave it soft."}),
                "motion_height": ("INT", {"default": DEFAULTS["flow_height"], "min": 240, "max": 2160, "step": 60,
                                          "tooltip": "Size of the picture's short side at which motion is measured "
                                                     "(height for landscape, width for upright clips). 720 is a good "
                                                     "balance. Higher = more exact, slower."}),
            },
            "optional": {
                "guide": ("IMAGE", {"tooltip": "Optional: a clean version of the same clip that does not flicker, e.g. "
                                               "the video the upscaler started from. Any size, same number of frames. "
                                               "Motion is measured on it, which is more reliable."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "protection_map")
    OUTPUT_TOOLTIPS = ("The steadied frames.",
                       "Quarter-size check picture: white = the node kept the frame's own detail there.")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale"
    DESCRIPTION = ("Steadies fine detail that flickers or 'boils' after AI upscaling (hair, leaves, grain). "
                   "Big shapes, light and colour stay untouched.")

    def run(self, images, radius, strength, detail_size, protection, keep_sharpness, motion_height, guide=None):
        n, h, w, _ = images.shape
        if guide is not None and guide.shape[0] != n:
            raise ValueError(f"Detail Stabilizer: the guide has {guide.shape[0]} frames but the video has {n}. "
                             f"They must be the same clip with the same number of frames.")
        device = mm.get_torch_device()
        mm.free_memory(6 * 1024 ** 3, device)
        out = torch.empty_like(images[..., :3], device="cpu")
        dh, dw = max(1, h // 4), max(1, w // 4)
        dbg = torch.empty((n, dh, dw, 3), dtype=torch.float32)
        bar = comfy.utils.ProgressBar(n)

        def put(i, t):
            out[i] = t.to("cpu", torch.float32)

        def put_dbg(i, t):
            small = F.interpolate(t[None, None], size=(dh, dw), mode="area")[0, 0]
            dbg[i] = small.unsqueeze(-1).expand(-1, -1, 3).to("cpu", torch.float32)

        def progress(i, total):
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(i, total)

        stabilize(get_frame=lambda i: images[i, ..., :3], n=n, put_frame=put,
                  get_guide=(lambda i: guide[i, ..., :3]) if guide is not None else None,
                  put_debug=put_dbg, radius=radius, strength=strength, detail_size=detail_size,
                  protection=protection, keep_sharpness=keep_sharpness, flow_height=motion_height,
                  device=device, progress=progress, scale_by="short_side")
        mm.soft_empty_cache()
        return (out, dbg)


# Node ID with the pack prefix, so it cannot collide with a stand-alone ComfyUI-DetailStabilizer install.
NODE_CLASS_MAPPINGS = {"MickmumpitzDetailStabilizer": DetailStabilizer}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzDetailStabilizer": "Detail Stabilizer (steady flickering detail)"}
