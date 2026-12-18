"""
Upscale
=======

Video upscaling helpers from the Mickmumpitz upscaler benchmark.

Groups
------
* Detail Stabilizer  : steadies fine detail that flickers after AI upscaling (our own code, OpenCV flow, no model)
* Sharpness Leveler  : evens out frame-to-frame sharpness pulsing, frames never mixed (our own code, no model)
* Detail Split       : Lanczos shapes and colour + an upscaler's fine detail (Mick's detail split, no model)
* Open-H3 IC         : port of NVlabs/Sana Open-H3-Regenerate-2K-IC to ComfyUI's MiniMax-H3 model (Apache-2.0)
* Kandinsky 6 VSR    : kandinskylab Kandinsky 6 video super-resolution 1.0 and 2.0 (Apache-2.0), decode splitting
* Kandinsky 6 any length : runs the Kandinsky 6 VSR node on 57-frame windows, cross-faded, for clips of any length
                       (from ComfyUI-H3R-Looks; parts of k6_decode_split.py are kandinskylab code, Apache-2.0 / MIT)

All nodes live under the `Mickmumpitz/Upscale` category and their IDs start with `Mickmumpitz`, so they do not
collide with the stand-alone packs (ComfyUI-DetailStabilizer, ComfyUI-OpenH3-IC, kandinsky6-sr). The exception is the
Kandinsky 6 any length group: its IDs keep the `H3R` prefix of the stand-alone ComfyUI-H3R-Looks pack, so workflows
saved with that pack keep loading (do not install that pack next to this one).

Each group is loaded on its own: if one needs something this ComfyUI does not have (an older ComfyUI without
MiniMax-H3, or a missing Python package), only that group is skipped and the rest of the pack still loads.
"""

import importlib
import logging

_GROUPS = ("detail_stabilizer", "sharpness_leveler", "detail_split", "openh3_ic", "kandinsky6_sr", "kandinsky6_any_length")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

for _group in _GROUPS:
    try:
        _module = importlib.import_module(f".{_group}", __name__)
    except Exception as _error:  # keep the rest of the pack usable
        logging.warning("[Mickmumpitz Nodes] Upscale/%s not loaded: %s", _group, _error)
        continue
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
