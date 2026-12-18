"""
Panorama Tools
==============

Turn one ordinary photo into a partial equirectangular (360) canvas and clean up the
result.

Nodes
-----
* Perspective to Pano Warp   : photo -> ERP canvas + masks + geometry guide
* Estimate FOV               : recover horizontal FOV + pitch (DEPRECATED -- type it by hand)
* Pano Seam Roll             : roll the wrap seam to the centre + seam mask (its own inverse)
* Stage Switch               : lazy on/off bypass between two images
* Harmonize Boundary         : colour-match the generated surroundings to the placed photo
* Unfilled Area Mask         : mask the near-black regions an outpaint left unfilled
* Krea2 Full-Res Reference   : full-resolution Krea-2 reference latents (fixes top-left anchor)
* Pano Roll Horizontal       : roll a pano by any fraction of its width (seam to centre and back)
* Pano Seam Mask             : centred seam-strip mask with in-strip feather, from width/height

H3R 360 (location360.py, from the stand-alone ComfyUI-H3R-Location360 pack; IDs keep the `H3R360` prefix so saved
workflows keep loading; CPU only, maths in erp360_core.py):

* H3R 360 Leftover Green Check : % of #00ff00 fill left in a generated pano -> ok / try another seed
* H3R 360 Camera View          : true rectilinear (pinhole) view out of a pano: yaw, focal length in mm, lens shift
* H3R 360 Wrap Pad / Wrap Crop : wrap the left/right seam into a margin for an upscaler, cut it off afterwards
* H3R 360 Canvas from Photo    : photo -> 2:1 canvas, the rest #00ff00. For saved H3R-360 workflows; same job as
                                 Perspective to Pano Warp with fill_color #00ff00 (known_mask = inverted inpaint_mask)
* H3R 360 Harmonize Boundary   : for saved H3R-360 workflows; same job as Harmonize Boundary (mask inverted, 8-bit)

All nodes live under the `Mickmumpitz/Panorama` category.

NOTE: the display titles below are intentionally neutral placeholders -- edit them freely.
"""

from .nodes import (
    PerspToErpWarp,
    EstimateFOV,
    SeamRoll,
    StageSwitch,
    HarmonizeBoundary,
    UnfilledMask,
    Krea2FullResReference,
    PanoRollHorizontal,
    PanoSeamMask,
)
from .location360 import NODE_CLASS_MAPPINGS as LOCATION360_MAPPINGS
from .location360 import NODE_DISPLAY_NAME_MAPPINGS as LOCATION360_DISPLAY_MAPPINGS

NODE_CLASS_MAPPINGS = {
    "MickmumpitzPanoWarp": PerspToErpWarp,
    "MickmumpitzPanoEstimateFOV": EstimateFOV,
    "MickmumpitzPanoSeamRoll": SeamRoll,
    "MickmumpitzPanoStageSwitch": StageSwitch,
    "MickmumpitzPanoHarmonizeBoundary": HarmonizeBoundary,
    "MickmumpitzPanoUnfilledMask": UnfilledMask,
    "MickmumpitzPanoKrea2Reference": Krea2FullResReference,
    "MickmumpitzPanoRollHorizontal": PanoRollHorizontal,
    "MickmumpitzPanoSeamMask": PanoSeamMask,
    **LOCATION360_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MickmumpitzPanoWarp": "Perspective to Pano Warp",
    "MickmumpitzPanoEstimateFOV": "Estimate FOV",
    "MickmumpitzPanoSeamRoll": "Pano Seam Roll",
    "MickmumpitzPanoStageSwitch": "Stage Switch",
    "MickmumpitzPanoHarmonizeBoundary": "Harmonize Boundary",
    "MickmumpitzPanoUnfilledMask": "Unfilled Area Mask",
    "MickmumpitzPanoKrea2Reference": "Krea2 Full-Res Reference",
    "MickmumpitzPanoRollHorizontal": "Pano Roll Horizontal",
    "MickmumpitzPanoSeamMask": "Pano Seam Mask",
    **LOCATION360_DISPLAY_MAPPINGS,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
