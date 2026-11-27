"""
Comp
====

Putting an AI render back onto its original plate. CPU only (OpenCV + NumPy), no model.

Nodes
-----
* Plate Align  : re-time the render onto the plate, correct its drift (one affine fit per frame), put it 1:1 onto the full plate
* Grade Match  : match the render's colours to the plate (line or tone curve, measured on the unchanged set)
* Regrain      : measure the plate's grain and add the part the render is missing
* Plate Comp   : result inside the mask, plate outside (mask grown + feathered, optionally + detected changes) (bypass passes the render through)

All nodes live under the `Mickmumpitz/Comp` category.
"""

from .plate_comp import NODE_CLASS_MAPPINGS as PLATE_COMP_MAPPINGS
from .plate_comp import NODE_DISPLAY_NAME_MAPPINGS as PLATE_COMP_DISPLAY_MAPPINGS
from .grade_match import NODE_CLASS_MAPPINGS as GRADE_MATCH_MAPPINGS
from .grade_match import NODE_DISPLAY_NAME_MAPPINGS as GRADE_MATCH_DISPLAY_MAPPINGS
from .plate_align import NODE_CLASS_MAPPINGS as PLATE_ALIGN_MAPPINGS
from .plate_align import NODE_DISPLAY_NAME_MAPPINGS as PLATE_ALIGN_DISPLAY_MAPPINGS
from .regrain import NODE_CLASS_MAPPINGS as REGRAIN_MAPPINGS
from .regrain import NODE_DISPLAY_NAME_MAPPINGS as REGRAIN_DISPLAY_MAPPINGS

NODE_CLASS_MAPPINGS = {
    **PLATE_ALIGN_MAPPINGS,
    **GRADE_MATCH_MAPPINGS,
    **REGRAIN_MAPPINGS,
    **PLATE_COMP_MAPPINGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **PLATE_ALIGN_DISPLAY_MAPPINGS,
    **GRADE_MATCH_DISPLAY_MAPPINGS,
    **REGRAIN_DISPLAY_MAPPINGS,
    **PLATE_COMP_DISPLAY_MAPPINGS,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
