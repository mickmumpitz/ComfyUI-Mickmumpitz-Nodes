"""
ComfyUI MickMumpitz Nodes
A collection of custom nodes for ComfyUI by MickMumpitz
"""

# Mickmumpitz change (Comfy Cloud): Triton needs a C compiler; use the pip package ziglang when none exists.
try:
    from .cloud_cc import setup as _mm_cloud_cc_setup

    _mm_cloud_cc_setup()
except Exception as _mm_cc_error:  # never block the pack from loading
    print(f"[Mickmumpitz] cloud_cc skipped: {_mm_cc_error}")

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
