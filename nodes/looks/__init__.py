"""
Looks
=====

Camera looks for image batches (video frames): phone video, VHS / Hi8, cinema camera, glow and colour grading.
CPU only (NumPy + OpenCV), no model. Imported from the stand-alone ComfyUI-H3R-Looks pack (H3R Realism Pack).

Nodes
-----
* H3R Look   : one node per look (presets, strength, per-group amounts) + 10 single-stage nodes
               (film tone, grain, halation, lens, phone ISP, shake, VHS signal, compression, cadence, audio)
* H3R Glow   : halation, diffusion filters, bloom, anamorphic streak, ghosts / veil + 5 single-stage nodes
* H3R Color  : colour grading with presets + 4 single-stage nodes (balance + tone, CDL, saturation + hue bands, B&W)

All nodes live under the `Mickmumpitz/Looks` category. Their IDs keep the `H3R` prefix of the stand-alone pack
(`H3RLook`, `H3RGlow`, `H3RColor`, ...), with the same input names and defaults, so workflows saved with that pack
keep loading. See README.md in this folder.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
