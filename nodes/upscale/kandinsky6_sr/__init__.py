# SPDX-License-Identifier: Apache-2.0
# Wrapper around the vendored Kandinsky 6 SR package (kandinsky6_vsr/, Apache-2.0, see LICENSE and README.md).
# Replaces the upstream pack's top-level __init__.py: registers the SR DiT model type, then exposes the nodes under
# prefixed IDs and the Mickmumpitz category. The upstream "Download models" button (model_downloads.py, web/) is
# not included; README.md lists the model files.
from .kandinsky6_vsr.nodes import NODE_CLASS_MAPPINGS as _UPSTREAM_NODES
from .kandinsky6_vsr.nodes import NODE_DISPLAY_NAME_MAPPINGS as _UPSTREAM_NAMES
from .kandinsky6_vsr.register import register

register()

CATEGORY = "Mickmumpitz/Upscale/Kandinsky6 SR"
for _cls in _UPSTREAM_NODES.values():
    _cls.CATEGORY = CATEGORY

# "Kandinsky6VSRUpscale" -> "MickmumpitzKandinsky6VSRUpscale", so this copy can sit next to the original pack.
NODE_CLASS_MAPPINGS = {f"Mickmumpitz{key}": cls for key, cls in _UPSTREAM_NODES.items()}
NODE_DISPLAY_NAME_MAPPINGS = {f"Mickmumpitz{key}": f"{name} (Mickmumpitz)" for key, name in _UPSTREAM_NAMES.items()}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
