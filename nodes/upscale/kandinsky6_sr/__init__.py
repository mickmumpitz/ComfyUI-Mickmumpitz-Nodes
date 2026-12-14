# SPDX-License-Identifier: Apache-2.0
# Kandinsky 6 VSR, versions 1.0 and 2.0, around the vendored Kandinsky 6 SR package (kandinsky6_vsr/, Apache-2.0,
# see LICENSE and README.md). Replaces the upstream pack's top-level __init__.py: registers the SR DiT model type,
# then exposes the shared loaders and one upscale node per release (versions.py) under Mickmumpitz IDs. The upstream
# "Download models" button (model_downloads.py, web/) is not included; README.md lists the model files.
from .kandinsky6_vsr.nodes import Kandinsky6LatentUpscalerLoader, Kandinsky6SRVAELoader
from .kandinsky6_vsr.register import register
from .versions import Kandinsky6VSR10Upscale, Kandinsky6VSR20Upscale, Kandinsky6VSRUpscaleOldName

register()

CATEGORY = "Mickmumpitz/Upscale/Kandinsky 6 VSR"

NODE_CLASS_MAPPINGS = {
    # KVAE and latent upscaler are the same files in 1.0 and 2.0, so one loader each serves both.
    "MickmumpitzKandinsky6SRVAELoader": Kandinsky6SRVAELoader,
    "MickmumpitzKandinsky6LatentUpscalerLoader": Kandinsky6LatentUpscalerLoader,
    "MickmumpitzKandinsky6VSR10Upscale": Kandinsky6VSR10Upscale,
    "MickmumpitzKandinsky6VSR20Upscale": Kandinsky6VSR20Upscale,
    # 1.7.0 ID, hidden; runs as 1.0 so saved workflows keep their result.
    "MickmumpitzKandinsky6VSRUpscale": Kandinsky6VSRUpscaleOldName,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MickmumpitzKandinsky6SRVAELoader": "Kandinsky 6 VSR VAE Loader, 1.0 and 2.0 (Mickmumpitz)",
    "MickmumpitzKandinsky6LatentUpscalerLoader": "Kandinsky 6 VSR Latent Upscaler Loader, 1.0 and 2.0 (Mickmumpitz)",
    "MickmumpitzKandinsky6VSR10Upscale": "Kandinsky 6 VSR 1.0 Upscale (Mickmumpitz)",
    "MickmumpitzKandinsky6VSR20Upscale": "Kandinsky 6 VSR 2.0 Upscale (Mickmumpitz)",
    "MickmumpitzKandinsky6VSRUpscale": "Kandinsky6 SR Upscale, old name = 1.0 (Mickmumpitz)",
}
for _cls in (Kandinsky6SRVAELoader, Kandinsky6LatentUpscalerLoader, Kandinsky6VSR10Upscale, Kandinsky6VSR20Upscale):
    _cls.CATEGORY = CATEGORY

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
