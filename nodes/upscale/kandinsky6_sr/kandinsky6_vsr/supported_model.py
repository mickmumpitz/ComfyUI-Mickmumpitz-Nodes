"""ComfyUI supported-model registration of the Kandinsky 6 SR DiT."""

from __future__ import annotations

from typing import TYPE_CHECKING

import comfy.supported_models_base
import torch

from . import model_base
from .checkpoint_keys import native_dit_state

if TYPE_CHECKING:
    from comfy.model_patcher import ModelPatcher

SR_IMAGE_MODEL = "kandinsky6_sr"


def is_sr_model(model_patcher: ModelPatcher) -> bool:
    """Whether ComfyUI detected ``model_patcher`` as this pack's SR DiT.

    Other Kandinsky 6 DiTs (text-to-video, kandinsky6 node pack) have ``n_grid`` too, so only the detected
    ``image_model`` tells them apart.
    """
    model_config = getattr(model_patcher.model, "model_config", None)
    return getattr(model_config, "unet_config", {}).get("image_model") == SR_IMAGE_MODEL


class Kandinsky6SR(comfy.supported_models_base.BASE):
    unet_config = {"image_model": SR_IMAGE_MODEL}
    unet_extra_config = {}
    latent_format = model_base.Kandinsky6SRLatent
    supported_inference_dtypes = [torch.bfloat16, torch.float32]
    memory_usage_factor = 1.0
    # No sampling_settings: the SR samplers build their own schedule from the
    # bundle's scheduler config (see bundle_sampling), not from model_sampling.

    def get_model(self, state_dict, prefix="", device=None):
        return model_base.Kandinsky6SRModel(self, device=device)

    def process_unet_state_dict(self, state_dict):
        return native_dit_state(state_dict)
