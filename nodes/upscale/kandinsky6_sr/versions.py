# SPDX-License-Identifier: Apache-2.0
"""Kandinsky 6 VSR 1.0 and 2.0 upscale nodes (Mickmumpitz).

Both releases share the DiT architecture, the KVAE and the latent upscaler (the 2.0 bundle ships byte-identical KVAE
and latent-upscaler files). They differ in the trained DiT weights, in the sampling settings and in the frame cap:

    1.0  kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers    pi-Flow shift 3.5, start-noise scale 3.5, 121 frames
    2.0  kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers   pi-Flow shift 5.0, start-noise scale 5.0, 361 frames

The settings are read from unchanged copies of each release's official configs in ``versions/v1_0`` and
``versions/v2_0``. Each node identifies the loaded checkpoint by its weights (sha256 of one small tensor read from the
file ``Load Diffusion Model`` opened) and stops with an error if it is the other release or an unknown file. So a
checkpoint never runs with the other release's settings, and nothing depends on which Kandinsky node pack registered
the model type first: the settings are never taken from the model object, only from these files, per run.
"""

import hashlib
import json
import struct
from pathlib import Path

from .kandinsky6_vsr.bundle_sampling import RUN_SETTINGS_KEY, read_bundle_sampling
from .kandinsky6_vsr.nodes import Kandinsky6VSRUpscale
from .kandinsky6_vsr.register import WEIGHTS_PATH_ATTRIBUTE
from .kandinsky6_vsr.supported_model import is_sr_model

_VERSIONS_DIR = Path(__file__).resolve().parent / "versions"

# sha256 of the raw bytes of this tensor (BF16, 640 values) in the released transformer weights.
_FINGERPRINT_TENSOR = "out_layer.out_layer.bias"
_FINGERPRINTS = {
    "0bf30b2520ab32d7a70b34855a7970c8564bc4e70e75dff97729c72677916b82": "1.0",
    "456388a85df7d0ccc57f58093ed0eb086ce3eadac69a6ad399dda2c0de1503c0": "2.0",
}

VERSIONS = {
    "1.0": {
        "folder": "v1_0",
        "repo": "kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers",
        "max_num_frames": 121,
    },
    "2.0": {
        "folder": "v2_0",
        "repo": "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers",
        "max_num_frames": 361,
    },
}

_MAX_HEADER_BYTES = 100 * 1024 * 1024
_version_cache = {}


def _tensor_digest(path, name):
    """sha256 of one tensor's raw bytes in a .safetensors file, or None if the file does not hold it once."""
    with open(path, "rb") as handle:
        (header_size,) = struct.unpack("<Q", handle.read(8))
        if header_size > _MAX_HEADER_BYTES:
            return None
        header = json.loads(handle.read(header_size))
        keys = [key for key in header if key == name or key.endswith("." + name)]
        if len(keys) != 1:
            return None
        start, end = header[keys[0]]["data_offsets"]
        handle.seek(8 + header_size + start)
        return hashlib.sha256(handle.read(end - start)).hexdigest()


def checkpoint_version(sr_model):
    """Which release the loaded SR DiT is: ``("1.0" | "2.0", weights path)``.

    Raises:
        ValueError: If the model was not loaded by ``Load Diffusion Model`` or the weights are not a known release.
    """
    path = getattr(sr_model.model.diffusion_model, WEIGHTS_PATH_ATTRIBUTE, None)
    if path is None:
        raise ValueError(
            "Kandinsky 6 VSR: cannot tell whether this is the 1.0 or the 2.0 model. Load the transformer with "
            "ComfyUI's 'Load Diffusion Model' node (other model loaders are not supported here)."
        )
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _version_cache:
        digest = _tensor_digest(path, _FINGERPRINT_TENSOR) if path.suffix.lower() == ".safetensors" else None
        _version_cache[key] = _FINGERPRINTS.get(digest)
    version = _version_cache[key]
    if version is None:
        raise ValueError(
            f"Kandinsky 6 VSR: '{path.name}' is neither the released 1.0 nor the 2.0 distilled transformer "
            "(checked by its weights). Use the unchanged transformer/diffusion_pytorch_model.safetensors of "
            + " or ".join(info["repo"] for info in VERSIONS.values())
            + "; converted or quantized copies are not recognized."
        )
    return version, path


def version_settings(version, weights_path, sr_model):
    """Sampling settings of ``version`` from its official configs in ``versions/``.

    If the weights sit in their own Diffusers bundle with both configs, those must say the same.
    """
    settings = read_bundle_sampling(_VERSIONS_DIR / VERSIONS[version]["folder"] / "transformer")
    own_dir = Path(weights_path).parent
    if (own_dir / "config.json").is_file() and (own_dir.parent / "scheduler" / "scheduler_config.json").is_file():
        own = read_bundle_sampling(own_dir)
        if own != settings:
            raise ValueError(
                f"Kandinsky 6 VSR {version}: the configs next to '{Path(weights_path).name}' ({own}) differ from "
                f"the official {version} configs ({settings}). Restore the released config.json and "
                "scheduler/scheduler_config.json of that bundle."
            )
    n_grid = int(getattr(sr_model.model.diffusion_model, "n_grid", 1))
    if int(settings.get("n_grid", 1)) != n_grid:
        raise ValueError(f"Kandinsky 6 VSR {version}: the DiT has n_grid={n_grid}, the {version} configs say otherwise.")
    return settings


class _VersionedUpscale(Kandinsky6VSRUpscale):
    VERSION = None

    def upscale(self, sr_model, **kwargs):
        if not is_sr_model(sr_model):
            raise ValueError("sr_model is not a Kandinsky6 SR diffusion model.")
        version, path = checkpoint_version(sr_model)
        if version != self.VERSION:
            raise ValueError(
                f"'{path.name}' is the Kandinsky 6 VSR {version} model, but this is the {self.VERSION} node. "
                f"Use 'Kandinsky 6 VSR {version} Upscale', or load the {self.VERSION} model "
                f"({VERSIONS[self.VERSION]['repo']})."
            )
        settings = version_settings(version, path, sr_model)
        sr_model = sr_model.clone()
        sr_model.model_options.setdefault("transformer_options", {})[RUN_SETTINGS_KEY] = dict(settings)
        return super().upscale(sr_model=sr_model, **kwargs)


class Kandinsky6VSR10Upscale(_VersionedUpscale):
    VERSION = "1.0"
    MAX_NUM_FRAMES = VERSIONS["1.0"]["max_num_frames"]
    DESCRIPTION = (
        "Kandinsky 6 VSR 1.0 (Kandinsky-6.0-VSR-distilled2steps-5s). Upscale video by x2, x2.25 or x4 with the "
        "1.0 settings (pi-Flow shift 3.5). Frames are aligned to 121 (5 s) at up to 24 fps. Stops with an error "
        "if the loaded model is 2.0."
    )


class Kandinsky6VSR20Upscale(_VersionedUpscale):
    VERSION = "2.0"
    MAX_NUM_FRAMES = VERSIONS["2.0"]["max_num_frames"]
    DESCRIPTION = (
        "Kandinsky 6 VSR 2.0 (Kandinsky-6.0-VSR-2.0-distilled2steps). Upscale video by x2, x2.25 or x4 with the "
        "2.0 settings (pi-Flow shift 5.0). Frames are aligned to up to 361 (15 s) at up to 24 fps. Stops with an "
        "error if the loaded model is 1.0."
    )


class Kandinsky6VSRUpscaleOldName(Kandinsky6VSR10Upscale):
    """The 1.7.0 node ID, kept so saved workflows still open; runs as the 1.0 node, hidden from the node search."""

    DEPRECATED = True
