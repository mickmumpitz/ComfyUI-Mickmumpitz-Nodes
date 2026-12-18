"""Low-memory decode for the Kandinsky 6 node pack as ComfyUI Manager installs it (registry kandinsky6-sr 0.1.2).

The registry node decodes each 57-frame piece in one go. This module gives its decode the same pieces the upstream
standalone pipeline offers (time segments and vertical strips, cross-faded), only while H3R Kandinsky 6 Upscale (any length)
runs, and puts the original back afterwards.

Ported code from kandinskylab/kandinsky-6-sr (now kandinsky-video-sr), commit b15e2aa, Copyright (c) 2026 kandinskylab:
- _spatial_decode_spans, _blend_spatial_decode: from src/kandinsky_sr/core/algo/tiling_utils.py (MIT), slightly modified;
- _decode_split_list: adapted from CachedCausalVAE.decode in src/kandinsky_sr/core/components/video_kvae/cached_model.py (MIT);
- _make_tiles: a modified port of _SRRun.tiles from the ComfyUI node pack comfyui/kandinsky6_vsr/nodes.py (registry
  kandinsky6-sr 0.1.2, Apache License 2.0): the .float() conversion of the decoded tiles is removed.
See NOTICE, LICENSE-MIT-kandinskylab.txt and LICENSE-Apache-2.0.txt in this folder. The rest is MIT (from ComfyUI-H3R-Looks).
"""
import contextlib
import importlib
import inspect
import logging
import re
import sys
from pathlib import Path

import torch

SETTINGS = (8, 4, 4)            # pixel frames per time segment, vertical strips, strip overlap in latent columns
TESTED_VERSIONS = ("0.1.2",)


# --- ported from kandinskylab/kandinsky-6-sr b15e2aa standalone pipeline (MIT), see NOTICE ---------------------------
def _decode_split_list(latent_frames, temporal_compress, seg_pixel_frames):
    """Decoder time split list in pixel frame units."""
    seg = max(1, seg_pixel_frames // temporal_compress)
    if latent_frames == 1:
        latent_split = [1]
    else:
        latent_split = [seg] * ((latent_frames - 1) // seg)
        if (latent_frames - 1) % seg:
            latent_split.append((latent_frames - 1) % seg)
        latent_split[0] += 1
    return [s * temporal_compress for s in latent_split]


def _spatial_decode_spans(width, splits, overlap):
    """Overlapping vertical decoder strips (latent columns)."""
    if splits <= 1:
        return [(0, width)]
    if splits > width:
        raise ValueError(f"Cannot split {width} latent columns into {splits} strips")
    if overlap < 0:
        raise ValueError("overlap must not be negative")
    base = width // splits
    return [
        (0 if i == 0 else max(0, i * base - overlap), width if i == splits - 1 else min(width, (i + 1) * base + overlap))
        for i in range(splits)
    ]


def _blend_spatial_decode(parts, spans, width, overlap):
    """Cross-fade decoded strips with linear weights."""
    if len(parts) == 1:
        return parts[0]
    scale = parts[0].shape[-1] // (spans[0][1] - spans[0][0])
    canvas = parts[0].float().new_zeros(*parts[0].shape[:-1], width * scale)
    weights = canvas.new_zeros(1, *([1] * (canvas.dim() - 2)), width * scale)
    fade = overlap * scale
    for raw, (start, end) in zip(parts, spans, strict=True):
        part = raw.float()
        ramp = part.new_ones(part.shape[-1])
        if fade > 0:
            if start > 0:
                ramp[:fade] = torch.linspace(0.0, 1.0, fade, device=part.device)
            if end < width:
                ramp[-fade:] = torch.linspace(1.0, 0.0, fade, device=part.device)
        canvas[..., start * scale : end * scale] += part * ramp
        weights[..., start * scale : end * scale] += ramp
    return (canvas / weights.clamp_min(torch.finfo(weights.dtype).tiny)).round().clamp(0, 255).to(parts[0].dtype)
# --- end of the ported part ----------------------------------------------------------------------------------------------


def _version(mod):
    """The installed pack's version from its pyproject.toml, or None."""
    try:
        for parent in Path(mod.__file__).resolve().parents[:3]:
            p = parent / "pyproject.toml"
            if p.is_file():
                m = re.search(r'^version\s*=\s*"([^"]+)"', p.read_text(encoding="utf-8"), re.M)
                return m.group(1) if m else None
    except OSError:
        pass
    return None


def check(k6_class, sr_vae=None):
    """(namespace, None) when the installed node's decode can be given the pieces, else (None, why in plain words)."""
    mod = sys.modules.get(getattr(k6_class, "__module__", ""), None)
    if mod is None:
        return None, "the Kandinsky 6 node's code was not found"
    run = getattr(mod, "_SRRun", None)
    dec = getattr(run, "decode", None)
    if dec is None or list(inspect.signature(dec).parameters) != ["self", "latent", "batch"] or not hasattr(run, "_load"):
        return None, "the installed Kandinsky 6 node decodes in a different way than the tested version"
    need = ("_autocast", "TEMPORAL_FACTOR", "cast_to_module_dtype")
    if not all(hasattr(mod, n) for n in need):
        return None, "the installed Kandinsky 6 node lacks a part the low-memory decode needs"
    try:
        vae_io = importlib.import_module(mod.__name__.rsplit(".", 1)[0] + ".runtime.core.components.model.vae_io")
    except ImportError:
        return None, "the Kandinsky 6 node's decode helpers were not found"
    if not hasattr(vae_io, "denormalize_to_uint8"):
        return None, "the Kandinsky 6 node's decode helpers were not found"
    if sr_vae is not None:
        vdec = getattr(type(getattr(sr_vae, "module", None)), "decode", None)
        if vdec is None or "split_list" not in inspect.signature(vdec).parameters:
            return None, "the Kandinsky 6 video VAE cannot decode in time pieces"
    ver = _version(mod)
    if ver not in TESTED_VERSIONS:
        logging.info("[H3R Kandinsky 6] low-memory decode on Kandinsky 6 node pack %s (tested with %s)", ver,
                     ", ".join(TESTED_VERSIONS))
    return {"module": mod, "run": run, "denorm": vae_io.denormalize_to_uint8, "version": ver}, None


def _make_decode(ns, settings):
    seg_frames, splits, overlap = settings
    mod, denorm = ns["module"], ns["denorm"]

    def decode(self, latent, batch):
        """The node's own decode, in time segments and vertical strips (as upstream's standalone pipeline)."""
        self._load(self.sr_vae.patcher, "vae")
        vae = self.sr_vae.module
        with mod._autocast(self.device):
            latents = latent.reshape(batch, -1, *latent.shape[1:]) / self.sr_vae.scaling_factor
            latents = latents.permute(0, 4, 1, 2, 3)
            split_list = _decode_split_list(latents.shape[2], mod.TEMPORAL_FACTOR, seg_frames) if seg_frames else None

            def decode_all(z):
                out = []
                for index in range(batch):
                    zi = mod.cast_to_module_dtype(vae, z[index : index + 1])
                    out.append(denorm(vae, vae.decode(zi, split_list).sample))
                return torch.cat(out, dim=0)

            if splits <= 1:
                return decode_all(latents)
            width = latents.shape[-1]
            spans = _spatial_decode_spans(width, splits, overlap)
            parts = [decode_all(latents[..., start:end]) for start, end in spans]
            return _blend_spatial_decode(parts, spans, width, overlap)
    decode.__h3r_split__ = True
    return decode


# Measured (registry 0.1.2, a 124-frame clip): _SRRun.tiles keeps every decoded tile as float32 on the CPU
# (sample.float().cpu()) until the window is stitched: ~0.7 GB per tile, ~5.8 GB per window. The tiles are 8-bit integers and
# stitch_tiles_hanning multiplies them by a float window (uint8 * float32 -> float32, the same values), so keeping them 8-bit is
# lossless. The tiles method below is upstream's, line for line, without that .float(); it is used only when the installed
# method's source is the tested one (hash), else the node's own runs.
TILES_SHA = {"ab0a1a9ea2ba3713dde52cbd9146cc5cc1ea6317b91e6d97dc197f2e08859185"}


def _tiles_source_ok(run):
    import ast, hashlib, textwrap
    try:
        src = textwrap.dedent(inspect.getsource(run.tiles))
    except (OSError, TypeError):
        return False
    try:
        ast.parse(src)
    except SyntaxError:
        return False
    return hashlib.sha256(src.encode()).hexdigest() in TILES_SHA


# MODIFIED port of _SRRun.tiles (kandinsky6-sr 0.1.2 node pack, Apache License 2.0; see NOTICE): .float() removed.
def _make_tiles(ns):
    mod = ns["module"]

    def tiles(self, tile_inputs, prepare, *, seed, num_steps, tiles_batch_size):
        """Upstream's _SRRun.tiles (kandinsky6-sr 0.1.2, Apache 2.0); the decoded tiles stay 8-bit."""
        dtype = self.sr_model.model.get_dtype_inference()
        diffusion_model = self.sr_model.model.diffusion_model
        if not self.sr_model.model_options["transformer_options"].get("k6_vsr_disable_nabla", False):
            mod.warmup_nabla(
                self.device,
                mod.ATTENTION_CONFIG,
                heads=int(diffusion_model.num_heads),
                head_dim=int(diffusion_model.head_dim),
            )
        settings = mod.sampling.sampling_settings(self.sr_model)
        outputs = []
        for start in range(0, len(tile_inputs), tiles_batch_size):
            mod.mm.throw_exception_if_processing_interrupted()
            chunk = tile_inputs[start : start + tiles_batch_size]
            lq_latent = prepare(chunk).to(device=self.device, dtype=dtype)
            initial = mod.sampling.degraded_start(
                lq_latent,
                seed=seed + start,
                noise_scale=float(settings["lq_noise_scale"]),
                noise_type=str(settings["lq_noise_type"]),
            )
            latent = mod.sampling.sample(self.sr_model, initial, len(chunk), num_steps, self.progress, self.memory["dit"])
            outputs.extend(sample.cpu() for sample in self.decode(latent, len(chunk)))
        return outputs
    tiles.__h3r_tiles8__ = True
    return tiles


@contextlib.contextmanager
def applied(ns, settings=SETTINGS, tiles8=True):
    """Give the node's decode the pieces while the block runs; the original comes back afterwards, also after an error."""
    run = ns["run"]
    original = run.__dict__.get("decode")
    orig_tiles = run.__dict__.get("tiles")
    swap_tiles = tiles8 and orig_tiles is not None and _tiles_source_ok(run)
    run.decode = _make_decode(ns, settings)
    if swap_tiles:
        run.tiles = _make_tiles(ns)
        logging.info("[H3R Kandinsky 6] decoded tiles kept 8-bit until the stitch (lossless)")
    elif tiles8:
        logging.warning("[H3R Kandinsky 6] the 8-bit tiles cannot be applied: the installed Kandinsky 6 node pack (version %s) %s. "
                        "Skipped: keeping the decoded tiles 8-bit until the stitch; they stay as the node pack makes them "
                        "(float32 in 0.1.2, about 4x the memory per window). The low-memory decode itself still runs.",
                        ns.get("version") or "unknown",
                        "has no tiles step like the tested 0.1.2" if orig_tiles is None else
                        "has a tiles step that differs from the tested 0.1.2")
    try:
        yield
    finally:
        if original is not None:
            run.decode = original
        else:
            del run.decode
        if swap_tiles:
            run.tiles = orig_tiles
