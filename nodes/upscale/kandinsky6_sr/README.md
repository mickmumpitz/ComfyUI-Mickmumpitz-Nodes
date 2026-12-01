# Kandinsky6 SR (vendored, with decode splitting)

Kandinsky 6 video super-resolution (2x, 2.25x, 4x) by kandinskylab, included in this pack so the patched version
below can be shared.

- Source: `kandinskylab/kandinsky-6-sr` (now `kandinskylab/kandinsky-video-sr`), folder `comfyui/`, commit
  `b15e2aac526519c51f59dfec2b848355bb8902de` (20 Oct 2026).
- Licence: Apache License 2.0 (`LICENSE` here and `kandinsky6_vsr/runtime/LICENSE`, both from upstream).
- Upstream's own README is kept as `UPSTREAM_README.md` (its install steps are for the stand-alone pack).

## Changes against upstream

1. `kandinsky6_vsr/nodes.py`: three optional inputs on the upscale node for the KVAE decode, ported from the
   upstream stand-alone pipeline of the same commit. Every change is marked `LOCAL PATCH`.

   | Input | Default | Meaning |
   |---|---|---|
   | `decode_segment_frames` | 0 | pixel frames per temporal decode segment; 0 = original (16) |
   | `decode_spatial_splits` | 1 | vertical strips per decode, cross-faded; 1 = original |
   | `decode_spatial_overlap` | 4 | strip overlap in latent columns (16 px each) |

   With the defaults the node decodes exactly as the original. Smaller segments or more strips lower the memory
   peak of the decode on long or large clips.

   Also in `nodes.py` (1 Dec 2026, for Comfy Cloud, marked `Mickmumpitz change (Comfy Cloud)`): the KVAE and latent
   upscaler loaders list `.../vae/` and `.../latent_upscaler/diffusion_pytorch_model.safetensors` by name, without
   opening `config.json` (on Comfy Cloud those lists came back empty), and both loaders accept a selected name in
   `VALIDATE_INPUTS`. The config is still read and checked when the model loads.

   Single-file layout (1 Dec 2026, same marker): Comfy Cloud's editor only knows model files that sit directly in
   a model folder, not in subfolders. So the KVAE and the latent upscaler can also be stored as one file each,
   straight in `diffusion_models/`, under a name that starts with `kandinsky6` and contains `vae` or
   `latent_upscaler` (e.g. `kandinsky6_vsr_vae.safetensors`, `kandinsky6_vsr_latent_upscaler.safetensors`). Their
   `config.json` then comes from `kandinsky6_vsr/bundled_configs/` (unchanged copies of `vae/config.json` and
   `latent_upscaler/config.json` from the released bundle). The DiT needs no config and loads under any name.
   The bundle layout with subfolders keeps working as before.

   Lists (same marker): both loaders show the files they recognize first, then every other model file of a fitting
   type, like ComfyUI's own loaders. Comfy Cloud records each node's list while it builds the image, with one
   placeholder per model folder that it later swaps for the real files; a filtered list dropped the placeholder
   and stayed empty there. A wrong pick fails with a clear error when the model loads.
2. `__init__.py` (this folder) replaces upstream's top-level `__init__.py`: same model registration, but node IDs
   get the `Mickmumpitz` prefix, names get "(Mickmumpitz)" and the category is `Mickmumpitz/Upscale/Kandinsky6 SR`.
3. Not included: upstream's "Download models" button (`model_downloads.py`, `web/`), its example workflow, and
   its `pyproject.toml` / `.comfyignore`. All other files are unchanged.

## Nodes

| Node ID | Upstream ID |
|---|---|
| `MickmumpitzKandinsky6SRVAELoader` | `Kandinsky6SRVAELoader` |
| `MickmumpitzKandinsky6LatentUpscalerLoader` | `Kandinsky6LatentUpscalerLoader` |
| `MickmumpitzKandinsky6VSRUpscale` | `Kandinsky6VSRUpscale` |

The SR DiT itself loads with ComfyUI's **Load Diffusion Model**.

## Models

Put the eight files from
[kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers)
into `ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers/`, keeping the repo's layout:
`transformer/` (weights + config), `vae/` (weights + config), `latent_upscaler/` (weights + config),
`model_index.json`, `scheduler/scheduler_config.json`. The full table is in `UPSTREAM_README.md`.

Needs ComfyUI 0.8.0+ and PyTorch 2.8+.

## Installed next to the original pack

Node IDs differ, so both packs can be installed. Both register the same SR model type with ComfyUI; the copy that
loads first is used for model detection. The model code is identical in both, so either works.
