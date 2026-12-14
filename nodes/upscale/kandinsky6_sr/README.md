# Kandinsky 6 VSR 1.0 and 2.0 (vendored, with decode splitting)

Kandinsky 6 video super-resolution (2x, 2.25x, 4x) by kandinskylab, included in this pack so the patched version
below can be shared. One upscale node per model release:

| Node | ID | Model |
|---|---|---|
| Kandinsky 6 VSR 1.0 Upscale | `MickmumpitzKandinsky6VSR10Upscale` | `kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers` |
| Kandinsky 6 VSR 2.0 Upscale | `MickmumpitzKandinsky6VSR20Upscale` | `kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers` |
| Kandinsky 6 VSR VAE Loader, 1.0 and 2.0 | `MickmumpitzKandinsky6SRVAELoader` | KVAE (same file in both releases) |
| Kandinsky 6 VSR Latent Upscaler Loader, 1.0 and 2.0 | `MickmumpitzKandinsky6LatentUpscalerLoader` | latent upscaler (same file in both releases) |

The SR DiT itself loads with ComfyUI's **Load Diffusion Model**. The 1.7.0 ID `MickmumpitzKandinsky6VSRUpscale` still
opens saved workflows; it is hidden from the node search and runs as the 1.0 node.

- Source: `kandinskylab/kandinsky-video-sr` (formerly `kandinskylab/kandinsky-6-sr`), folder `comfyui/`, commit
  `45594943c2929538392ca3bf6272621b6dc7740c` (4 Dec 2026). Until 1.7.0 this pack carried commit
  `b15e2aac526519c51f59dfec2b848355bb8902de` (20 Oct 2026).
- Licence: Apache License 2.0 (`LICENSE` here and `kandinsky6_vsr/runtime/LICENSE`, both from upstream `comfyui/`).
- Upstream's own README is kept as `UPSTREAM_README.md` (its install steps are for the stand-alone pack).

## Layout

- `kandinsky6_vsr/`: the vendored upstream package, shared by both versions (DiT, KVAE, latent upscaler, tiling,
  sampling code).
- `versions/v1_0/`, `versions/v2_0/`: unchanged copies of each release's `transformer/config.json` and
  `scheduler/scheduler_config.json` (1.0 from Hugging Face commit `7fbe723`, 2.0 from commit `8e0e442`).
- `versions.py`: the two upscale nodes.
- `__init__.py`: registration and node IDs.

## What differs between 1.0 and 2.0

Only the trained DiT weights, two sampling settings and the frame cap. KVAE and latent upscaler are byte-identical.

| | 1.0 | 2.0 |
|---|---|---|
| pi-Flow shift | 3.5 | 5.0 |
| start-noise schedule scale (`scheduler_scale`) | 3.5 | 5.0 |
| other sampling settings (2 steps, grid 10, noise 0.7 ddpm, ...) | same | same |
| frames per run (at 24 fps) | 121 (5 s), as the 1.7.0 node | up to 361 (15 s), as upstream now |

## How a model never runs with the wrong settings

- Each upscale node identifies the loaded transformer by its weights: the sha256 of one small tensor
  (`out_layer.out_layer.bias`) read from the file that Load Diffusion Model opened. It does not rely on folder or
  file names, so the single-file layout (Comfy Cloud) works too.
- The 1.0 node runs only the 1.0 model, the 2.0 node only the 2.0 model. Any other file (the other release, a
  converted or quantized copy, a model from another loader) stops with an error that says which node to use.
- The settings come only from `versions/`, set on the node's own copy of the model for that run. They are never read
  from the model object, where another Kandinsky pack could have put its own. If the transformer sits in its
  Diffusers bundle with both config files, those must match the release's configs, or the node stops.
- So the load order of node packs does not matter. The stand-alone `kandinsky6-sr` pack (b15e2aa) can stay
  installed: both register the same model type, the DiT code is identical, and its built-in 1.0 settings never
  reach these nodes. Its own node of course still runs any loaded model with 1.0 settings.

## Changes against upstream

1. `kandinsky6_vsr/nodes.py`: three optional inputs on the upscale node for the KVAE decode, ported from the
   upstream stand-alone pipeline of commit b15e2aa. Every change is marked `LOCAL PATCH`.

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
   `latent_upscaler/config.json` from the released bundle). The DiT loads under any name (its release is found from
   its weights, see above). The bundle layout with subfolders keeps working as before.

   Lists (same marker): both loaders show the files they recognize first, then every other model file of a fitting
   type, like ComfyUI's own loaders. Comfy Cloud records each node's list while it builds the image, with one
   placeholder per model folder that it later swaps for the real files; a filtered list dropped the placeholder
   and stayed empty there. A wrong pick fails with a clear error when the model loads.

   Versioned nodes (14 Dec 2026, marked `Mickmumpitz change (versioned nodes)`): the frame cap is a class attribute
   (`MAX_NUM_FRAMES`) so each version sets its own.
2. `kandinsky6_vsr/bundle_sampling.py` (versioned nodes): `bundle_sampling()` returns the settings the versioned node
   set for the run, instead of settings attached to the model at load. `read_bundle_sampling()` is unchanged.
3. `kandinsky6_vsr/register.py` (versioned nodes): the Load Diffusion Model wrapper keeps the weights path on the SR
   DiT instead of attaching settings, under its own marker, so another Kandinsky pack's wrapper never makes it skip.
4. `__init__.py` and `versions.py` (this folder) replace upstream's top-level `__init__.py`: same model
   registration, the two versioned upscale nodes, IDs with the `Mickmumpitz` prefix, names with "(Mickmumpitz)",
   category `Mickmumpitz/Upscale/Kandinsky 6 VSR`.
5. Not included: upstream's "Download models" button (`model_downloads.py`, `web/`), its example workflow, and
   its `pyproject.toml` / `.comfyignore`. All other files are unchanged.

## Models

Both releases use the Diffusers bundle layout under `ComfyUI/models/diffusion_models/` (or ComfyUI's
`kandinsky6_sr/` model folder):

- 1.0: [kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers)
  into `Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers/`: `transformer/` (weights + config), `vae/` (weights +
  config), `latent_upscaler/` (weights + config).
- 2.0: [kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers)
  into `Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/`. Only `transformer/` (3.19 GB) is new; its `vae/` and
  `latent_upscaler/` files are byte-identical to 1.0, so the 1.0 ones can be selected in the loaders (or download
  them again).

Model weights: MIT licence (both releases, per their model cards). Needs ComfyUI 0.8.0+ and PyTorch 2.8+.
