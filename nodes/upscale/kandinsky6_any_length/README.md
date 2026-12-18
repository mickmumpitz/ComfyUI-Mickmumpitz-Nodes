# Kandinsky 6 Upscale (any length)

Runs the Kandinsky 6 VSR upscale node on a clip of any length. The model takes 121 frames at most; this node cuts the
clip into windows of 57 frames that share 16 frames, upscales each window, and cross-fades the shared frames.

Imported from the stand-alone pack `ComfyUI-H3R-Looks` (H3R Realism Pack, workflow H3R-UPSCALE-K6). The node ID
`H3RKandinsky6AnyLength`, its input names and its defaults are unchanged, so saved workflows keep loading. Only the
menu category moved from H3R/Upscale to **Mickmumpitz/Upscale**. Remove the folder `ComfyUI-H3R-Looks` from
`ComfyUI/custom_nodes/` when this pack has the node: two packs with the same node IDs must not be installed together.

## The node: "H3R Kandinsky 6 Upscale (any length)"

| Input | Default | Meaning |
|---|---|---|
| `sr_model` | | Kandinsky 6 VSR model, from **Load Diffusion Model** |
| `sr_vae` | | from **Kandinsky 6 VSR VAE Loader** |
| `latent_upscaler` | | from **Kandinsky 6 VSR Latent Upscaler Loader** |
| `images` | | the clip, any number of frames |
| `seed`, `steps`, `scale`, `overlap`, `frame_rate` | 42, 5, 2x, 0.2, 24 | passed to the Kandinsky 6 upscale node for every window |
| `window_frames` | 57 | frames per Kandinsky run (4k+1); windows share 16 frames |
| `low_memory_decode` | on | decode in pieces (8 frames, 4 strips) |
| `detail_original` (optional) | | the clip that went into the upscaler: the detail split is then done here, frame by frame, with much less memory |
| `detail`, `sigma`, `brightness_only` (optional) | 1.0, 0 = auto, on | settings of that detail split |

Which Kandinsky node runs in each window: the one from the pack that loaded `sr_vae`. With this pack's loaders that is
**Kandinsky 6 VSR 1.0 Upscale** (`MickmumpitzKandinsky6VSR10Upscale`), with its own decode splitting. With the
stand-alone registry pack `kandinsky6-sr` 0.1.2 (ID `Kandinsky6VSRUpscale`), which has no decode splitting,
`k6_decode_split.py` gives its decode the same pieces for the length of the run and puts the original back afterwards.
The 2.0 node (`MickmumpitzKandinsky6VSR20Upscale`) is not used by this node.

Model files are not included; see `../kandinsky6_sr/README.md`.

## Files

- `nodes.py`: the node (and the two H3R nodes below).
- `core.py`: windows, cross-fade join, detail split and detail stabilizer in NumPy / OpenCV (ffmpeg, when found, for the
  Lanczos enlargement; else OpenCV). No model.
- `k6_decode_split.py`: low-memory decode for the registry `kandinsky6-sr` 0.1.2 node. Contains ported kandinskylab
  code under the Apache License 2.0 and the MIT licence: see `NOTICE`, `LICENSE-Apache-2.0.txt`,
  `LICENSE-MIT-kandinskylab.txt`.
- `k6_probe.py`: memory log lines, off unless the environment variable `H3R_K6_PROBE=1` is set.

## Kept for saved workflows: H3R Detail Split, H3R Detail Stabilizer

`nodes.py` also registers `H3RDetailSplit` and `H3RDetailStabilizer` of the stand-alone pack, with their old inputs,
so workflows and agents made for that pack keep running. This pack already has **Detail Split**
(`MickmumpitzDetailSplit`) and **Detail Stabilizer** (`MickmumpitzDetailStabilizer`); use those in new workflows.

| | H3R node | This pack's node |
|---|---|---|
| Detail split | `H3RDetailSplit`: inputs `upscaled`, `original`, `detail`, `sigma`, `brightness_only` (on / off). On the CPU, one frame at a time; Lanczos by ffmpeg (OpenCV without ffmpeg). `sigma` below 1 gives plain Lanczos. Straight after H3R Kandinsky 6 Upscale (any length) it works inside that node's output, without a second full-length copy | `MickmumpitzDetailSplit`: inputs `upscaled`, `source`, `sigma`, `detail`, `brightness_only` (0 to 1), `mid_band`, `smooth`, `frames_per_step`. On the GPU, ComfyUI's Lanczos, works with `sigma` below 1 |
| Detail stabilizer | `H3RDetailStabilizer`: runs `MickmumpitzDetailStabilizer` at that node's defaults; only `strength` and `guide` are passed on, the other inputs are ignored. Output `trust` = that node's `protection_map` | `MickmumpitzDetailStabilizer`: all settings |
