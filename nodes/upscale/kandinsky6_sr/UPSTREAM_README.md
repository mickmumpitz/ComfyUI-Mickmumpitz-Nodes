# Kandinsky6 SR

Standalone video super resolution with **2x, 2.25x and 4x** scaling.
Includes a video-upscale workflow with audio preservation and NABLA attention.
ComfyUI manages the models; the Python SR pipeline and Diffusers library are
not required. The Kandinsky 6 generation extension is optional.

Requires ComfyUI 0.8.0+, Python 3.10+ and PyTorch 2.8+ with a suitable CUDA build.
This extension does not replace ComfyUI's PyTorch installation.

## Install

1. Open **ComfyUI Manager** and its custom-node list.
2. Search for `Kandinsky6`: the pack is listed as **Kandinsky6 SR** by `kandinskylab`
   (the Manager's search does not match the ID `kandinsky6-sr`).
   Pick a released version and click **Install**.
3. Restart ComfyUI, then follow **Models** and **Run** below.

Do not pick **nightly**: it clones the whole repository, where the extension lives in `comfyui/`,
so ComfyUI finds no `__init__.py` in `custom_nodes/kandinsky6-sr/` and skips the extension.

Alternatively, with [comfy-cli](https://docs.comfy.org/comfy-cli/getting-started)
and ComfyUI Manager installed:

```bash
comfy --workspace /path/to/ComfyUI node install kandinsky6-sr
```

Replace `/path/to/ComfyUI` with your ComfyUI folder and restart after installation.

For manual installation, clone [`kandinskylab/kandinsky-video-sr`](https://github.com/kandinskylab/kandinsky-video-sr) outside `custom_nodes/`,
copy the contents of `comfyui/` into `ComfyUI/custom_nodes/kandinsky6-sr/`, then run with
**ComfyUI's Python** and restart:

```bash
python -m pip install -r ComfyUI/custom_nodes/kandinsky6-sr/requirements.txt
```

## Models

Open the bundled workflow and click **Download models** in its setup note,
or choose **Kandinsky 6 → Kandinsky6 SR — Download models** from the top menu.

The button downloads the VSR DiT, KVAE and both latent-upscaler entries,
including all required JSON configs. Everything goes into
`ComfyUI/models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/`.
Existing files and configured extra model paths are reused. Nothing is downloaded
during extension install or startup. Allow enough disk space for the HF weights.

For gated/private models, obtain access and run `hf auth login` on the ComfyUI
server first.

### Manual downloads

Download these eight files separately if you prefer not to use the button.
All destinations below are relative to this folder in your **ComfyUI directory**:

```text
models/diffusion_models/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/
```

| Download | Destination inside that folder |
| --- | --- |
| [SR DiT weights](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/transformer/diffusion_pytorch_model.safetensors) | `transformer/diffusion_pytorch_model.safetensors` |
| [SR DiT config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/transformer/config.json) | `transformer/config.json` |
| [KVAE weights](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/vae/diffusion_pytorch_model.safetensors) | `vae/diffusion_pytorch_model.safetensors` |
| [KVAE config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/vae/config.json) | `vae/config.json` |
| [Latent-upscaler weights — both 2x and 4x](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/latent_upscaler/diffusion_pytorch_model.safetensors) | `latent_upscaler/diffusion_pytorch_model.safetensors` |
| [Latent-upscaler config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/latent_upscaler/config.json) | `latent_upscaler/config.json` |
| [Model index](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/model_index.json) | `model_index.json` |
| [Scheduler config](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers/resolve/main/scheduler/scheduler_config.json) | `scheduler/scheduler_config.json` |

Create the subfolders and keep all JSON configs at the paths shown. The SR DiT
reads its sampler settings (π-Flow shift and schedule, start noise) from
`transformer/config.json` and `scheduler/scheduler_config.json` next to its weights,
so every released bundle runs with the settings it was trained with. The single
latent-upscaler weights file contains both scales; no separate 4x download is needed.
For another drive, configure an extra `diffusion_models` path or use a symbolic
link (directory junction on Windows), preserving the bundle's folder layout.
Restart ComfyUI after placing the files, then select them as shown below.
Standalone SR does not need the generation models, text encoders or audio VAE;
it preserves the input video's audio.

## Run

For faster inference, try SageAttention: launch ComfyUI with `--use-sage-attention` instead of `--use-flash-attention` (requires `sageattention` in ComfyUI's Python environment and a supported NVIDIA GPU).

Open **Kandinsky 6.0 Video Super Resolution** in ComfyUI's workflow templates,
select an input video and the three model files, then run:

- **Load Diffusion Model** → `transformer/diffusion_pytorch_model.safetensors`
- **Kandinsky6 SR VAE Loader** → `vae/diffusion_pytorch_model.safetensors`
- **Kandinsky6 SR Latent Upscaler Loader** → `latent_upscaler/diffusion_pytorch_model.safetensors`

Choose `2x` in the upscaler loader for **2x/2.25x**, or `4x` for **4x**; set the
corresponding scale in **Kandinsky6 SR Upscale**. Start with the other defaults.
Frames are resampled toward 24 fps and clipped to at most 361 frames (15 s); audio is
trimmed to match. Use the VSR node's image, frame-rate and audio outputs together,
as the template does.

`use_nabla` defaults to **off**: VSR uses ComfyUI's selected attention backend
(including `--use-flash-attention` or `--use-sage-attention`) without NABLA warmup.
Turn it on to use sparse NABLA attention; its first run compiles kernels and
subsequent runs reuse them. Compare runtime and output quality for your video.
DiT and KVAE are not compiled in either mode.
