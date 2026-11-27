# Open-H3 IC

ComfyUI nodes for **Open-H3-Regenerate-2K-IC**: a low-resolution MiniMax-H3 draft (e.g. 768P) is made again at
2K, with the draft kept in the model's context as `<Video 1>`, so shot, motion and timing stay.

This is a port of the official reference code, NVlabs/Sana `models/Open-H3-Regenerate-2K/IC` at commit
`1e3c9c27ce56ca03b203cff9f63bed225a1599cd`, onto ComfyUI's own MiniMax-H3 support. Each node names the official
file it follows. Needs a ComfyUI with MiniMax-H3 (Ref2VA) support.

## Nodes (category `Mickmumpitz/Upscale/Open-H3 IC`)

| Node ID | Name | Follows |
|---|---|---|
| `MickmumpitzOpenH3ICLoadDraft` | Load Draft (official reader) | `media.read_draft`: 124 frames at 24 fps, cover-resize + centre crop |
| `MickmumpitzOpenH3ICPrompt` | Official Prompt | `encode.py`: task prompt + scene description |
| `MickmumpitzOpenH3ICApplyAdapters` | HyperFlow + Sharp + IC LoRA | `hyperflow.py`, `sharp.py`, `lora.py` (needs the unpruned Ref2VA model) |
| `MickmumpitzOpenH3ICSigmas` | Sigma Grid | `infer.sigmas_for`: `hf8`, `up3`, `up4` |
| `MickmumpitzOpenH3ICComposeLatent` | Compose Target Latent (silent audio pinned) | `layout.py` |
| `MickmumpitzOpenH3ICSaveVideo` | Save Video (official writer) | `media.write_video`: H.264 crf 12 with the draft's audio |
| `MickmumpitzOpenH3ICRunLog` | Run Log | writes what the sampler did, for checking |

The stand-alone `ComfyUI-OpenH3-IC` pack used the same IDs without the `Mickmumpitz` prefix.

## Files it needs (not included)

- MiniMax-H3 Ref2VA transformer (unpruned), its VAE, the Qwen3-VL text encoder and the H3 3D latent upscaler, as
  ComfyUI loads them.
- In `models/loras/`: the LMS Sharp LoRA (`minimax_h3_lms_v1.0_r64.safetensors`) and, in `loras/open_h3_ic/`, the
  HyperFlow 8-step LoRA, the IC LoRA, `lms_curve.bin` and `silence_audio_124f.safetensors`
  (from the official `download.py` of the release).
- `av` (PyAV) for reading drafts; ffmpeg on the PATH or `imageio-ffmpeg` for writing.

Use the `euler` sampler with CFG 1; the HyperFlow steps are made for it.

## Licence

- `nodes.py` is a modified port of NVlabs/Sana code and stays under the **Apache License 2.0** (`LICENSE` in this
  folder, attribution in the pack's `THIRD_PARTY_LICENSES`). Sana states the licence of its code in its README.
- No code of the MIT-licensed `ref2va_ic/upscaler_node.py` is included (ComfyUI's own latent upscaler is used).
- The model weights are not part of this pack and follow their own licences (MiniMax H3 Community License; see the
  model cards).
- Open-H3-Regenerate-2K-IC is NVIDIA research; this port is not an official NVIDIA or MiniMax product.
