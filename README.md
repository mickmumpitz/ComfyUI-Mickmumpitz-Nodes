# ComfyUI Mickmumpitz Nodes

A collection of custom nodes for ComfyUI by Mickmumpitz.

## Node Categories

- **Iterative Video** — Nodes for multi-iteration video generation with frame accumulation, routing, and resume support
- **Video Context** — Context image and control frame extraction for video workflows
- **Video Utilities** — Video concatenation and related tools
- **String Batch** — Story/style selectors and string batch processing
- **Utilities** — Resolution pickers (including **MiniMax H3 Resolution**, which takes the aspect ratio from the reference clip because H3 reframes rather than letterboxes, and scales the canvas from there), preprocessing settings, execution gates, and other helper nodes
- **Consistent Character Creator** — LoRA dataset tools: batch loaders, the model-specific captioning Prompt Studio, the Ideogram 4 tagger, bbox converters, the interactive Dataset Reviewer, face-area batch routing, and a branch gate
- **Comp** — Putting an AI render back onto its plate: **Plate Align** (re-time + one affine correction per frame, 1:1 onto the full-resolution plate), **Grade Match** (colours to the plate), **Regrain** (adds the plate's missing grain) and **Plate Comp** (result inside your mask, plate everywhere else, soft edge). CPU only, no model
- **Upscale** — Video upscaling tools from the upscaler benchmark: **Detail Stabilizer** (steadies fine detail that flickers after AI upscaling; OpenCV flow, no model), **Sharpness Leveler** (evens out sharpness that pulses from frame to frame; frames are never mixed, no model), **Detail Split** (shapes and colour from a Lanczos enlargement, fine detail from an upscaler: removes its colour shift and re-drawing; no model), **Open-H3 IC** (port of NVIDIA's Open-H3-Regenerate-2K-IC to ComfyUI's MiniMax-H3 model; Apache-2.0) and **Kandinsky 6 VSR** (kandinskylab's Kandinsky 6 video super-resolution, Apache-2.0, one node each for the 1.0 and the 2.0 model, with optional decode splitting for lower memory) and **H3R Kandinsky 6 Upscale (any length)** (runs the Kandinsky 6 VSR 1.0 node on 57-frame windows that share 16 frames, cross-faded, so a clip of any length fits the model's frame limit; optional detail split inside the node). Model files are not included; see the README in each `nodes/upscale/` folder
- **Panorama** — Photo to 360 panorama tools: **Perspective to Pano Warp**, **Pano Seam Roll**, **Harmonize Boundary**, **Unfilled Area Mask** and more, plus the **H3R 360** nodes of the H3R Realism Pack: **Leftover Green Check**, **Camera View (rectilinear)** (a true pinhole view out of a panorama: yaw, focal length in mm, lens shift) and **Wrap Pad / Wrap Crop** (seam-safe upscaling). CPU only
- **Looks** — Camera looks for video frames, from the H3R Realism Pack: **H3R Look** (phone video, VHS / Hi8 and cinema-camera presets, plus one node per stage: film tone, grain, halation, lens, phone ISP, shake, VHS signal, compression, cadence, audio), **H3R Glow** (halation, diffusion filters, bloom, anamorphic streaks, ghosts) and **H3R Color** (colour grading with presets, CDL, hue bands, black and white). CPU only (NumPy + OpenCV), no model; ffmpeg is optional (codec stage). See `nodes/looks/README.md`

## Installation

### Via ComfyUI Manager (Recommended)

1. Open ComfyUI Manager
2. Search for "Mickmumpitz"
3. Click Install
4. Restart ComfyUI

### Manual Installation

Clone this repository into your ComfyUI custom nodes directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/mickmumpitz/ComfyUI-Mickmumpitz-Nodes.git
```

### Optional dependencies

The Consistent Character Creator face-area nodes work without any extra install if you
wire an `UltralyticsDetectorProvider` node (ComfyUI Impact Subpack) into the splitter's
`bbox_detector` input, and `SEGS Filter by Relative Area` likewise consumes Impact's
`SEGS`. Only if you leave `bbox_detector` empty and let **Face Area Batch Splitter**
load its own model does it need `ultralytics` (`pip install ultralytics`) plus a face
model such as `face_yolov8m.pt` in `ComfyUI/models/ultralytics/bbox/`. Neither is
required for the pack to load.

## File paths

Nodes that take a typed-in path (Image Batch Loader, Text Batch Loader, Open-H3 IC Load Draft / Save Video /
Run Log) only read from the ComfyUI `input`, `output` and `temp` folders and only write to `output` and `temp`.
A relative path is taken from `input` (reading) or `output` (writing). To use another folder, create
`allowed_paths.txt` in the root of this pack and put one folder per line. Detection models (`.pt`) are loaded
only from `ComfyUI/models/ultralytics/`.

## License

MIT License
