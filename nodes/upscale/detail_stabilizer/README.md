# Detail Stabilizer

Steadies fine detail that flickers or "boils" after AI upscaling or video generation (hair, leaves, bushes, grain).
It works after any upscaler, because it only looks at the finished frames.

## What it does

AI upscalers invent fine detail, and often invent it a little differently every few frames. This node keeps each
frame's big shapes, light and colour exactly as they are, and only steadies the fine detail:

1. Split each frame into a coarse part (a blur) and the fine detail (frame minus blur).
2. Measure how things move to the neighbouring frames.
3. Move the neighbours' fine detail onto the current frame and average it. Close frames count more.
4. Where the motion can't be trusted (fast motion, mouths, things appearing or disappearing), keep the frame's own detail.
5. Bring the averaged detail back to its original crispness and add it onto the untouched coarse part.

## The node: "Detail Stabilizer (steady flickering detail)"

Category `Mickmumpitz/Upscale`, node ID `MickmumpitzDetailStabilizer` (the stand-alone
ComfyUI-DetailStabilizer pack used the ID `DetailStabilizer`; workflows saved with it need the new ID).

| Input | Default | Meaning |
|---|---|---|
| images | | the upscaled frames |
| guide (optional) | | a clean, flicker-free version of the same clip, e.g. the small video the upscaler started from. Any size, same number of frames. Motion is measured on it. Without it, motion is measured on the blurred frames themselves. |
| radius | 4 | frames blended in before and after. More = steadier, slower. 0 = off |
| strength | 1.0 | 0 = no change, 1 = full |
| detail_size | 3.0 | what counts as "fine" (blur radius for a 1440p picture; it scales with the picture height) |
| protection | 1.0 | how quickly the node backs off and keeps a frame as it was. Raise against ghosting, lower if flicker remains |
| keep_sharpness | 1.0 | 1 = restore the original crispness after averaging, 0 = leave it softer |
| motion_height | 720 | picture height used for measuring motion |

Outputs: `images` (the result) and `protection_map` (quarter size; white = the node kept that spot as it was).

## Command line (no ComfyUI needed)

```
python stabilize_video.py IN.mp4 OUT.mp4 --guide DRAFT.mkv
python stabilize_video.py IN.mp4 OUT.mp4 --radius 4 --strength 1 --detail-size 3 --protection 1 --debug MAP.mp4
python measure.py --crop 700 200 800 700 --gt ORIGINAL.mp4 BEFORE.mp4 AFTER.mp4
```

`stabilize_video.py` keeps the audio of the input and never overwrites a file. `measure.py` prints sharpness and
flicker numbers (explained at the top of the file). Both need ffmpeg on the PATH, torch, opencv-python and numpy.

## Memory and speed

Frames go through the graphics card one at a time, so the card needs only about 3 GB at 1440p and about 6 GB at 4K.
Inside ComfyUI the whole clip sits in system RAM twice (input and output), as with any video node.

## Files

- `core.py` the method
- `nodes.py`, `__init__.py` the ComfyUI node
- `stabilize_video.py` command-line runner
- `measure.py` before/after numbers

## Licences

- This code: written for this project, no third-party code copied in.
- Optical flow: OpenCV `DISOpticalFlow` (Apache-2.0). No model file, nothing to download.
- PyTorch (BSD-3), NumPy (BSD-3), ffmpeg (called as a separate program).
- No non-commercial code or weights are used.
