# Sharpness Leveler

Evens out sharpness that pulses from frame to frame after AI upscaling: some upscalers make every few frames a bit
crisper or softer than their neighbours (for example at the edge of their internal frame windows), which reads as a
beat or pumping in fine texture.

## How it works

- Each frame's brightness is split into two fine detail bands (about 0-1.5 px and 1.5-4 px at 4K).
- Per band and per area (about 24 px), the strength of that detail is compared with the median of the frames around
  it (`window` frames before and after).
- The frame's own detail in that band is turned up or down to match (limited by `min_gain` / `max_gain`).
- Frames are never mixed with each other, so it cannot ghost. Colour is untouched: the change is added to R, G and B
  equally (brightness only, BT.709).
- Sizes are for a 4K picture and scale with the longest side, so 1080p or 1440p clips behave the same.
- Runs on the CPU (OpenCV). The whole clip must be in one batch: the first pass measures every frame, the second
  pass corrects them.

## Settings

| Input | Default | Meaning |
|---|---|---|
| `mode` | both | `both` turns too-sharp frames down and lifts too-soft ones; `down` only turns detail down |
| `window` | 3 | frames before and after that set the target level (3 = seven frames in all) |
| `min_gain` | 0.6 | the most a frame's fine detail may be turned down |
| `max_gain` | 1.4 | the most it may be turned up (not used in `down`) |

The defaults are the settings used for the stabilized clips in the Mickmumpitz upscaler benchmark video. There it
ran after the **Detail Stabilizer** at full strength (Detail Stabilizer first, then this node).

Checked against the video's own result (Giraffe RelayVSR clip, 75 frames at 4K, leveler only): encoded the same way
(ProRes 422 HQ), the result is bit-identical to the video's clip.

Note for 8-bit input: most video loaders give 8-bit pictures, so a clip made in ComfyUI carries that rounding on top
(the leveler's own change is the same).
