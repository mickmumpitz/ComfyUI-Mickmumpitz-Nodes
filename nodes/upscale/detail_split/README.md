# Detail Split

Takes the best of two enlargements of the same clip: **shapes, colour, light and motion** from a plain Lanczos
enlargement of the upscaler's input, and only the **fine detail** (edges, pores, lashes, hair, fabric) from an AI
upscaler such as SeedVR2. The upscaler's colour shift, re-drawn features, extra contrast and coarse flicker live mostly
in its coarse layer, so they are thrown away.

This is frequency separation, as in skin retouching, with each layer from a different source.

## How it works

```
result = blur(Lanczos, sigma) + (upscaled - blur(upscaled, sigma))
final  = Lanczos + detail * (result - Lanczos)
```

- `source` is enlarged to the upscale's size with ComfyUI's own Lanczos (the same as the Upscale Image node).
- The node works a few frames at a time (`frames_per_step`), so a long 4K clip never sits on the GPU whole. The
  result does not depend on that number.
- It is the same maths, step by step and with the same blur kernels, as the node chain of Mick's detail-split
  workflow v02 (Upscale Image lanczos, Image Desaturate+, two Easy-Use Image Detail Transfer, Image Blur + Image Blend).
  With the same settings the pictures are the same. Checked on a GPU against that chain: identical on 3 s of a
  2688x1536 SeedVR2 clip, at most 7e-7 apart (far below one 8-bit step) on a 2048x1080 one.
- Unlike that chain it also works with `sigma` below 1 (the Easy-Use node's blur does nothing there).

## Settings

| Input | Default | Meaning |
|---|---|---|
| `upscaled` | | the upscaler's result; only its fine detail is used |
| `source` | | the clip the upscaler started from, any size, the same frames as `upscaled` |
| `sigma` | 0 = auto | border between coarse and fine layer, in px of the output; auto = longer side / 1920 (2 at 4K). Bigger lets more of the upscaler's re-drawing back in |
| `detail` | 1.0 | 0 = plain Lanczos, 1 = full split |
| `brightness_only` | 1.0 | 1 = the detail adds light and dark only, all colour from Lanczos (removes colour speckle and fringes); 0 = the upscaler's colour detail too |
| `mid_band` | 0 = off | also takes the mid band (sigma to 2 x sigma) from the upscaler: more texture, less faithful |
| `smooth` | 0 = off | smooths the coarse layer (blur at 4 x sigma), retouch-style; whole frame, no mask |
| `frames_per_step` | 8 | frames worked on at once; lower uses less GPU memory |

Mick's tested settings for `detail`:

| Case | detail |
|---|---|
| 3-4x (540p / 720p to 4K) | 1.0 |
| 2x real footage (1080p to 4K) | 0.5 |
| 2x AI clips | 0.7 |
| very shaky handheld | do not use (the fine layer shimmers with camera shake) |

`mid_band` 0.3-0.6 only helped crisp textures (foliage, architecture) from very low-res sources. `smooth` is a
creative look, 0.2-0.3.

## Notes

- With SeedVR2, run its own colour-correction step (Post-Process SeedVR2 Output, `lab`) before this node, as the
  workflow does.
- The two inputs must line up frame for frame: same start, same number of frames.
- Example workflow: Load Video (upscaled) + Load Video (source), then Detail Split, then Save Video.
