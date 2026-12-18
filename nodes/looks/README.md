# Looks (H3R Look, H3R Glow, H3R Color)

Phone video, VHS / Hi8 and cinema-camera looks for ComfyUI image batches (video frames), with presets, a strength
slider, per-group amounts, a seed and optional audio processing. Built for the H3R (MiniMax H3) hyperrealism pack.

* CPU only: numpy and OpenCV. Torch is used only for the tensors in and out. No models, no downloads.
* Effects are physically motivated: an ISP chain for phones,
  a field-level YIQ signal chain for tape, a scene-linear filmic chain for cinema.
* Temporally coherent: grain and noise are new every frame, while shake, weave, AE / WB drift, tracking errors and
  timebase wobble follow smooth seeded curves of time. The same seed always gives the same clip.
* Optional codec round trip through ffmpeg (HEVC / H.264 / MPEG-2 at phone or capture bitrates). Without ffmpeg it
  falls back to JPEG blocking.

## In this pack

These nodes were the stand-alone pack `ComfyUI-H3R-Looks` (H3R Realism Pack). They are now part of the Mickmumpitz
Nodes, in the folder `nodes/looks/`.

* The node IDs (`H3RLook`, `H3RGlow`, `H3RColor`, ...), input names and defaults are unchanged, so workflows saved with
  the stand-alone pack keep loading. Remove the folder `ComfyUI-H3R-Looks` from `ComfyUI/custom_nodes/` when this pack
  has the nodes: two packs with the same node IDs must not be installed together.
* The nodes appear under **Mickmumpitz/Looks** (was H3R/Looks).
* Dependencies: `numpy` and `opencv-python`, both already in this pack's `requirements.txt`. No new dependency.
* Optional ffmpeg for the codec stage, found in this order: the node's `ffmpeg_path` input, the env var
  `H3R_LOOKS_FFMPEG`, the `imageio_ffmpeg` binary next to the Python, `imageio_ffmpeg.get_ffmpeg_exe()`, then `ffmpeg` on PATH.

Smallest workflow: core nodes LoadVideo, GetVideoComponents, **H3R Look**, CreateVideo, SaveVideo. **Always wire the
node's `fps` output into CreateVideo / Video Combine**, because phone and tape presets change the frame rate.

## Main node: H3R Look

Inputs:

| Input | Meaning |
|---|---|
| `images` | IMAGE batch, the frames of one clip in order |
| `preset` | One of the presets below |
| `strength` | 0 = off, 1 = preset, 2 = double. Scales every amount |
| `seed` | Picks the random shake, grain, dropouts, AE events and so on. Deterministic |
| `fps` | Frame rate of the input batch (wire it from GetVideoComponents / Load Video) |
| `audio` (optional) | AUDIO. The phone mic, VHS linear track or Hi8 AFM character is applied. Its length never changes |
| `tone`, `color`, `grain_noise`, `detail`, `glow`, `lens`, `motion`, `signal`, `compression`, `audio` | Group multipliers (0 to 2) on top of `strength` |
| `output_fps` | `preset` / keep / 24 / 25 / 30 / 60 (non-tape presets) |
| `tape_fields` | `weave` (interlaced combing, the default), `blend` (field blend, cheap capture), `bob` (60p), `progressive` (one field line-doubled), `pulldown` (2:3 pulldown of 24p film onto tape) |
| `tape_aspect` | `crop_4_3` (camcorder framing), `letterbox` (a film on tape), `keep` (16:9 squeezed, not authentic) |
| `tape_out_height` | 0 = the input height (for example 1024x768 for a 768-line plate); 480 = native SD |
| `codec` | `preset` / off / h264 / hevc / mpeg2 / jpeg |
| `overrides` | Free text, one `stage.param=value` per line, applied last (absolute values). Example: `vhs.dropouts=25`, `grain.amount=0.03`, `shake.rs_readout=0.5` |

Outputs: `images`, `audio`, `fps` (FLOAT), `info` (JSON: stages, sizes, codec).

## Presets

| Preset | What it does | Output |
|---|---|---|
| Phone \| iPhone daylight | Smart-HDR toe/knee and local tone mapping, face-metered exposure, warm AWB, flat HLG highlights, light chroma NR, low-ISO noise, sharpening, smudge glow and green ghost, EIS float plus slight rolling shutter, HEVC 10 Mbit/s (1080p-equivalent) | 30 fps |
| Phone \| iPhone indoor-night | The phone look's "indoor at 0.6" recipe: stronger toe, bilateral NR smear, TNR trails, medium-ISO noise, one focus hunt, more glow | 30 fps |
| Phone \| Android mid-range | Stronger HDR halos, cooler WB, more saturation (greens and blues), heavy NR smear, thick oversharpening, weaker EIS, 0.42-frame rolling shutter, coarse AE steps, purple ghost, H.264 9 Mbit/s | 30 fps |
| VHS \| SP home camcorder | Handheld camcorder (no stabiliser), auto-iris and AWB drift, video knee and white clip, CCD smear on lamps, 4:3 crop, SP tape (about 240 lines of luma, colour-under chroma smear and delay, ringing, FM noise, per-line chroma phase noise, timebase wobble, top skew, head-switching band, rare tracking burst, dropouts), interlaced fields, black ragged edges, mono linear-track audio with wow, flutter and hiss | 30i (woven) |
| VHS \| EP worn tape | Second-generation EP: much softer luma, wider chroma smear and delay, stronger noise and hue wobble, frequent tracking tears, many dropouts, lifted blacks, low white clip, more wow and flutter, muffled audio | 30i |
| VHS \| Hi8 camcorder | Metal tape: about 400 lines, strong camcorder edge enhancement, less noise, sparkle dropouts, strong CCD smear, AFM audio with ALC and motor whine. `vhs.date_stamp=true` adds the date / time overlay | 30i |
| VHS \| SP letterboxed movie | No camera stage: a film on a rental tape. 2:3 pulldown (two of every five frames comb), letterbox inside 4:3, SP tape chain | 30i |
| Cinema \| ARRI-ish 35mm film | Scene-linear estimate, then a filmic tonescale with +1 stop of highlight roll-off, path to white, skin-hue compression, olive greens, subtractive saturation, split tone, red-orange halation fringes, light diffusion bloom, corner softness, vignette, fine print grain (mid-tone peak), slight gate weave and flicker | input fps |
| Cinema \| 16mm film | Same chain with coarser and stronger grain, wider halation, more bloom and softness, stronger vignette, visible gate weave and flicker, lifted print blacks, rare dust and hairs | input fps |
| Cinema \| Clean digital (Alexa-ish) | Lower contrast with a long (+1.5 stop) roll-off, path to white, skin compression, gentle colour, very fine sensor noise, almost no glow. Mostly a grade: the plates are already clean digital | input fps |

## Per-stage nodes (Mickmumpitz/Looks/stages)

For custom chains. Each takes `images`, `seed`, `fps` and returns `images` (plus `fps` when the frame rate changes).

| Node | Parameters |
|---|---|
| H3R Look: Film Tone + Colour | exposure, contrast, shoulder (stops of extra roll-off), toe, white balance, tint, saturation, subtractive, skin_compress, green_shift, split shadows / highlights, path_to_white |
| H3R Look: Grain | amount, size (px at 1344 wide), color (0 = mono, 1 = per-dye-layer), response (`print` = mid-tone peak, `neg` = shadows, `digital` = shot noise) |
| H3R Look: Halation + Bloom | halation amount, threshold (scene-linear, 1.0 is about 2.5 stops above grey), radius (fraction of width), bloom amount and radius |
| H3R Look: Lens | vignette, corner softness, global softness, lateral CA |
| H3R Look: Phone ISP | phone preset, then amounts for hdr_tone, color, noise_reduction, noise, sharpening, glow, auto_exposure |
| H3R Look: Shake / Gate Weave | style (phone EIS, cheap phone, camcorder handheld, 35mm / 16mm weave), amount, rolling_shutter |
| H3R Look: VHS / Hi8 Signal | tape (SP, EP worn, Hi8, SP movie), amount, fields, aspect, out_height, tracking, dropouts, head_switching, generations, date stamp. Returns `fps` |
| H3R Look: Compression | codec, bitrate (Mbit/s at 1080p30, scaled to the frame size), GOP seconds, JPEG quality |
| H3R Look: Cadence (fps) | target fps by optical flow (DIS), blend or duplicate, optional 180-degree shutter blur. Returns `fps` |
| H3R Look: Audio | phone / vhs_sp / vhs_ep / hi8, amount |

## Parameters (for `overrides`)

All stages and their defaults are in `looks_presets.py` (`DEFAULTS`). Pixel values are at 1080p and scale with the
frame, except `vhs.*`, which works on the 640-pixel tape raster. Main ones:

* `shake.drift_px`, `drift_hz`, `tremor_px`, `roll_deg`, `zoom`, `margin` (EIS crop), `jello`, `rs_readout` (rolling shutter as a fraction of the frame, from the measured plate pan)
* `weave.amp_px`, `hz`, `jitter_px`, `flicker`
* `exposure.ae_ev`, `ae_hz`, `ae_step`, `ae_events`, `ae_reweight_ev`, `wb_drift`, `face_priority`, `face_target`, `face_lock_s`
* `lens.ca`, `vignette`, `softness`, `soft_global`, `focus_events`, `focus_sigma`, `matte` (e.g. `lens.matte=2.39` for scope bars on a cinema preset; check the framing first, since the bars cover the top and bottom of the plate)
* `glow.smudge`, `smudge_radius`, `smudge_threshold`, `streak`, `bloom`, `bloom_threshold`, `ghost`
* `phone_tone.shadow_lift`, `highlight_knee`, `ltm`, `contrast`; `phone_color.wb_warm`, `skin_warm`, `green_sat`, `blue_sat`, `saturation`, `shadow_desat`, `highlight_desat`
* `phone_nr.bilateral`, `chroma_blur`, `tnr`; `phone_noise.luma`, `chroma`, `corr`, `shadow_bias`, `temporal`; `sharpen.amount`, `radius`, `threshold`
* `camcorder.knee`, `knee_slope`, `clip`, `crush`, `saturation`, `ccd_smear`
* `film_tone.exposure`, `contrast`, `shoulder`, `toe`, `wb`, `tint`, `black`; `halation.amount`, `threshold`, `radius`; `bloom.amount`, `radius`
* `film_color.saturation`, `subtractive`, `skin_compress`, `green_shift`, `green_desat`, `split_shadows`, `split_highlights`, `path_to_white`, `sat_rolloff`
* `grain.amount`, `size`, `color`, `response`; `damage.dust`, `scratch`
* `vhs.luma_sigma`, `chroma_sigma` (px at 640), `chroma_delay_px`, `sharpen`, `ringing`, `chroma_vblend`, `chroma_sat`, `phase_noise_deg`, `hue_shift_deg`, `chroma_noise`, `luma_noise`, `snow` (specks per field), `timebase_px`, `line_jitter_px`, `skew_top_px`, `edge_wave_px`, `head_switch_px`, `head_switch_lines`, `tracking_rate` (bursts per second), `tracking_len_s`, `tracking_height`, `tracking_shift_px`, `tracking_floor`, `tracking_roll`, `dropouts` (per second), `black`, `white`, `white_clip`, `blank_px`, `overscan`, `generations`, `generation_scale`, `date_stamp`, `date_text`
* `compression.codec`, `bitrate_mbps_1080p30`, `gop_s`, `jpeg_quality`
* `cadence.fps`, `cadence.mode`; `shutter.amount` (needs `shutter.enabled=true`)

## Speed and memory

About 0.3 to 1 s per output frame at 1344x768 on one CPU process with 4 threads (measured; 40 s to 2.3 min
for a 5 s clip). The whole batch is held in memory as float32, so 5 s at 1344x768 needs about 2 to 3 GB.

## Limits

* Without a depth or face model, face metering uses a skin-colour mask. Orange or red clothes can steer it a little.
* Optical-flow cadence (24 to 30 or 60 fields) can smear fast hands or thin objects that cross each other.
* No composite-video subcarrier (dot crawl or rainbowing). These are TV tells, not tape tells.
* The cinema looks cannot add dynamic range the plate never had. Clipped skies stay clipped, with a softer edge.
* The look is a synthetic post effect. Files rendered with it are not camera originals and should not be presented as such.

## Glow family: H3R Glow (Mickmumpitz/Looks/glow)

Halation, diffusion filters, bloom, anamorphic streaks, ghosts, veiling glare, a vintage lens glow, phone smudge and camcorder CCD bloom. The code is in `looks_glow.py`.

All of it runs on a **scene-linear estimate** of the plate. The neutral filmic curve of the cinema chain is inverted: mid grey sits at 0.18 and a clipped white at about 5 stops above it. Lamps and the sun therefore carry far more energy than skin, as they do in front of a real lens.

* **Thresholds are in stops above mid grey.**
* **Diffusion filters, the vintage lens glow, veiling glare and phone smudge conserve energy.** They move light from the source into the halo, so the plate does not get brighter overall. The measured energy ratio on L10 is 0.99 to 1.00.
* **Halation, bloom, streaks, ghosts and CCD bloom add light**, as re-exposure or reflections do.
* **Strength 0 is an exact identity.**

### H3R Glow

| Input | Meaning |
|---|---|
| `preset` | See the table below. |
| `strength` | 0 = off, 1 = preset, up to 3. |
| `threshold_offset` | Stops added to every threshold. Negative values give more glow. |
| `radius_mult` | Scales every radius. |
| `seed` | Picks the Glimmerglass inclusion pattern and the smudge streak angle. |
| `fps` | Not used by the glow; kept for chaining. |
| `diffusion` | Replaces the preset's filter: `pro_mist`, `black_pro_mist`, `glimmerglass`, `cinebloom` or `hollywood_black_magic`. |
| `grade` | 1/8, 1/4, 1/2, 1 or 2. |
| `tint` | `r,g,b` for the bloom and the streak. |
| `overrides` | `glowfx.param=value`, one per line. |

| Preset | What it does |
|---|---|
| 35mm halation | Red halo, then an orange core, around light above +2 stops. Radius 0.75 % of the width. The halo is spill only, so lights are not tinted inside. |
| 16mm halation | The same at twice the radius, from +1.8 stops. |
| Super 8 halation | Radius 2.8 % of the width, from +1.6 stops, plus a little warm bloom. |
| CineStill 800T (remjet removed) | No anti-halation layer: a wide, strong red ring from −0.7 stop lower. |
| 1/8 and 1/4 Black Pro-Mist | Halation-like glow around lights. Blacks stay black: only light above +0.5 stop scatters. |
| 1/2 Pro-Mist dreamy | All light scatters. Softer detail, milky lifted shadows, big glow. |
| 1/4 Glimmerglass | Mild diffusion plus short star rays on speculars, with a slow twinkle. |
| 1/4 CineBloom | Warm, wider glow around highlights, like an old, poorly coated lens. |
| 1/4 Hollywood Black Magic | Very fine softening, almost no flare. |
| Bloom soft (multi-scale) | 6-level pyramid glow with a soft knee. |
| Bloom warm | The same with an amber tint and a lower threshold. |
| Anamorphic streak blue / amber | Long horizontal streaks from light above +3 stops. The blue one adds veil and ghosts. |
| Lens ghosts + veiling glare | Four aperture-shaped tinted ghosts mirrored through the centre, plus wide glare that lifts the blacks near lights. |
| Vintage lens glow | Spherical-aberration halo on everything (Cooke / Helios-ish), plus veil, purple fringe and lateral CA. |
| Phone smudge | The phone look's greasy-lens glow, now in linear light and energy-conserving, plus a faint ghost. |
| Camcorder CCD bloom | Charge overflow around clipped highlights, mostly vertical, plus cheap-zoom veil and purple fringing. |

Diffusion grades map to the scatter share. For Black Pro-Mist: 1/8 = 11 %, 1/4 = 17 %, 1/2 = 25 %, 1 = 36 %. For Pro-Mist the shares are about 1.2x higher. Higher grades also spread a little wider.

### Glow stage nodes

| Node | Parameters |
|---|---|
| H3R Glow: Film Halation | gauge (35mm, 16mm, super8, 65mm), amount, threshold (stops), orange (green-layer share), spill_only, remjet_removed, radius_mult |
| H3R Glow: Diffusion Filter | filter, grade, amount, threshold_offset, radius_mult |
| H3R Glow: Bloom (multi-scale) | amount, threshold (stops), knee, radius, levels, falloff, tint, energy_conserve |
| H3R Glow: Anamorphic Streak | amount, threshold, length (fraction of width), color (blue, amber, white, custom) |
| H3R Glow: Ghosts / Veil / Vintage Lens | ghosts, ghost_threshold, veiling_glare, veil_threshold, vintage_glow, vintage_radius, purple_fringe, chromatic_aberration |

`glowfx.*` parameters for `overrides` (also usable in the main H3R Look): `threshold_offset`, `radius_mult`, `halation`, `halation_gauge`, `halation_threshold`, `halation_hue`, `halation_spill`, `halation_remjet`, `diffusion`, `diffusion_grade`, `diffusion_amount`, `bloom`, `bloom_threshold`, `bloom_knee`, `bloom_radius`, `bloom_levels`, `bloom_falloff`, `bloom_tint`, `bloom_conserve`, `streak`, `streak_threshold`, `streak_length`, `streak_tint`, `ghosts`, `ghost_threshold`, `veil`, `veil_threshold`, `vintage`, `vintage_radius`, `fringe`, `ca`, `smudge`, `smudge_threshold`, `smudge_radius`, `smudge_streak`, `ccd_bloom`, `ccd_threshold`. Lists take `r,g,b`.

### Glow inside the H3R Look presets (since the glow update)

| Preset | Glow change |
|---|---|
| Cinema \| ARRI-ish 35mm film | The old halation and bloom stages are replaced by `glowfx`: 35mm halation plus a 1/8 Black Pro-Mist. |
| Cinema \| 16mm film | 16mm halation, a 1/8 Pro-Mist and a light vintage lens glow (0.3). |
| Cinema \| Clean digital (Alexa-ish) | A 1/8 Black Pro-Mist. |
| VHS \| SP home camcorder and VHS \| EP worn tape | CCD bloom 0.6 and veiling glare 0.25 / 0.3. |
| VHS \| Hi8 camcorder | CCD bloom 0.7, veil 0.2, purple fringe 0.3. |
| Phone presets and VHS \| SP letterboxed movie | Unchanged. The approved iPhone indoor-night look is untouched. |

In the main node the `glow` group slider scales the glow family too. Any glow parameter can be set with `glowfx.*` overrides, for example `glowfx.diffusion=pro_mist` plus `glowfx.diffusion_grade=1/2` plus `glowfx.diffusion_amount=1` on any preset.


## Colour family: H3R Color (Mickmumpitz/Looks/color)

Colour grading with presets, for the same image batches. The code is in `looks_color.py`. Float in, float out (no 8-bit quantisation between nodes), **stateless** (a pixel always gets the same grade, so there is no flicker and no carry-over between chunks), **strength 0 is an exact identity** (tested for every preset, maximum difference 0.0), and the node changes neither the frame rate, nor the frame size, nor the audio. CPU only, about 0.1 to 0.4 s per 1344x768 frame.

**The presets are characterisations by description** (what a stock or grade is known for: warm peach skin and pastel greens for Portra, teal shadows and warm highlights for the blockbuster split, and so on). They are not measured stock data and not LUTs. Treat them as starting points; everything is adjustable.

### H3R Color

| Input | Meaning |
|---|---|
| `images` | IMAGE batch |
| `preset` | One of the presets below. Default `Phone \| iPhone warm` |
| `strength` | 0 = off (exact identity), 1 = preset, 2 = double. Every amount moves from neutral to the preset value |
| `balance`, `tone`, `saturation`, `hue` | Group multipliers (0 to 2) on top of `strength`. balance = white balance, CDL and the shadow / mid / highlight tints; tone = exposure, contrast, black lift, white level, highlight compression; saturation = saturation, vibrance, tone-dependent saturation, hue-band saturation and luminance, dye density, black and white; hue = hue-band shifts and the skin hue pull |
| `mix` | Crossfade between the original (0) and the graded frame (1) |
| `skin_protect` | Extra protection: blend the grade back to the original on skin. The larger of this and the preset's own value is used |
| `exposure_shift`, `temperature_shift`, `tint_shift` | Quick tweaks added on top of any preset (stops; -1 cool to +1 warm; -1 green to +1 magenta) |
| `overrides` | `color.param=value`, one per line, absolute, applied last. Example: `color.saturation=0.8`, `color.hue_orange=-3`, `color.sat_green=0.7`, `color.black_lift=0.03` |

Outputs: `images`, `info` (JSON: the preset, its description and every parameter it changed).

### Presets

16 presets. A first version had 32; the near-duplicates were removed by measured similarity.

| Preset | What it does |
|---|---|
| Natural \| Cool morning | Early light: cooler white balance, blue-leaning shadows, warm skin kept. |
| Phone \| iPhone warm | Smart-HDR rendering of an ordinary scene: slightly warm white, warm skin, flat desaturated highlights, lifted shadows that lose colour, restrained greens and blues. |
| Phone \| Samsung vivid | The punchy one: cooler white, enhanced blues and greens, bright saturated colour. Strong on purpose; use strength 0.5 if it is too much. |
| Phone \| HLG flat (SDR playback) | What an HLG / Dolby Vision phone clip looks like on an SDR screen: low contrast, milky blacks, flat grey highlights, muted colour. |
| Film \| Kodak Gold 200 | Consumer negative: warm yellow cast, rich reds and yellows, slightly green shadows, nostalgic and sunny. |
| Film \| Fuji 400H (pastel green) | Airy, pale and cool: lifted exposure, soft cyan-green shadows, pink-white highlights, gentle greens. |
| Film \| Kodachrome 64 | Slide-film richness: deep reds, strong blues, warm white, high contrast, dense saturated colour that stays pleasant on skin. |
| Cinema \| Teal & orange (restrained) | The blockbuster split, kept in check: teal shadows, warm highlights, skin protected so it stays human. |
| Cinema \| Bleach bypass | Skipped bleach step: high contrast, heavily desaturated colour, deep blacks, silvery highlights. |
| Cinema \| Muted drama | Serious, quiet colour: low saturation, olive greens, cool grey blues, slightly cool balance, firm contrast. |
| Cinema \| Golden hour glow | Sunset in the whole frame: warm balance, amber highlights and mids, soft blacks, blues turned teal. |
| Cinema \| Day for night | Daylight made into night: two stops under, cold blue, desaturated, deep blue shadows, skin kept alive. |
| B&W \| Soft documentary | Panchromatic black and white with gentle contrast and lifted blacks, like a fine-grain 400 ISO negative. |
| B&W \| Noir contrast | Hard black and white: deep blacks, bright whites, orange-leaning filter that darkens skies and lightens skin. |
| B&W \| Sepia print | Toned print: monochrome with brown mids and warm highlights, faded blacks and paper white. |
| Era \| Cross-process | E-6 slide film developed in C-41: green-cyan shadows, yellow highlights, high contrast, strong colour shifts. |

Calm and realistic (no punchy HDR look): `Natural | Cool morning`, `Phone | iPhone warm` (the default), `Phone | HLG flat`, `Film | Kodak Gold 200`, `Film | Fuji 400H`, `Cinema | Teal & orange (restrained)`, `Cinema | Muted drama`. Strong on purpose: `Phone | Samsung vivid`, `Film | Kodachrome 64`, `Cinema | Bleach bypass`, `Cinema | Golden hour glow`, `Cinema | Day for night`, `Era | Cross-process` and the three black and white looks; use strength 0.5 if they are too much.

**A blank start:** set `strength` to 0 and use `overrides` and the shift inputs; they are applied on top of the (zeroed) preset, so the picture starts untouched and only your settings change it. Looks that were cut, and the preset to use instead: Soft real, Pixel, Vision3 and Portra are covered by `Phone | iPhone warm` at strength 0.5 to 1; Warm afternoon by `Film | Kodak Gold 200` or `temperature_shift`; Overcast flat, Faded matte and Home video colour by `Phone | HLG flat`; Ektar and Technicolor by `Phone | Samsung vivid` at strength 1.5; CineStill by `Cinema | Teal & orange`; Pastel dream by `Film | Fuji 400H`; the red-filter black and white by `B&W | Noir contrast` or the Black & White stage node; 70s and 90s looks by `Film | Kodak Gold 200` or `Cinema | Teal & orange`.

### What the grade does, in order

1. Exposure and white balance (temperature, tint) in linear light.
2. Black and white as a channel mix (a colour filter on the lens), amount 0 to 1.
3. Contrast: a symmetric power curve around a pivot on luma, hue preserving.
4. ASC CDL: slope, offset, power per channel, and CDL saturation, in the display domain.
5. Colour balance for shadows, mids and highlights: hue plus amount each, chroma only (the luma of the tint is removed, so it changes colour, not brightness), with a movable split point.
6. Saturation, vibrance (lifts low-saturation colours first), shadow and highlight saturation, gamut roll-off.
7. Skin hue pull (skin hues compressed towards one warm hue), eight hue bands (red, orange, yellow, green, cyan, blue, purple, magenta: hue shift in degrees, saturation and luminance multipliers; grey pixels are left alone) and dye density (saturated colours get darker, like a print).
8. Fade: black lift, white level and a highlight knee that compresses the top.
9. Skin protection: the whole grade is blended back to the original on skin, using a YCrCb skin mask (it can catch some orange fabric).

### Stage nodes (Mickmumpitz/Looks/color/stages)

| Node | Parameters |
|---|---|
| H3R Color: Balance + Tone | exposure, temperature, tint, contrast, black lift, white level, highlight compression and knee, shadow / mid / highlight hue and amount, balance |
| H3R Color: CDL (slope / offset / power) | slope, offset and power for R, G and B, saturation |
| H3R Color: Saturation + Hue Bands | saturation, vibrance, shadow and highlight saturation, gamut roll-off, dye density, skin hue pull, skin protect, and hue / sat / lum for the eight bands |
| H3R Color: Black & White | amount, filter mix (R, G, B), contrast, black lift, white level, and a toning hue and amount (sepia, selenium, cold) |

Every stage node is an exact identity at its default values (except Black & White, which is monochrome by default).

### `color.*` parameters (for `overrides`)

`exposure`, `temperature`, `tint`, `mono`, `mono_r`, `mono_g`, `mono_b`, `contrast`, `pivot`, `slope_r` / `slope_g` / `slope_b`, `offset_r` / `offset_g` / `offset_b`, `power_r` / `power_g` / `power_b`, `cdl_sat`, `shadow_hue`, `shadow_amt`, `mid_hue`, `mid_amt`, `high_hue`, `high_amt`, `balance`, `saturation`, `vibrance`, `shadow_sat`, `high_sat`, `sat_rolloff`, `density`, `skin_pull`, `skin_protect`, `black_lift`, `white_level`, `hi_knee`, `hi_comp`, and for each band (`red`, `orange`, `yellow`, `green`, `cyan`, `blue`, `purple`, `magenta`) `hue_<band>` (degrees), `sat_<band>` and `lum_<band>` (multipliers).

### Limits

* The grade works on the display-referred picture. It cannot recover clipped highlights or add dynamic range, and a 'film stock' look here is a colour and tone treatment, not grain, halation or gate weave (those are in H3R Look and H3R Glow; chain them).
* The skin mask is a colour mask, not a face model. Orange or red clothes count as skin a little, so `skin_protect` can also soften them.
* Strong presets on already saturated plates (a red jacket under Technicolor, Ektar or Cross-process) clip easily. Lower the strength or the `saturation` group.
* The 'Day for night' preset darkens and cools a daylight plate; it does not hide hard sun shadows or a bright sky.
* The hue-band windows are 26 degrees wide, so neighbouring bands overlap; a band edit also touches a little of its neighbours.
