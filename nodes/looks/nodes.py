"""ComfyUI nodes for H3R Looks (phone video, VHS / Hi8, cinema camera). CPU; torch only for the tensors in and out.

Imported from the stand-alone ComfyUI-H3R-Looks pack. The node IDs (H3R...), input names and defaults are unchanged, so
workflows saved with that pack keep loading; only the menu category moved to Mickmumpitz/Looks."""
from __future__ import annotations

import copy
import json

import numpy as np
import torch

from .looks_core import build_config, run_look, single_stage_config, apply_overrides
from .looks_presets import PRESET_NAMES, GROUP_NAMES, DEFAULTS, PRESETS
from .looks_audio import process_audio
from .looks_glow import GLOW_DEFAULTS, GLOW_AMOUNTS, GLOW_PRESETS, GLOW_PRESET_NAMES, FILTERS, GRADES
from .looks_color import (COLOR_DEFAULTS, COLOR_PRESETS, COLOR_PRESET_NAMES, COLOR_GROUP_NAMES, DEFAULT_COLOR_PRESET,
                          BANDS, build_color_config, stage_color_config, grade_frame)

CAT = "Mickmumpitz/Looks"


def _to_np(images):
    x = images[..., :3].detach().cpu().float().numpy()
    return np.ascontiguousarray(x, np.float32)


def _to_t(u8):
    return torch.from_numpy(u8.astype(np.float32) / 255.0)


def _progress(total):
    try:
        import comfy.utils  # type: ignore
        bar = comfy.utils.ProgressBar(total)
        return lambda i, n: bar.update_absolute(i, n)
    except Exception:
        return None


def _audio(audio, mode, amount, seed):
    if audio is None or mode in ("", "none") or amount <= 0:
        return audio
    wf = audio["waveform"]
    sr = int(audio["sample_rate"])
    arr = wf.detach().cpu().float().numpy()
    out = np.stack([process_audio(arr[b], sr, mode, amount, seed) for b in range(arr.shape[0])], 0)
    return {"waveform": torch.from_numpy(out.astype(np.float32)), "sample_rate": sr}


def _run(images, cfg, seed, fps, ffmpeg=""):
    frames = _to_np(images)
    out, fps_out, info = run_look(frames, cfg, seed=seed, fps_in=fps, progress=_progress(len(frames)), ffmpeg=ffmpeg)
    return _to_t(out), float(fps_out), info


# ----------------------------------------------------------------------------------------------- main node


class H3RLook:
    @classmethod
    def INPUT_TYPES(cls):
        # the audio group slider is called audio_amount: a FLOAT named "audio" replaced the optional AUDIO socket
        g = {("audio_amount" if name == "audio" else name): ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}) for name in (["audio"] + [n for n in GROUP_NAMES if n != "audio"])}  # audio first: saved workflows keep their widget order
        return {
            "required": {
                "images": ("IMAGE",),
                "preset": (PRESET_NAMES, {"default": PRESET_NAMES[1]}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2 ** 31 - 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                  "tooltip": "frame rate of the input batch"}),
            },
            "optional": {
                "audio": ("AUDIO",),
                **g,
                "output_fps": (["preset", "keep", "24", "25", "30", "60"], {"default": "preset"}),
                "tape_fields": (["preset", "weave", "blend", "bob", "progressive", "pulldown"], {"default": "preset"}),
                "tape_aspect": (["preset", "crop_4_3", "letterbox", "keep"], {"default": "preset"}),
                "tape_out_height": ("INT", {"default": 0, "min": 0, "max": 2160, "tooltip": "0 = input height"}),
                "codec": (["preset", "off", "h264", "hevc", "mpeg2", "jpeg"], {"default": "preset"}),
                "overrides": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": "stage.param=value per line, e.g. vhs.dropouts=20"}),
                "ffmpeg_path": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "info")
    FUNCTION = "apply"
    CATEGORY = CAT
    DESCRIPTION = "Phone video / VHS / Hi8 / cinema-camera look with presets, strength, per-group amounts and audio."

    def apply(self, images, preset, strength, seed, fps, audio=None, output_fps="preset", tape_fields="preset",
              tape_aspect="preset", tape_out_height=0, codec="preset", overrides="", ffmpeg_path="", **groups):
        groups = {("audio" if k == "audio_amount" else k): float(v) for k, v in groups.items() if k in GROUP_NAMES or k == "audio_amount"}
        cfg = build_config(preset, strength, groups, "")
        if output_fps != "preset":
            cfg["cadence"]["fps"] = output_fps
        if tape_fields != "preset":
            cfg["vhs"]["field_mode"] = tape_fields
        if tape_aspect != "preset":
            cfg["vhs"]["aspect"] = tape_aspect
        if tape_out_height:
            cfg["vhs"]["out_height"] = int(tape_out_height)
        if codec == "off":
            cfg["compression"]["enabled"] = False
        elif codec != "preset":
            cfg["compression"]["codec"] = codec
            if cfg["compression"]["bitrate_mbps_1080p30"] <= 0:
                cfg["compression"]["bitrate_mbps_1080p30"] = 10.0
            cfg["compression"]["enabled"] = True
        if overrides.strip():
            cfg = _apply_overrides(cfg, overrides)
        img, fps_out, info = _run(images, cfg, seed, fps, ffmpeg_path)
        a = cfg["audio"]
        aud = _audio(audio, a["mode"], a["amount"] if a.get("enabled") else 0.0, seed)
        return (img, aud, fps_out, json.dumps(info))


def _apply_overrides(cfg, text):
    return apply_overrides(copy.deepcopy(cfg), text)


# ----------------------------------------------------------------------------------------------- stage nodes


class _StageBase:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = CAT + "/stages"

    @staticmethod
    def _common():
        return {"images": ("IMAGE",), "seed": ("INT", {"default": 1, "min": 0, "max": 2 ** 31 - 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001})}


def _f(d, lo=0.0, hi=2.0, st=0.01):
    return ("FLOAT", {"default": d, "min": lo, "max": hi, "step": st})


class H3RLookFilmTone(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(),
                             "exposure": _f(0.0, -3, 3), "contrast": _f(1.08, 0.5, 2), "shoulder": _f(1.0, -2, 4),
                             "toe": _f(0.012, 0.001, 0.1, 0.001), "white_balance": _f(0.05, -1, 1),
                             "tint": _f(0.0, -1, 1), "saturation": _f(0.96, 0, 2), "subtractive": _f(0.35, 0, 1),
                             "skin_compress": _f(0.35, 0, 1), "green_shift": _f(8.0, -30, 30, 0.5),
                             "split_shadows": _f(0.35, 0, 1), "split_highlights": _f(0.3, 0, 1),
                             "path_to_white": _f(0.45, 0, 1)}}

    def apply(self, images, seed, fps, exposure, contrast, shoulder, toe, white_balance, tint, saturation, subtractive,
              skin_compress, green_shift, split_shadows, split_highlights, path_to_white):
        cfg = single_stage_config("film_tone", dict(exposure=exposure, contrast=contrast, shoulder=shoulder, toe=toe,
                                                    wb=white_balance, tint=tint),
                                  {"film_color": dict(saturation=saturation, subtractive=subtractive,
                                                      skin_compress=skin_compress, green_shift=green_shift,
                                                      split_shadows=split_shadows, split_highlights=split_highlights,
                                                      path_to_white=path_to_white)})
        cfg["_family"] = "cinema"
        return (_run(images, cfg, seed, fps)[0],)


class H3RLookGrain(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "amount": _f(0.02, 0, 0.2, 0.001), "size": _f(0.75, 0.3, 4.0),
                             "color": _f(0.55, 0, 1), "response": (["print", "neg", "digital"],)}}

    def apply(self, images, seed, fps, amount, size, color, response):
        cfg = single_stage_config("grain", dict(amount=amount, size=size, color=color, response=response))
        return (_run(images, cfg, seed, fps)[0],)


class H3RLookHalation(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "halation": _f(0.12, 0, 1), "threshold": _f(1.0, 0.2, 6),
                             "radius": _f(0.012, 0.002, 0.06, 0.001), "bloom": _f(0.035, 0, 0.5, 0.005),
                             "bloom_radius": _f(0.03, 0.005, 0.1, 0.005)}}

    def apply(self, images, seed, fps, halation, threshold, radius, bloom, bloom_radius):
        cfg = single_stage_config("halation", dict(amount=halation, threshold=threshold, radius=radius),
                                  {"bloom": dict(amount=bloom, radius=bloom_radius)})
        return (_run(images, cfg, seed, fps)[0],)


class H3RLookLens(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "vignette": _f(0.14, 0, 1), "corner_softness": _f(0.2, 0, 1),
                             "global_softness": _f(0.0, 0, 1), "chromatic_aberration": _f(0.0005, 0, 0.005, 0.0001)}}

    def apply(self, images, seed, fps, vignette, corner_softness, global_softness, chromatic_aberration):
        cfg = single_stage_config("lens", dict(vignette=vignette, softness=corner_softness,
                                               soft_global=global_softness, ca=chromatic_aberration))
        return (_run(images, cfg, seed, fps)[0],)


def _preset_subset(preset, strength, keep, groups=None):
    cfg = build_config(preset, strength, groups or {}, "")
    for st in list(DEFAULTS):
        if st not in keep:
            cfg[st]["enabled"] = False
    return cfg


class H3RLookPhoneISP(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        phones = [p for p in PRESET_NAMES if p.startswith("Phone")]
        return {"required": {**cls._common(), "phone": (phones,), "hdr_tone": _f(1.0), "color": _f(1.0),
                             "noise_reduction": _f(1.0), "noise": _f(1.0), "sharpening": _f(1.0), "glow": _f(1.0),
                             "auto_exposure": _f(1.0)}}

    def apply(self, images, seed, fps, phone, hdr_tone, color, noise_reduction, noise, sharpening, glow, auto_exposure):
        cfg = _preset_subset(phone, 1.0, {"exposure", "lens", "glow", "phone_tone", "phone_color", "phone_nr",
                                          "phone_noise", "sharpen"},
                             {"tone": 1.0, "color": color, "grain_noise": noise, "detail": 1.0, "glow": glow})
        for k in ("shadow_lift", "highlight_knee", "ltm", "contrast"):
            cfg["phone_tone"][k] *= hdr_tone
        for k in ("bilateral", "chroma_blur", "tnr"):
            cfg["phone_nr"][k] *= noise_reduction
        cfg["sharpen"]["amount"] *= sharpening
        for k in ("ae_ev", "ae_reweight_ev", "wb_drift", "face_priority"):
            cfg["exposure"][k] *= auto_exposure
        cfg["_family"] = "phone"
        return (_run(images, cfg, seed, fps)[0],)


class H3RLookShake(_StageBase):
    STYLES = {"phone EIS float": "Phone | iPhone daylight", "cheap phone EIS + rolling shutter": "Phone | Android mid-range",
              "camcorder handheld": "VHS | SP home camcorder", "35mm gate weave": "Cinema | ARRI-ish 35mm film",
              "16mm gate weave": "Cinema | 16mm film"}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "style": (list(cls.STYLES),), "amount": _f(1.0, 0, 4),
                             "rolling_shutter": _f(1.0, 0, 4)}}

    def apply(self, images, seed, fps, style, amount, rolling_shutter):
        cfg = _preset_subset(self.STYLES[style], 1.0, {"shake", "weave"}, {"motion": amount})
        cfg["shake"]["rs_readout"] *= rolling_shutter / max(amount, 1e-3)
        cfg["shake"]["jello"] *= rolling_shutter / max(amount, 1e-3)
        cfg["weave"]["flicker"] = 0.0
        return (_run(images, cfg, seed, fps)[0],)


class H3RLookVHSSignal:
    TAPES = {"VHS SP": "VHS | SP home camcorder", "VHS EP worn": "VHS | EP worn tape", "Hi8": "VHS | Hi8 camcorder",
             "VHS SP (movie, no camera)": "VHS | SP letterboxed movie"}
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "apply"
    CATEGORY = CAT + "/stages"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**_StageBase._common(), "tape": (list(cls.TAPES),), "amount": _f(1.0, 0, 2),
                             "fields": (["weave", "blend", "bob", "progressive", "pulldown"],),
                             "aspect": (["crop_4_3", "letterbox", "keep"],),
                             "out_height": ("INT", {"default": 0, "min": 0, "max": 2160}),
                             "tracking": _f(1.0, 0, 4), "dropouts": _f(1.0, 0, 4), "head_switching": _f(1.0, 0, 4),
                             "generations": ("INT", {"default": 0, "min": 0, "max": 5, "tooltip": "0 = tape default"}),
                             "date_stamp": ("BOOLEAN", {"default": False}),
                             "date_text": ("STRING", {"default": "NOV 4 1994"})}}

    def apply(self, images, seed, fps, tape, amount, fields, aspect, out_height, tracking, dropouts, head_switching,
              generations, date_stamp, date_text):
        cfg = _preset_subset(self.TAPES[tape], 1.0, {"vhs"}, {"signal": amount})
        v = cfg["vhs"]
        v.update(field_mode=fields, aspect=aspect, out_height=out_height, date_stamp=bool(date_stamp),
                 date_text=date_text)
        v["tracking_rate"] *= tracking
        v["tracking_shift_px"] *= min(tracking, 2.0) if tracking > 0 else 0
        v["dropouts"] *= dropouts
        v["head_switch_px"] *= head_switching
        if generations:
            v["generations"] = generations
        img, fps_out, _ = _run(images, cfg, seed, fps)
        return (img, fps_out)


class H3RLookCompression(_StageBase):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "codec": (["hevc", "h264", "mpeg2", "jpeg"],),
                             "bitrate_mbps_at_1080p30": _f(10.0, 0.2, 100, 0.1), "gop_seconds": _f(1.0, 0.04, 10),
                             "jpeg_quality": ("INT", {"default": 60, "min": 5, "max": 100})},
                "optional": {"ffmpeg_path": ("STRING", {"default": ""})}}

    def apply(self, images, seed, fps, codec, bitrate_mbps_at_1080p30, gop_seconds, jpeg_quality, ffmpeg_path=""):
        cfg = single_stage_config("compression", dict(codec=codec, bitrate_mbps_1080p30=bitrate_mbps_at_1080p30,
                                                      gop_s=gop_seconds, jpeg_quality=jpeg_quality))
        return (_run(images, cfg, seed, fps, ffmpeg_path)[0],)


class H3RLookCadence:
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FUNCTION = "apply"
    CATEGORY = CAT + "/stages"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "fps": ("FLOAT", {"default": 24.0, "min": 1, "max": 240}),
                             "target_fps": (["30", "24", "25", "60"],), "mode": (["flow", "blend", "dup"],),
                             "shutter_blur": _f(0.0, 0, 2)}}

    def apply(self, images, fps, target_fps, mode, shutter_blur):
        cfg = single_stage_config("cadence", dict(fps=target_fps, mode=mode))
        if shutter_blur > 0:
            cfg["shutter"].update(enabled=True, amount=shutter_blur)
        img, fps_out, _ = _run(images, cfg, 1, fps)
        return (img, fps_out)


class H3RLookAudio:
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "apply"
    CATEGORY = CAT + "/stages"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"audio": ("AUDIO",), "mode": (["phone", "vhs_sp", "vhs_ep", "hi8"],),
                             "amount": _f(1.0, 0, 2), "seed": ("INT", {"default": 1, "min": 0, "max": 2 ** 31 - 1})}}

    def apply(self, audio, mode, amount, seed):
        return (_audio(audio, mode, amount, seed),)


# ----------------------------------------------------------------------------------------------- glow family


def _parse_tint(text):
    text = (text or "").strip()
    if not text:
        return None
    v = [float(u) for u in text.replace("[", "").replace("]", "").split(",")]
    if len(v) != 3:
        raise ValueError("tint must be three numbers r,g,b")
    return v


def _glow_cfg(params, strength=1.0, threshold_offset=0.0, radius_mult=1.0, tint="", overrides=""):
    p = dict(GLOW_DEFAULTS)
    p.update(params)
    for k in GLOW_AMOUNTS:
        p[k] = float(p[k]) * float(strength)
    p["threshold_offset"] = float(p.get("threshold_offset", 0.0)) + float(threshold_offset)
    p["radius_mult"] = float(p.get("radius_mult", 1.0)) * float(radius_mult)
    tv = _parse_tint(tint)
    if tv:
        p["bloom_tint"] = tv
        p["streak_tint"] = tv
    cfg = single_stage_config("glowfx", p)
    if overrides.strip():
        cfg = apply_overrides(cfg, overrides)
    return cfg


class H3RGlow:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "preset": (GLOW_PRESET_NAMES, {"default": "1/4 Black Pro-Mist"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05}),
                "threshold_offset": ("FLOAT", {"default": 0.0, "min": -4.0, "max": 4.0, "step": 0.1,
                                               "tooltip": "stops added to every threshold (negative = more glow)"}),
                "radius_mult": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 2 ** 31 - 1}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001}),
            },
            "optional": {
                "diffusion": (["preset", "none"] + list(FILTERS), {"default": "preset"}),
                "grade": (["preset"] + list(GRADES), {"default": "preset"}),
                "tint": ("STRING", {"default": "", "tooltip": "r,g,b for bloom / streak, e.g. 1,0.8,0.6"}),
                "overrides": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": "glowfx.param=value per line, e.g. glowfx.halation_gauge=16mm"}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = CAT + "/glow"
    DESCRIPTION = "Halation, diffusion filters (Pro-Mist family, Glimmerglass, CineBloom), bloom, anamorphic " \
                  "streaks, ghosts, veiling glare, vintage lens glow; scene-linear and energy-aware."

    def apply(self, images, preset, strength, threshold_offset, radius_mult, seed, fps, diffusion="preset",
              grade="preset", tint="", overrides=""):
        params = dict(GLOW_PRESETS[preset])
        if diffusion != "preset":
            params["diffusion"] = diffusion
            if diffusion != "none" and float(params.get("diffusion_amount", 0)) <= 0:
                params["diffusion_amount"] = 1.0
        if grade != "preset":
            params["diffusion_grade"] = grade
        cfg = _glow_cfg(params, strength, threshold_offset, radius_mult, tint, overrides)
        return (_run(images, cfg, seed, fps)[0],)


class _GlowStage:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = CAT + "/glow"

    @staticmethod
    def _common():
        return {"images": ("IMAGE",), "seed": ("INT", {"default": 1, "min": 0, "max": 2 ** 31 - 1})}


class H3RGlowHalation(_GlowStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "gauge": (["35mm", "16mm", "super8", "65mm"],),
                             "amount": _f(1.0, 0, 4), "threshold_stops": _f(2.0, -2, 6, 0.1),
                             "orange": _f(0.35, 0, 1.5), "spill_only": _f(0.7, 0, 1),
                             "remjet_removed": ("BOOLEAN", {"default": False,
                                                            "tooltip": "CineStill-style: no anti-halation layer"}),
                             "radius_mult": _f(1.0, 0.25, 4)}}

    def apply(self, images, seed, gauge, amount, threshold_stops, orange, spill_only, remjet_removed, radius_mult):
        cfg = _glow_cfg(dict(halation=amount, halation_gauge=gauge, halation_threshold=threshold_stops,
                             halation_hue=orange, halation_spill=spill_only, halation_remjet=bool(remjet_removed)),
                        1.0, 0.0, radius_mult)
        return (_run(images, cfg, seed, 24.0)[0],)


class H3RGlowDiffusion(_GlowStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "filter": (list(FILTERS),), "grade": (list(GRADES), {"default": "1/4"}),
                             "amount": _f(1.0, 0, 3), "threshold_offset": _f(0.0, -4, 4, 0.1),
                             "radius_mult": _f(1.0, 0.25, 4)}}

    def apply(self, images, seed, filter, grade, amount, threshold_offset, radius_mult):  # noqa: A002
        cfg = _glow_cfg(dict(diffusion=filter, diffusion_grade=grade, diffusion_amount=amount), 1.0,
                        threshold_offset, radius_mult)
        return (_run(images, cfg, seed, 24.0)[0],)


class H3RGlowBloom(_GlowStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "amount": _f(1.0, 0, 4), "threshold_stops": _f(1.5, -3, 6, 0.1),
                             "knee": _f(1.0, 0.05, 3), "radius": _f(0.012, 0.002, 0.08, 0.001),
                             "levels": ("INT", {"default": 6, "min": 1, "max": 9}), "falloff": _f(0.7, 0.2, 1.0),
                             "tint": ("STRING", {"default": "1,1,1"}), "energy_conserve": _f(0.5, 0, 1)}}

    def apply(self, images, seed, amount, threshold_stops, knee, radius, levels, falloff, tint, energy_conserve):
        cfg = _glow_cfg(dict(bloom=amount, bloom_threshold=threshold_stops, bloom_knee=knee, bloom_radius=radius,
                             bloom_levels=levels, bloom_falloff=falloff, bloom_conserve=energy_conserve), 1.0, 0.0,
                        1.0, tint)
        return (_run(images, cfg, seed, 24.0)[0],)


class H3RGlowStreak(_GlowStage):
    COLORS = {"blue": "0.45,0.7,1.0", "amber": "1.0,0.68,0.32", "white": "1,1,1"}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "amount": _f(1.0, 0, 4), "threshold_stops": _f(3.0, -2, 6, 0.1),
                             "length": _f(0.35, 0.05, 1.5), "color": (["blue", "amber", "white", "custom"],),
                             "custom_tint": ("STRING", {"default": "0.6,0.8,1.0"})}}

    def apply(self, images, seed, amount, threshold_stops, length, color, custom_tint):
        tint = custom_tint if color == "custom" else self.COLORS[color]
        cfg = _glow_cfg(dict(streak=amount, streak_threshold=threshold_stops, streak_length=length), 1.0, 0.0, 1.0)
        cfg["glowfx"]["streak_tint"] = _parse_tint(tint)
        return (_run(images, cfg, seed, 24.0)[0],)


class H3RGlowLens(_GlowStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**cls._common(), "ghosts": _f(0.0, 0, 4), "ghost_threshold": _f(3.0, -2, 6, 0.1),
                             "veiling_glare": _f(0.5, 0, 4), "veil_threshold": _f(2.0, -2, 6, 0.1),
                             "vintage_glow": _f(0.5, 0, 3), "vintage_radius": _f(0.006, 0.001, 0.03, 0.0005),
                             "purple_fringe": _f(0.0, 0, 3), "chromatic_aberration": _f(0.0, 0, 4)}}

    def apply(self, images, seed, ghosts, ghost_threshold, veiling_glare, veil_threshold, vintage_glow,
              vintage_radius, purple_fringe, chromatic_aberration):
        cfg = _glow_cfg(dict(ghosts=ghosts, ghost_threshold=ghost_threshold, veil=veiling_glare,
                             veil_threshold=veil_threshold, vintage=vintage_glow, vintage_radius=vintage_radius,
                             fringe=purple_fringe, ca=chromatic_aberration))
        return (_run(images, cfg, seed, 24.0)[0],)


# ----------------------------------------------------------------------------------------------- colour family


def _grade_batch(images, cfg, mix=1.0):
    """Grade a batch frame by frame in float (no 8-bit quantisation); `mix` crossfades with the original."""
    n = int(images.shape[0])
    bar = _progress(n)
    out = np.empty(tuple(images.shape[:3]) + (3,), np.float32)
    for i in range(n):
        src = images[i, ..., :3].detach().cpu().float().numpy()
        g = grade_frame(np.ascontiguousarray(src, np.float32), cfg)
        out[i] = g if mix >= 0.9999 else src * (1.0 - mix) + g * mix
        if bar:
            bar(i + 1, n)
    return torch.from_numpy(np.clip(out, 0.0, 1.0))


def _color_info(cfg):
    p = cfg["color"]
    changed = {k: round(float(v), 4) for k, v in p.items() if abs(float(v) - float(COLOR_DEFAULTS[k])) > 1e-9}
    return json.dumps({"preset": cfg.get("_preset"), "strength": cfg.get("_strength"),
                       "description": cfg.get("_desc", ""), "changed_parameters": changed})


class H3RColor:
    @classmethod
    def INPUT_TYPES(cls):
        g = {name: ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                              "tooltip": "multiplier on top of strength for this group of parameters"})
             for name in COLOR_GROUP_NAMES}
        return {
            "required": {
                "images": ("IMAGE",),
                "preset": (COLOR_PRESET_NAMES, {"default": DEFAULT_COLOR_PRESET}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "0 = off (exact identity), 1 = preset, 2 = double"}),
            },
            "optional": {
                **g,
                "mix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "crossfade between the original (0) and the graded frame (1)"}),
                "skin_protect": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "extra protection: blend the grade back to the original on "
                                                      "skin (the larger of this and the preset's own value is used)"}),
                "exposure_shift": ("FLOAT", {"default": 0.0, "min": -3.0, "max": 3.0, "step": 0.05,
                                             "tooltip": "stops added on top of the preset"}),
                "temperature_shift": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                                "tooltip": "-1 cool .. +1 warm, added on top of the preset"}),
                "tint_shift": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.02,
                                         "tooltip": "-1 green .. +1 magenta, added on top of the preset"}),
                "overrides": ("STRING", {"multiline": True, "default": "",
                                         "tooltip": "color.param=value per line, absolute, e.g. color.saturation=0.8 "
                                                    "or color.hue_orange=-3 or color.sat_green=0.7"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "apply"
    CATEGORY = CAT + "/color"
    DESCRIPTION = ("Colour grade with presets: natural, phone, film stocks, cinema grades, black and white, eras and "
                   "stylised looks. Float in, float out, stateless (no flicker), strength 0 = exact identity.")

    def apply(self, images, preset, strength, mix=1.0, skin_protect=0.0, exposure_shift=0.0, temperature_shift=0.0,
              tint_shift=0.0, overrides="", **groups):
        groups = {k: float(v) for k, v in groups.items() if k in COLOR_GROUP_NAMES}
        shifts = {k: v for k, v in (("exposure", exposure_shift), ("temperature", temperature_shift),
                                    ("tint", tint_shift)) if v}
        cfg = build_color_config(preset, strength, groups, overrides, skin_protect, shifts)
        return (_grade_batch(images, cfg, float(mix)), _color_info(cfg))


class _ColorStage:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = CAT + "/color/stages"

    def _run_stage(self, images, params):
        return (_grade_batch(images, stage_color_config(params)),)


class H3RColorBalanceTone(_ColorStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "exposure": _f(0.0, -4, 4, 0.05), "temperature": _f(0.0, -1, 1, 0.02),
            "tint": _f(0.0, -1, 1, 0.02), "contrast": _f(1.0, 0.4, 2.0, 0.01), "black_lift": _f(0.0, 0, 0.3, 0.002),
            "white_level": _f(1.0, 0.6, 1.0, 0.005), "highlight_compression": _f(0.0, 0, 0.5, 0.01),
            "highlight_knee": _f(0.78, 0.3, 0.95, 0.01),
            "shadow_hue": _f(210.0, 0, 360, 1), "shadow_amount": _f(0.0, -0.1, 0.1, 0.001),
            "mid_hue": _f(40.0, 0, 360, 1), "mid_amount": _f(0.0, -0.1, 0.1, 0.001),
            "high_hue": _f(40.0, 0, 360, 1), "high_amount": _f(0.0, -0.1, 0.1, 0.001),
            "balance": _f(0.0, -1, 1, 0.02)}}

    def apply(self, images, exposure, temperature, tint, contrast, black_lift, white_level, highlight_compression,
              highlight_knee, shadow_hue, shadow_amount, mid_hue, mid_amount, high_hue, high_amount, balance):
        return self._run_stage(images, dict(
            exposure=exposure, temperature=temperature, tint=tint, contrast=contrast, black_lift=black_lift,
            white_level=white_level, hi_comp=highlight_compression, hi_knee=highlight_knee, shadow_hue=shadow_hue,
            shadow_amt=shadow_amount, mid_hue=mid_hue, mid_amt=mid_amount, high_hue=high_hue, high_amt=high_amount,
            balance=balance))


class H3RColorCDL(_ColorStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "slope_r": _f(1.0, 0, 3, 0.005), "slope_g": _f(1.0, 0, 3, 0.005), "slope_b": _f(1.0, 0, 3, 0.005),
            "offset_r": _f(0.0, -0.5, 0.5, 0.001), "offset_g": _f(0.0, -0.5, 0.5, 0.001),
            "offset_b": _f(0.0, -0.5, 0.5, 0.001),
            "power_r": _f(1.0, 0.2, 3, 0.005), "power_g": _f(1.0, 0.2, 3, 0.005), "power_b": _f(1.0, 0.2, 3, 0.005),
            "saturation": _f(1.0, 0, 3, 0.01)}}

    def apply(self, images, slope_r, slope_g, slope_b, offset_r, offset_g, offset_b, power_r, power_g, power_b,
              saturation):
        return self._run_stage(images, dict(slope_r=slope_r, slope_g=slope_g, slope_b=slope_b, offset_r=offset_r,
                                            offset_g=offset_g, offset_b=offset_b, power_r=power_r, power_g=power_g,
                                            power_b=power_b, cdl_sat=saturation))


class H3RColorSatHue(_ColorStage):
    @classmethod
    def INPUT_TYPES(cls):
        req = {"images": ("IMAGE",), "saturation": _f(1.0, 0, 3, 0.01), "vibrance": _f(0.0, -1, 2, 0.01),
               "shadow_saturation": _f(1.0, 0, 2, 0.01), "highlight_saturation": _f(1.0, 0, 2, 0.01),
               "gamut_rolloff": _f(0.0, 0, 1, 0.01), "dye_density": _f(0.0, 0, 1, 0.01),
               "skin_hue_pull": _f(0.0, 0, 1, 0.01), "skin_protect": _f(0.0, 0, 1, 0.05)}
        for b in BANDS:
            req[f"{b}_hue"] = _f(0.0, -60, 60, 0.5)
            req[f"{b}_sat"] = _f(1.0, 0, 2, 0.01)
            req[f"{b}_lum"] = _f(1.0, 0.3, 1.7, 0.01)
        return {"required": req}

    def apply(self, images, saturation, vibrance, shadow_saturation, highlight_saturation, gamut_rolloff, dye_density,
              skin_hue_pull, skin_protect, **bands):
        params = dict(saturation=saturation, vibrance=vibrance, shadow_sat=shadow_saturation,
                      high_sat=highlight_saturation, sat_rolloff=gamut_rolloff, density=dye_density,
                      skin_pull=skin_hue_pull, skin_protect=skin_protect)
        for b in BANDS:
            params[f"hue_{b}"] = bands[f"{b}_hue"]
            params[f"sat_{b}"] = bands[f"{b}_sat"]
            params[f"lum_{b}"] = bands[f"{b}_lum"]
        return self._run_stage(images, params)


class H3RColorMono(_ColorStage):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",), "amount": _f(1.0, 0, 1, 0.01),
            "filter_r": _f(0.30, -0.5, 1.5, 0.01), "filter_g": _f(0.59, -0.5, 1.5, 0.01),
            "filter_b": _f(0.11, -0.5, 1.5, 0.01), "contrast": _f(1.0, 0.4, 2.0, 0.01),
            "black_lift": _f(0.0, 0, 0.3, 0.002), "white_level": _f(1.0, 0.6, 1.0, 0.005),
            "tone_hue": _f(36.0, 0, 360, 1), "tone_amount": _f(0.0, -0.1, 0.1, 0.001)}}

    def apply(self, images, amount, filter_r, filter_g, filter_b, contrast, black_lift, white_level, tone_hue,
              tone_amount):
        return self._run_stage(images, dict(mono=amount, mono_r=filter_r, mono_g=filter_g, mono_b=filter_b,
                                            contrast=contrast, black_lift=black_lift, white_level=white_level,
                                            mid_hue=tone_hue, mid_amt=tone_amount, high_hue=tone_hue,
                                            high_amt=tone_amount * 0.4, shadow_hue=tone_hue,
                                            shadow_amt=tone_amount * 0.35))


NODE_CLASS_MAPPINGS = {
    "H3RColor": H3RColor,
    "H3RColorBalanceTone": H3RColorBalanceTone,
    "H3RColorCDL": H3RColorCDL,
    "H3RColorSatHue": H3RColorSatHue,
    "H3RColorMono": H3RColorMono,
    "H3RLook": H3RLook,
    "H3RLookFilmTone": H3RLookFilmTone,
    "H3RLookGrain": H3RLookGrain,
    "H3RLookHalation": H3RLookHalation,
    "H3RLookLens": H3RLookLens,
    "H3RLookPhoneISP": H3RLookPhoneISP,
    "H3RLookShake": H3RLookShake,
    "H3RLookVHSSignal": H3RLookVHSSignal,
    "H3RLookCompression": H3RLookCompression,
    "H3RLookCadence": H3RLookCadence,
    "H3RLookAudio": H3RLookAudio,
    "H3RGlow": H3RGlow,
    "H3RGlowHalation": H3RGlowHalation,
    "H3RGlowDiffusion": H3RGlowDiffusion,
    "H3RGlowBloom": H3RGlowBloom,
    "H3RGlowStreak": H3RGlowStreak,
    "H3RGlowLens": H3RGlowLens,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3RColor": "H3R Color",
    "H3RColorBalanceTone": "H3R Color: Balance + Tone",
    "H3RColorCDL": "H3R Color: CDL (slope / offset / power)",
    "H3RColorSatHue": "H3R Color: Saturation + Hue Bands",
    "H3RColorMono": "H3R Color: Black & White",
    "H3RLook": "H3R Look",
    "H3RLookFilmTone": "H3R Look: Film Tone + Colour",
    "H3RLookGrain": "H3R Look: Grain",
    "H3RLookHalation": "H3R Look: Halation + Bloom",
    "H3RLookLens": "H3R Look: Lens",
    "H3RLookPhoneISP": "H3R Look: Phone ISP",
    "H3RLookShake": "H3R Look: Shake / Gate Weave",
    "H3RLookVHSSignal": "H3R Look: VHS / Hi8 Signal",
    "H3RLookCompression": "H3R Look: Compression",
    "H3RLookCadence": "H3R Look: Cadence (fps)",
    "H3RLookAudio": "H3R Look: Audio",
    "H3RGlow": "H3R Glow",
    "H3RGlowHalation": "H3R Glow: Film Halation",
    "H3RGlowDiffusion": "H3R Glow: Diffusion Filter",
    "H3RGlowBloom": "H3R Glow: Bloom (multi-scale)",
    "H3RGlowStreak": "H3R Glow: Anamorphic Streak",
    "H3RGlowLens": "H3R Glow: Ghosts / Veil / Vintage Lens",
}
