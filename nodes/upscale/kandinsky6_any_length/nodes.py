"""Upscale nodes for the H3R-UPSCALE-K6 workflow. MIT. Imported from the stand-alone ComfyUI-H3R-Looks pack: node IDs (H3R...),
input names, defaults and outputs are unchanged, so saved workflows keep loading; only the category moved to Mickmumpitz/Upscale.

H3R Kandinsky 6 Upscale (any length): runs the installed Kandinsky 6 VSR node (kandinsky6-vsr, Apache 2.0) on 57-frame windows that
    share 16 frames, cross-faded, so a clip of any length goes through the model's 121-frame budget (the upscale_k6fs.py plan).
    The node calls the installed pack. When that pack has no low-memory decode (registry 0.1.2), k6_decode_split gives its
    decode time segments and vertical strips for the run (code ported from upstream b15e2aa, MIT and Apache 2.0, see NOTICE).
H3R Detail Split: shapes, colour and light from a lanczos enlargement of the clip, fine brightness detail from the upscale (U-C1).
H3R Detail Stabilizer: steadies flickering fine detail along the motion (OpenCV optical flow, no model).
"""
import contextlib
import logging
import inspect

import numpy as np
import torch

from . import core as U
from . import k6_decode_split as KD
from . import k6_probe as KP

CAT = "Mickmumpitz/Upscale"


def _pbar(n):
    try:
        import comfy.utils
        return comfy.utils.ProgressBar(n)
    except Exception:  # noqa: BLE001
        return None


def _compact(frames):
    """A window's frames for keeping until the join: uint8 when they are exact 8-bit values (the Kandinsky 6 node returns
    uint8 / 255), else float32. 4x less memory, and _frame() gives back the same float32 numbers."""
    x = frames.detach().cpu()
    q8 = torch.empty(x.shape, dtype=torch.uint8)
    for i in range(x.shape[0]):                       # frame by frame: no whole-window temporaries
        s = x[i].float() * 255.0
        q = s.round()
        if (s - q).abs().max().item() >= 1e-3:
            return x.float()
        q8[i] = q.clamp(0, 255).to(torch.uint8)
    return q8


def _frame(p, k):
    f = p[k]
    return (f.float().div(255.0) if f.dtype == torch.uint8 else f.float()).numpy()


def _join_stream(parts, wins, n, original=None, detail=1.0, sigma=0.0, brightness_only=True, out=None, free=True):
    """U.crossfade_join written straight into one output tensor, each window freed once used, the detail split (when an
    original is given) done per frame on the way: one full-length float32 copy instead of three. Same numbers."""
    H, W = parts[0].shape[1:3]
    if out is None:
        out = torch.empty((n, H, W, 3), dtype=torch.float32)
    enl = None
    if original is not None:
        sg = sigma if sigma > 0 else U.auto_sigma(W, H)
        same = tuple(original.shape[1:3]) == (H, W)
        enl = None if same else U.lanczos_enlarge(U.to_u16(original.cpu().numpy()), W, H)
    idx = 0

    def emit(f):
        nonlocal idx
        if original is not None:
            T = original[idx].cpu().numpy().astype(np.float32) if enl is None else next(enl)
            f = U.detail_split_frame(f.astype(np.float32), T, sg, detail, brightness_only)
        out[idx] = torch.from_numpy(np.ascontiguousarray(f))
        idx += 1
    # (A 100-frame clip, windows (0,57) (41,57) (43,57): the last window overlapped the one before by 55 frames
    # and the old join emitted 114 frames into a 100-frame tensor): each output frame is blended over every window that holds
    # it, weighted by its distance to that window's edge (U.join_weight). Any n gives exactly n frames; with the usual 16-frame
    # overlaps the weights are those of the linear cross-fade.
    for t in range(n):
        f = U.join_frame(t, wins, lambda i, k: _frame(parts[i], k))
        emit(f)
        if free:
            for i, (s, l) in enumerate(wins):
                if s + l == t + 1:
                    parts[i] = None                      # this window is used up
    if enl is not None:
        enl.close()
    if idx != n:
        raise RuntimeError(f"joined {idx} frames, expected {n}")
    return out


def _sole_reader(prompt, unique_id, field):
    """True when this node's `field` comes from an output that no other node of the prompt reads."""
    try:
        me = prompt[str(unique_id)]["inputs"][field]
        if not (isinstance(me, list) and len(me) == 2):
            return False
        readers = sum(1 for node in prompt.values() for v in (node.get("inputs") or {}).values()
                      if isinstance(v, list) and len(v) == 2 and str(v[0]) == str(me[0]) and v[1] == me[1])
        return readers == 1
    except (KeyError, TypeError, AttributeError):
        return False


def _published(name):
    """A node class from ComfyUI-Mickmumpitz-Nodes when that pack is loaded, else None."""
    try:
        import nodes as comfy_nodes
    except ImportError:
        return None
    return comfy_nodes.NODE_CLASS_MAPPINGS.get(name)


def _k6_params(k6):
    """The inputs the upscale node's upscale() takes; a subclass that forwards **kwargs (the published 1.0 node) is read
    through to the class that names them."""
    for c in getattr(k6, "__mro__", (k6,)):
        f = c.__dict__.get("upscale") if hasattr(c, "__dict__") else None
        if f is None:
            continue
        ps = inspect.signature(f).parameters
        if not any(x.kind == inspect.Parameter.VAR_KEYWORD for x in ps.values()):
            return set(ps)
    return set(inspect.signature(k6.upscale).parameters)


K6_ENGINES = ("MickmumpitzKandinsky6VSR10Upscale", "MickmumpitzKandinsky6VSRUpscale", "Kandinsky6VSRUpscale")


def _k6_engine(sr_vae=None):
    """The Kandinsky 6 upscale node to run in each window: the one from the node pack that loaded sr_vae (the published
    ComfyUI-Mickmumpitz-Nodes 1.7.2 1.0 node, or the registry kandinsky6-sr node of older saved workflows), else the first there."""
    import nodes as comfy_nodes
    have = [(k, comfy_nodes.NODE_CLASS_MAPPINGS[k]) for k in K6_ENGINES if k in comfy_nodes.NODE_CLASS_MAPPINGS]
    if not have:
        raise RuntimeError("No Kandinsky 6 upscale node in this ComfyUI: the Kandinsky 6 VSR nodes of the Mickmumpitz Nodes did not "
                           "load (the ComfyUI start log says why, usually a missing Python package from requirements.txt).")
    mod = str(getattr(type(sr_vae), "__module__", "") or "").lower() if sr_vae is not None else ""
    if mod:
        pub = "mickmumpitz" in mod
        for _k, cls in have:
            if ("mickmumpitz" in str(getattr(cls, "__module__", "")).lower()) == pub:
                return cls
    return have[0][1]


class H3RKandinsky6AnyLength:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sr_model": ("MODEL", {"tooltip": "Kandinsky 6 VSR model (Load Diffusion Model: the transformer file)"}),
            "sr_vae": ("K6_SR_VAE",),
            "latent_upscaler": ("K6_LATENT_UPSCALER",),
            "images": ("IMAGE",),
            "seed": ("INT", {"default": 42, "min": 0, "max": 2 ** 31 - 1}),
            "steps": ("INT", {"default": 5, "min": 2, "max": 100}),
            "scale": (["2x", "2.25x", "4x"], {"default": "2x"}),
            "overlap": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 0.95, "step": 0.01}),
            "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0}),
            "window_frames": ("INT", {"default": 57, "min": 17, "max": 121, "step": 4,
                                      "tooltip": "frames per Kandinsky run (4k+1); windows share 16 frames and are cross-faded"}),
            "low_memory_decode": ("BOOLEAN", {"default": True,
                                              "tooltip": "decode in pieces (8 frames, 4 strips): with the node's own setting when it "
                                                         "has one, else this pack gives the registry node (0.1.2) the same pieces. If "
                                                         "neither works, the log says so and the decode runs in one piece"}),
        }, "optional": dict(cls.OPTIONAL_DETAIL)}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CAT
    OPTIONAL_DETAIL = {
        "detail_original": ("IMAGE", {"tooltip": "connect the clip that went into the upscaler to do the detail split here, frame by "
                                                 "frame (the same result as H3R Detail Split, with much less memory)"}),
        "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                             "tooltip": "detail split: 1.0 = all the upscale's fine detail; lower = less flicker"}),
        "sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "detail split: 0 = automatic"}),
        "brightness_only": ("BOOLEAN", {"default": True, "tooltip": "detail split: colour stays the original's"}),
    }
    DESCRIPTION = "Kandinsky 6 video upscale for clips of any length: 57-frame windows, cross-faded where they overlap."

    def run(self, sr_model, sr_vae, latent_upscaler, images, seed, steps, scale, overlap, frame_rate, window_frames, low_memory_decode,
            detail_original=None, detail=1.0, sigma=0.0, brightness_only=True):
        k6 = _k6_engine(sr_vae)
        accepted = _k6_params(k6)
        extra = {}
        split = contextlib.nullcontext()
        if low_memory_decode:
            extra = {k: v for k, v in zip(("decode_segment_frames", "decode_spatial_splits", "decode_spatial_overlap"), KD.SETTINGS)
                     if k in accepted}
            if len(extra) < 3:          # the registry node 0.1.2 has no such inputs: give its decode the pieces for this run
                extra = {}
                ns, why = KD.check(k6, sr_vae)
                if ns:
                    split = KD.applied(ns)
                    logging.info("[H3R Kandinsky 6] low-memory decode applied to the Kandinsky 6 node pack %s", ns["version"])
                else:
                    logging.warning("[H3R Kandinsky 6] low_memory_decode is on, but it cannot be applied (%s): each %d-frame "
                                    "piece is decoded in one go and can use a lot of memory.", why, int(window_frames))
        n = images.shape[0]
        win = int(window_frames)
        wins = U.k6_windows(n, win, win - 16)
        parts = []
        bar = _pbar(len(wins))
        if detail_original is not None and detail_original.shape[0] != n:
            raise ValueError(f"the clip has {n} frames, detail_original {detail_original.shape[0]}: they must match frame by frame")
        with split:
            probe_ns = (KD.check(k6, None)[0] if KP.enabled() else None)
            KP.mark("node start")
            parts = self._windows(k6, sr_model, sr_vae, latent_upscaler, images, wins, win, seed, steps, scale, overlap,
                                  frame_rate, extra, bar, probe_ns)
            KP.mark("windows done")
        if detail_original is not None:
            return (_join_stream(parts, wins, n, detail_original, detail, sigma, brightness_only),)
        out = _join_stream(parts, wins, n, free=False)
        if all(p.dtype == torch.uint8 for p in parts):
            out._h3r_src = (parts, wins)     # the exact 8-bit windows (a quarter of a copy): H3R Detail Split can work in place
        return (out,)

    @staticmethod
    def _windows(k6, sr_model, sr_vae, latent_upscaler, images, wins, win, seed, steps, scale, overlap, frame_rate, extra, bar,
                 probe_ns=None):
        parts = []
        for s, l in wins:
            x = images[s:s + l]
            if l < win:                                   # a short clip: pad with its last frame, cut back after
                x = torch.cat([x, x[-1:].repeat(win - l, 1, 1, 1)], 0)
            tag = f"window {len(parts) + 1}/{len(wins)}"
            KP.mark(f"{tag} start")
            with KP.probing(probe_ns, tag):
                # by name when the node names tiles_batch_size (the published 1.0 node takes upscale(sr_model, **kwargs)),
                # else the first six by position as before
                rest = dict(scale=scale, overlap=overlap, frame_rate=frame_rate, target_resolution="none",
                            latent_upscaler=latent_upscaler, use_nabla=False, **extra)
                if "tiles_batch_size" in _k6_params(k6):
                    out = k6().upscale(sr_model=sr_model, sr_vae=sr_vae, images=x, seed=seed, steps=steps, tiles_batch_size=1,
                                       **rest)[0]
                else:
                    out = k6().upscale(sr_model, sr_vae, x, seed, steps, 1, **rest)[0]
            if out.shape[0] < l:
                raise RuntimeError(f"Kandinsky gave {out.shape[0]} frames for a {l}-frame window")
            parts.append(_compact(out[:l]))            # kept as 8-bit when the node's frames are 8-bit (lossless)
            # without this, the window's float32 output (57 frames at 2688x1536 = 2.8 GB) stayed alive
            # until the NEXT window's upscale returned, a flat +2.8 GB on the peak from window 2 on
            del out, x
            KP.mark(f"{tag} end")
            if bar:
                bar.update(1)
        return parts


class H3RDetailSplit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "upscaled": ("IMAGE", {"tooltip": "the upscaler's result"}),
            "original": ("IMAGE", {"tooltip": "the clip that went into the upscaler; enlarged here with lanczos"}),
            "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                 "tooltip": "how much fine detail comes from the upscale: 1.0 = all of it (the most texture); lower = less flicker (0.7 a little calmer, 0.5 for camera footage)"}),
            "sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                "tooltip": "what counts as fine detail; 0 = automatic (long side / 1920)"}),
            "brightness_only": ("BOOLEAN", {"default": True, "tooltip": "colour stays the original's (on = the tested setting)"}),
        }, "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = CAT
    DESCRIPTION = "Keeps the original's shapes, colour and light and takes only the fine detail from the upscale."

    def run(self, upscaled, original, detail, sigma, brightness_only, prompt=None, unique_id=None):
        B, H, W, _ = upscaled.shape
        if original.shape[0] != B:
            raise ValueError(f"the upscale has {B} frames, the original {original.shape[0]}: they must match frame by frame")
        src = getattr(upscaled, "_h3r_src", None)
        if src is not None and _sole_reader(prompt, unique_id, "upscaled"):
            # Straight from H3R Kandinsky 6 Upscale and nothing else reads that output: rebuild each frame exactly from its
            # 8-bit windows and write the split into the same tensor, so no second full-length copy. Run again with other
            # settings, it starts from the windows again.
            parts, wins = src
            _join_stream(parts, wins, B, original, detail, sigma, brightness_only, out=upscaled, free=False)
            return (upscaled,)
        sg = sigma if sigma > 0 else U.auto_sigma(W, H)
        same = tuple(original.shape[1:3]) == (H, W)
        enl = None if same else U.lanczos_enlarge(U.to_u16(original.cpu().numpy()), W, H)
        out = torch.empty((B, H, W, 3), dtype=torch.float32)
        bar = _pbar(B)
        for i in range(B):
            T = original[i].cpu().numpy().astype(np.float32) if same else next(enl)
            out[i] = torch.from_numpy(U.detail_split_frame(upscaled[i].cpu().numpy().astype(np.float32), T, sg, detail, brightness_only))
            if bar:
                bar.update(1)
        return (out,)


class H3RDetailStabilizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "0 = off, 1 = full"}),
            "radius": ("INT", {"default": 2, "min": 1, "max": 4, "tooltip": "neighbour frames on each side"}),
            "detail_size": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                      "tooltip": "what counts as fine detail (blur size); 0 = automatic"}),
            "protection": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05,
                                     "tooltip": "higher keeps more of each frame's own detail where motion or the picture changes"}),
            "keep_sharpness": ("BOOLEAN", {"default": True}),
        }, "optional": {
            "guide": ("IMAGE", {"tooltip": "the clean clip the upscale started from (motion is measured on it)"}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("images", "trust")
    FUNCTION = "run"
    CATEGORY = CAT
    DESCRIPTION = "Steadies flickering fine detail (hair, leaves, skin texture) by averaging it with neighbour frames along the motion."

    def run(self, images, strength, radius, detail_size, protection, keep_sharpness, guide=None):
        # with ComfyUI-Mickmumpitz-Nodes 1.7.2 this runs Mickmumpitz Detail Stabilizer at its own defaults (only strength
        # is taken from here); its protection_map comes out as trust, so saved workflows still connect. Without it: as before
        pub = _published("MickmumpitzDetailStabilizer")
        if pub is not None:
            req = (pub.INPUT_TYPES().get("required") or {})
            kw = {k: v[1]["default"] for k, v in req.items() if len(v) > 1 and isinstance(v[1], dict) and "default" in v[1]}
            kw["images"] = images
            if "strength" in req:
                kw["strength"] = strength
            if guide is not None:
                kw["guide"] = guide
            out = getattr(pub(), pub.FUNCTION)(**kw)
            return (out[0], out[1] if len(out) > 1 else out[0])
        n = images.shape[0]
        if guide is not None and guide.shape[0] != n:
            raise ValueError(f"guide has {guide.shape[0]} frames, the images {n}")
        fr = [images[i].cpu().numpy() for i in range(n)]
        gd = [guide[i].cpu().numpy() for i in range(n)] if guide is not None else None
        bar = _pbar(n)
        out = torch.empty_like(images, dtype=torch.float32, device="cpu")
        th, tw = max(8, images.shape[1] // 4), max(8, images.shape[2] // 4)       # quarter size: a preview, not another full clip
        trust = torch.empty((n, th, tw, 3), dtype=torch.float32)
        for i, (o, tm) in enumerate(U.stabilize(fr, gd, radius, strength, detail_size, protection, keep_sharpness, debug=True,
                                                progress=(lambda a, b: bar.update(1)) if bar else None)):
            out[i] = torch.from_numpy(o)
            small = U.cv2.resize(tm, (tw, th), interpolation=U.cv2.INTER_AREA)
            trust[i] = torch.from_numpy(np.repeat(small[..., None], 3, axis=2))
        return (out, trust)


# H3RDetailSplit and H3RDetailStabilizer are kept for workflows and agents made for the stand-alone pack. New workflows: use
# MickmumpitzDetailSplit and MickmumpitzDetailStabilizer (H3RDetailStabilizer runs MickmumpitzDetailStabilizer when it is loaded).
NODE_CLASS_MAPPINGS = {"H3RKandinsky6AnyLength": H3RKandinsky6AnyLength, "H3RDetailSplit": H3RDetailSplit,
                       "H3RDetailStabilizer": H3RDetailStabilizer}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RKandinsky6AnyLength": "H3R Kandinsky 6 Upscale (any length)", "H3RDetailSplit": "H3R Detail Split",
                              "H3RDetailStabilizer": "H3R Detail Stabilizer"}
