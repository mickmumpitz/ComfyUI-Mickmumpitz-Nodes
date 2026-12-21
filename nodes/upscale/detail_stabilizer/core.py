"""Detail Stabilizer core: steadies flickering fine detail of a video, keeps the big shapes untouched.

How it works, per frame:
  1. split the frame into coarse (a blur) and fine detail (frame minus blur)
  2. measure the motion to each neighbouring frame (OpenCV DIS optical flow, Apache-2.0, no model file),
     on the guide video if one is given, else on the coarse part of the frames themselves
  3. warp the neighbours' fine detail onto this frame
  4. average it: closer frames count more, untrustworthy pixels count less (forward-backward flow check and a
     coarse-picture match check); where nothing can be trusted the frame keeps its own detail
  5. bring the averaged detail back to the original local contrast (averaging makes it softer)
  6. add it back on the untouched coarse part

Only torch + opencv + numpy are needed. Frames are processed one at a time on the GPU, so long 4K clips fit.
"""
import math
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DEFAULTS = dict(
    radius=4,             # neighbours on each side
    strength=1.0,         # 0 = off, 1 = full
    detail_size=3.0,      # blur radius (sigma, in pixels at 1440p) that separates coarse from fine
    protection=1.0,       # higher = falls back to the frame's own detail sooner
    keep_sharpness=1.0,   # 0 = plain average (softer), 1 = restore the original local contrast
    flow_height=720,      # motion is measured at this picture size (see scale_by)
)
# scale_by: which side of the picture detail_size and flow_height refer to.
#   "short_side" (used by the ComfyUI node and stabilize_video.py since 2026-12-07): the shorter side, so an upright
#                clip (2160x3840) is treated exactly like the same clip lying down (3840x2160).
#   "height"     (the default of stabilize(), the behaviour before 2026-12-07): the picture height. Kept as the
#                default so older scripts that call core.stabilize directly (03_TOOLS/stabilizer_v01) give the same
#                pictures as before. For landscape clips both are identical.

_LUMA = (0.299, 0.587, 0.114)


def _kernel(sigma, device, dtype):
    r = max(1, int(math.ceil(sigma * 3)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum()


def blur(x, sigma):
    """Separable gaussian blur, x = [B,C,H,W]."""
    if sigma <= 0:
        return x
    k = _kernel(sigma, x.device, x.dtype)
    r = k.numel() // 2
    c = x.shape[1]
    mode = "reflect" if r < min(x.shape[-2:]) else "replicate"
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode=mode), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode=mode), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x


def luma(x):
    return x[:, 0:1] * _LUMA[0] + x[:, 1:2] * _LUMA[1] + x[:, 2:3] * _LUMA[2]


class _Grid:
    """Cached pixel grids for warping."""

    def __init__(self):
        self.cache = {}

    def get(self, h, w, device, dtype):
        key = (h, w, str(device), dtype)
        if key not in self.cache:
            gy, gx = torch.meshgrid(torch.arange(h, device=device, dtype=dtype),
                                    torch.arange(w, device=device, dtype=dtype), indexing="ij")
            self.cache[key] = torch.stack((gx, gy), 0).unsqueeze(0)
        return self.cache[key]


_grid = _Grid()


def warp(x, flow, mode="bilinear"):
    """Sample x at (pixel + flow). x = [B,C,H,W], flow = [B,2,H,W] in pixels."""
    h, w = x.shape[-2:]
    g = _grid.get(h, w, x.device, x.dtype) + flow
    gx = 2 * g[:, 0] / (w - 1) - 1
    gy = 2 * g[:, 1] / (h - 1) - 1
    return F.grid_sample(x, torch.stack((gx, gy), -1), mode=mode, padding_mode="border", align_corners=True)


def _restore_crispness(orig, avg, sigma, H, amount, passes=2):
    """Averaging softens detail, the finest most. Bring each size band of `avg` (from the finest to the largest)
    back to the local strength the same band has in `orig`. Two passes, because one pass falls a little short."""
    se = max(2.0, sigma * 2.5)
    cuts = [c for c in (0.45 * H / 1440.0, 0.9 * H / 1440.0, 1.8 * H / 1440.0) if c < sigma * 0.8]
    for _ in range(passes):
        rest_o, rest_a, out = orig, avg, 0
        for c in cuts + [None]:
            if c is None:
                band_o, band_a = rest_o, rest_a
            else:
                low_o, low_a = blur(rest_o, c), blur(rest_a, c)
                band_o, band_a, rest_o, rest_a = rest_o - low_o, rest_a - low_a, low_o, low_a
            e0 = blur(luma(band_o) ** 2, se).clamp_min(0).sqrt()
            e1 = blur(luma(band_a) ** 2, se).clamp_min(0).sqrt()
            gain = ((e0 + 1e-4) / (e1 + 1e-4)).clamp(1.0, 4.0)
            out = out + band_a * (1 + (gain - 1) * amount)
        avg = out
    return avg


class _Flow:
    """OpenCV DIS optical flow, one instance per worker thread."""

    def __init__(self):
        self.local = threading.local()

    def calc(self, a, b):
        dis = getattr(self.local, "dis", None)
        if dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            dis.setFinestScale(1)
            self.local.dis = dis
        return dis.calc(a, b, None)


@torch.no_grad()
def stabilize(get_frame, n, put_frame, get_guide=None, radius=4, strength=1.0, detail_size=3.0, protection=1.0,
              keep_sharpness=1.0, flow_height=720, device=None, put_debug=None, progress=None, workers=8,
              scale_by="height"):
    """Stabilize n frames.

    get_frame(i)  -> float tensor [H,W,3] in 0..1 (any device)
    put_frame(i, t) receives the result, float tensor [H,W,3] in 0..1 on `device`
    get_guide(i)  -> optional guide frame [h,w,3] in 0..1, any size (a clean, flicker-free version of the clip)
    put_debug(i, t) optional, receives [H,W] in 0..1: white = protected (frame kept its own detail)
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    radius = int(max(0, radius))
    if n == 0:
        return

    def load(i):
        return get_frame(i).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

    first = load(0)
    H, W = first.shape[-2:]
    if scale_by not in ("height", "short_side"):
        raise ValueError(f"scale_by must be 'height' or 'short_side', not {scale_by!r}")
    S = min(H, W) if scale_by == "short_side" else H          # the side the settings refer to
    sigma = float(detail_size) * S / 1440.0
    fscale = min(1.0, max(64, flow_height) / S)
    fh = int(round(H * fscale))
    fw = int(round(W * fscale / 2) * 2)
    fscale = fh / H
    fs = min(fh, fw) if scale_by == "short_side" else fh     # flow picture size the thresholds refer to

    if radius == 0 or strength <= 0 or n == 1:
        for i in range(n):
            put_frame(i, (first if i == 0 else load(i))[0].permute(1, 2, 0))
            if put_debug is not None:
                put_debug(i, torch.ones(H, W, device=device))
            if progress:
                progress(i + 1, n)
        return

    # ---- pass 1: small flicker-free pictures to measure motion on -------------------------------------------
    small_u8, small_f = [], []
    for i in range(n):
        if get_guide is not None:
            g = get_guide(i).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            g = luma(g)
            if g.shape[-2] > fh * 1.5:
                g = blur(g, 0.5 * g.shape[-2] / fh)
            s = F.interpolate(g, size=(fh, fw), mode="bilinear", align_corners=False, antialias=False)
        else:
            x = first if i == 0 else load(i)
            s = F.interpolate(blur(luma(x), sigma), size=(fh, fw), mode="bilinear", align_corners=False)
        s = s.clamp(0, 1)
        small_f.append(s.half() if device.type == "cuda" else s)
        small_u8.append((s[0, 0] * 255.0 + 0.5).to(torch.uint8).cpu().numpy())
    del first

    flow_engine = _Flow()
    pool = ThreadPoolExecutor(max_workers=max(1, int(workers)))
    futures = {}

    def want(a, b):
        if (a, b) not in futures:
            futures[(a, b)] = pool.submit(flow_engine.calc, small_u8[a], small_u8[b])

    def schedule(t):
        for s in range(max(0, t - radius), min(n, t + radius + 1)):
            if s != t:
                want(t, s)
                want(s, t)

    def flow(a, b):
        f = futures[(a, b)]
        if not isinstance(f, torch.Tensor):
            f = torch.from_numpy(f.result()).to(device).permute(2, 0, 1).unsqueeze(0)
            futures[(a, b)] = f
        return f

    # thresholds: flow disagreement (pixels at flow size) and coarse mismatch (0..1 brightness)
    p = max(1e-3, float(protection))
    tau_fb = 1.0 * (fs / 720.0) / p
    tau_ph = 0.045 / p
    t_sigma = max(0.5, radius / 1.5)

    fine_cache = {}

    def fine_of(i, frame=None):
        if i not in fine_cache:
            x = load(i) if frame is None else frame
            fine_cache[i] = (x - blur(x, sigma))
        return fine_cache[i]

    try:
        for t in range(n):
            for k in range(t, min(n, t + 3)):
                schedule(k)
            x = load(t)
            f_t = fine_of(t, x)
            i_t = small_f[t].float()
            nbrs = [s for s in range(max(0, t - radius), min(n, t + radius + 1)) if s != t]

            f_ts = torch.cat([flow(t, s) for s in nbrs], 0)
            f_st = torch.cat([flow(s, t) for s in nbrs], 0)
            i_s = torch.cat([small_f[s].float() for s in nbrs], 0)
            fb = (f_ts + warp(f_st, f_ts)).norm(dim=1, keepdim=True)
            ph = (i_t - warp(i_s, f_ts)).abs()
            conf = torch.exp(-(fb / tau_fb) ** 2) * torch.exp(-(ph / tau_ph) ** 2)
            conf = -F.max_pool2d(-conf, 5, stride=1, padding=2)        # shrink trusted areas a little
            conf = blur(conf, 1.5)
            conf_full = F.interpolate(conf, size=(H, W), mode="bilinear", align_corners=False)
            flow_full = F.interpolate(f_ts, size=(H, W), mode="bilinear", align_corners=False) / fscale

            tw = torch.tensor([math.exp(-((s - t) ** 2) / (2 * t_sigma ** 2)) for s in nbrs],
                              device=device).view(-1, 1, 1, 1)
            w = conf_full * tw
            acc = f_t.clone()
            wsum = torch.ones(1, 1, H, W, device=device)
            for j, s in enumerate(nbrs):                                # one at a time keeps memory low at 4K
                acc += w[j:j + 1] * warp(fine_of(s), flow_full[j:j + 1], mode="bicubic")
                wsum += w[j:j + 1]
            avg = acc / wsum

            if keep_sharpness > 0:
                avg = _restore_crispness(f_t, avg, sigma, S, float(keep_sharpness))

            out = (x + float(strength) * (avg - f_t)).clamp(0, 1)
            put_frame(t, out[0].permute(1, 2, 0))
            if put_debug is not None:
                trust = (w.sum(0, keepdim=True) / tw.sum()).clamp(0, 1)
                put_debug(t, (1 - trust)[0, 0])

            for k in [k for k in fine_cache if k < t + 1 - radius]:
                del fine_cache[k]
            for k in [k for k in futures if max(k) < t]:
                del futures[k]
            if progress:
                progress(t + 1, n)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
