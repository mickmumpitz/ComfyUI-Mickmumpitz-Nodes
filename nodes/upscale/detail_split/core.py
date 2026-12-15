"""Detail split: the coarse layer (shapes, colour, light) from a plain Lanczos enlargement of the upscaler's input,
the fine layer (edges, pores, hair) from the upscaler.

    result = blur(Lanczos, sigma) + (upscaled - blur(upscaled, sigma))
    final  = Lanczos + detail * (result - Lanczos)

This is the same maths as the node chain of the detail-split workflow v02 (ImageScale lanczos, ImageDesaturate+,
two Easy-Use "Image Detail Transfer" in mode add, ImageBlur + ImageBlend), step by step and with the same blur
kernels, so with the same settings it gives the same pictures. It runs a few frames at a time, so a long 4K clip
never has to sit on the GPU whole.
"""
import math

import torch
from torchvision.transforms.functional import gaussian_blur

REFERENCE_SIDE = 1920.0  # auto sigma = longer side / 1920 (2 px at 4K)
_REC601 = (0.299, 0.587, 0.114)


def auto_sigma(width, height):
    """Mick's rule, sigma ~ output width / 1920 px, taken from the longer side so upright clips get the same sigma as
    the same clip turned sideways (2 px for 2160x3840 as for 3840x2160)."""
    return max(width, height) / REFERENCE_SIDE


def _kernel_size(sigma):
    """The Easy-Use node's kernel, 6 * int(sigma) + 1, so results match the workflow. That kernel is a single pixel
    (no blur at all) below sigma 1; there a kernel of 3 sigma each side is used instead."""
    if sigma >= 1.0:
        return 6 * int(sigma) + 1
    return 2 * max(1, math.ceil(3.0 * sigma)) + 1


def _blur(x, sigma):
    """Gaussian blur of (N, C, H, W), reflected borders: torchvision's, as in the Easy-Use node."""
    k = _kernel_size(sigma)
    return gaussian_blur(x, [k, k], [sigma, sigma])


def _comfy_blur(x, sigma):
    """ComfyUI's own ImageBlur as the workflow's SMOOTH step uses it: radius min(31, int(3 sigma)), and ComfyUI's
    kernel, whose sigma is measured on a -1..1 grid across the kernel (so it is close to a box blur)."""
    radius = max(1, min(31, int(3 * sigma)))
    size = 2 * radius + 1
    grid = torch.linspace(-1, 1, size, device=x.device)
    gx, gy = torch.meshgrid(grid, grid, indexing="ij")
    d = torch.sqrt(gx * gx + gy * gy)
    g = torch.exp(-(d * d) / (2.0 * sigma * sigma))
    kernel = (g / g.sum()).to(x.dtype).repeat(x.shape[1], 1, 1).unsqueeze(1)
    padded = torch.nn.functional.pad(x, (radius, radius, radius, radius), "reflect")
    out = torch.nn.functional.conv2d(padded, kernel, padding=size // 2, groups=x.shape[1])
    return out[:, :, radius:-radius, radius:-radius]


def _transfer(target, source, sigma, factor):
    """Easy-Use Image Detail Transfer, mode add: lerp(target, (source - blur(source)) + blur(target), factor)."""
    if factor == 0:
        return target.clamp(0.0, 1.0)
    new = (source - _blur(source, sigma)) + _blur(target, sigma)
    return torch.lerp(target, new, factor).clamp(0.0, 1.0)


def split(lanczos, upscaled, sigma, detail=1.0, brightness_only=1.0, mid_band=0.0, smooth=0.0):
    """One chunk. lanczos, upscaled: (N, 3, H, W) float 0..1 on one device. Returns (N, 3, H, W)."""
    if brightness_only:  # ImageDesaturate+, Rec.601: the detail then adds brightness only, colour stays Lanczos's
        r, g, b = _REC601
        y = (r * upscaled[:, 0] + g * upscaled[:, 1] + b * upscaled[:, 2]).unsqueeze(1).expand_as(upscaled)
        upscaled = ((1.0 - brightness_only) * upscaled + brightness_only * y).clamp(0.0, 1.0)
    base = lanczos
    if smooth:  # ImageBlur (4 x sigma) + ImageBlend normal: a smoothed coarse layer
        base = (lanczos * (1 - smooth) + _comfy_blur(lanczos, 4 * sigma) * smooth).clamp(0.0, 1.0)
    base = _transfer(base, upscaled, 2 * sigma, mid_band)  # mid band (sigma .. 2 sigma) from the upscaler too
    return _transfer(base, upscaled, sigma, detail)
