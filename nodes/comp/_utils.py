"""Shared bits of the comp nodes: size checks, tensor -> numpy, in-place gate, progress."""

import numpy as np
import torch

import comfy.model_management
import comfy.utils
from comfy.cli_args import args


def check_same(name, a_hw, b_hw, exact=True):
    """No silent resize / crop: the plate must have the result's size, a mask at least its aspect ratio."""
    (ah, aw), (bh, bw) = a_hw, b_hw
    if exact and (ah, aw) != (bh, bw):
        raise ValueError(f"{name} is {bw}x{bh} but the result is {aw}x{ah}. This node does not resize or crop - "
                         f"put Plate Align (output 'plate (1:1)') in front, or feed a {name} of the same size.")
    if not exact and abs(aw / ah - bw / bh) > 0.002 * (aw / ah):
        raise ValueError(f"{name} aspect {bw}x{bh} differs from the result {aw}x{ah} - it would be stretched. "
                         f"Feed a {name} with the same framing.")


def rgb(images):
    """IMAGE -> float32 numpy (N,H,W,3). No copy for float32 RGB on the CPU; alpha is dropped."""
    return images.cpu().numpy()[..., :3].astype(np.float32, copy=False)


def mask_np(mask):
    """MASK -> float32 numpy (K,H,W) or None."""
    if mask is None:
        return None
    m = mask.cpu().numpy().astype(np.float32, copy=False)
    return m[None] if m.ndim == 2 else m


def inplace_buffer(in_place, images, arr):
    """`arr` if the result may be written into the incoming tensor, else None.
    Only with --cache-none: otherwise the incoming tensor is a cached output that later runs reuse."""
    if in_place and args.cache_none and images.device.type == "cpu" and images.dtype == torch.float32 \
            and arr.flags.c_contiguous and arr.flags.writeable and np.shares_memory(arr, images.numpy()):
        return arr
    return None


INPLACE_TOOLTIP = ("Save RAM: write the result into the incoming images instead of a new clip (4K: ~100 MB per frame). "
                   "Only if NO other node uses the same images - it would get the result too (a switch or pass-through "
                   "node upstream hands on the same images). Works only when ComfyUI runs with --cache-none, otherwise "
                   "a copy is made.")


def inplace_info(in_place, buf):
    if not in_place:
        return ""
    return " · in place (no copy)" if buf is not None else " · in_place skipped (needs ComfyUI started with --cache-none and float32 RGB images) - made a copy"


def progress(total):
    """tick(i) after step i (0-based): checks for cancel and moves the progress bar."""
    pbar = comfy.utils.ProgressBar(total)

    def tick(i):
        comfy.model_management.throw_exception_if_processing_interrupted()
        pbar.update_absolute(i + 1, total)
    return tick
