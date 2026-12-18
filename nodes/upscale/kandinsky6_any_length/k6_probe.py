"""Memory probe for H3R Kandinsky 6 Upscale (any length). Off unless H3R_K6_PROBE=1; it only logs, it changes nothing.

Each line: "[H3R K6 probe] <stage> private=<GB> cuda_reserved=<GB>", where private is this process's private memory (Windows:
private bytes; elsewhere: resident memory) and cuda_reserved is torch.cuda.memory_reserved(). Stages: node start, per window
(window start, after encode, after the latent upscale, sampling start, steps 1 / 3 / last, after decode, window end), node end.
Purpose: to split the ~4 GB that appears once during window 1's first sampling steps."""
import contextlib
import logging
import os

import torch


def enabled():
    return os.environ.get("H3R_K6_PROBE", "").strip().lower() in ("1", "on", "true", "yes")


def _private_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(float(getattr(mi, "private", 0) or mi.rss) / 2 ** 30, 2)
    except Exception:  # noqa: BLE001
        return None


def _cuda_gb():
    try:
        return round(torch.cuda.memory_reserved() / 2 ** 30, 2) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


LINES = []          # the probe's lines of this process (tests read them)


def mark(stage):
    """Log one probe line (only when enabled)."""
    if not enabled():
        return None
    line = f"[H3R K6 probe] {stage} private={_private_gb()} cuda_reserved={_cuda_gb()}"
    LINES.append(line)
    logging.info(line)
    return line


def _wrap(fn, before, after):
    def w(*a, **k):
        if before:
            mark(before)
        r = fn(*a, **k)
        if after:
            mark(after)
        return r
    w.__h3r_probe__ = True
    return w


@contextlib.contextmanager
def probing(ns, window_label):
    """While on: wrap the installed node's run stages and its sampler's progress with probe lines; everything is put back
    afterwards, also after an error. ns = k6_decode_split.check()'s namespace (module + run class), or None (no stage lines)."""
    if not enabled() or not ns:
        yield
        return
    run, mod = ns["run"], ns["module"]
    saved = []
    for name, before, after in (("encode_video", None, "after encode"), ("upscale_tiles", None, "after latent upscale"),
                                ("decode", "before decode", "after decode")):
        if name in run.__dict__:
            saved.append((run, name, run.__dict__[name]))
            setattr(run, name, _wrap(run.__dict__[name], before and f"{window_label} {before}", f"{window_label} {after}"))
    smod = getattr(mod, "sampling", None)
    if smod is not None and hasattr(smod, "sample"):
        orig = smod.sample

        def sample(model_patcher, start, batch, num_steps, progress=None, memory_required=0):
            mark(f"{window_label} sampling start")
            n = [0]

            def prog(*a, **k):
                n[0] += 1
                if n[0] in (1, 3) or n[0] == int(num_steps):
                    mark(f"{window_label} step {n[0]}/{int(num_steps)}")
                return progress(*a, **k) if progress else None
            return orig(model_patcher, start, batch, num_steps, prog, memory_required)
        saved.append((smod, "sample", orig))
        smod.sample = sample
    try:
        yield
    finally:
        for obj, name, val in reversed(saved):
            setattr(obj, name, val)
