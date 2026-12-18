"""H3R upscale helpers: the detail split and the detail stabilizer, numpy / OpenCV / ffmpeg only, no model.

Detail split (the 261109 detail_split_core maths): shapes, colour and light from a lanczos
enlargement of the upscaler's own input, fine BRIGHTNESS detail from the upscale:
    out = clamp(lerp(T, (S - blur(S, sigma)) + blur(T, sigma), detail)),  T = lanczos(source), S = Rec.601 grey of the upscale,
    blur = Gaussian, kernel 6*int(sigma)+1, sigma 0 = auto = long side / 1920.
The lanczos is ffmpeg scale=flags=lanczos per colour channel on 16-bit grey (as the 261109 core), so it matches upscale_k6fs.py.

Detail stabilizer: keep each frame's coarse part, steady only the fine detail by
averaging it with its neighbours along the motion. Motion = OpenCV DIS optical flow (Apache 2.0, no model) on a guide (the clean
input, enlarged) or on the coarse part. A neighbour's pixel counts less where the forward-backward flow disagrees (occlusion,
fast motion) or where its warped coarse picture differs from this frame's (mouths, blinks, anything that really changes). A
per-frame gain keeps the amount of fine detail (averaging alone would soften it). Licences: numpy BSD, OpenCV Apache 2.0, ffmpeg
LGPL (called as a program). This file: MIT (from ComfyUI-H3R-Looks, there upscale_core.py).
"""
import shutil
import subprocess
import threading

import cv2
import numpy as np


# ------------------------------------------------------------------ ffmpeg
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return shutil.which("ffmpeg")


def lanczos_enlarge(frames_u16, W, H, ff=None):
    """frames_u16 (n, h, w, 3) uint16 -> generator of (H, W, 3) float32 0..1, ffmpeg lanczos per colour channel (gray16le).
    Without ffmpeg: OpenCV INTER_LANCZOS4 per frame (close, not identical)."""
    n, h, w, _ = frames_u16.shape
    ff = ff or ffmpeg_exe()
    if not ff:
        for i in range(n):
            yield cv2.resize(frames_u16[i].astype(np.float32) / 65535, (W, H), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
        return
    procs = [subprocess.Popen([ff, "-v", "error", "-threads", "1", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "gray16le",
                               "-s", f"{w}x{h}", "-i", "-", "-vf", f"scale={W}:{H}:flags=lanczos", "-f", "rawvideo",
                               "-pix_fmt", "gray16le", "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) for _ in range(3)]

    def feed(c):
        p = procs[c]
        try:
            for i in range(n):
                p.stdin.write(np.ascontiguousarray(frames_u16[i, :, :, c]).tobytes())
        finally:
            p.stdin.close()
    th = [threading.Thread(target=feed, args=(c,), daemon=True) for c in range(3)]
    for t in th:
        t.start()
    size = W * H * 2
    try:
        for _ in range(n):
            out = np.empty((H, W, 3), np.float32)
            for c, p in enumerate(procs):
                buf = bytearray(size)
                mv = memoryview(buf)
                got = 0
                while got < size:
                    k = p.stdout.readinto(mv[got:])
                    if not k:
                        break
                    got += k
                if got < size:
                    raise RuntimeError("ffmpeg lanczos stopped early")
                out[..., c] = np.frombuffer(buf, np.uint16).reshape(H, W).astype(np.float32) / 65535
            yield out
    finally:
        for p in procs:
            try:
                p.stdout.close()
            except Exception:  # noqa: BLE001
                pass
            p.wait()


def to_u16(x):
    return (np.clip(x, 0, 1) * 65535 + 0.5).astype(np.uint16)


# ------------------------------------------------------------------ detail split
def auto_sigma(w, h):
    return max(w, h) / 1920.0


def _blur(x, sigma):
    """torchvision GaussianBlur as Easy-Use calls it: kernel 6*int(sigma)+1, reflect padding (OpenCV BORDER_REFLECT_101)."""
    k = int(6 * int(sigma) + 1)
    if k < 3:
        return x.copy()
    return cv2.GaussianBlur(x, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def detail_split_frame(up, target, sigma, detail=1.0, brightness_only=True):
    """up, target: (H, W, 3) float32 0..1, same size. Returns (H, W, 3) float32."""
    t = np.clip(target, 0, 1).astype(np.float32)
    if brightness_only:
        g = (0.299 * up[..., 0] + 0.587 * up[..., 1] + 0.114 * up[..., 2]).astype(np.float32)
        s = np.repeat(np.clip(g, 0, 1)[..., None], 3, axis=2)
    else:
        s = up.astype(np.float32)
    new = (s - _blur(s, sigma)) + _blur(t, sigma)
    return np.clip(t + (new - t) * detail, 0, 1)


# ------------------------------------------------------------------ detail stabilizer
def _grey_small(img, width):
    h, w = img.shape[:2]
    s = width / float(w)
    g = cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (width, max(8, int(round(h * s)))), interpolation=cv2.INTER_AREA), s


def _flow(dis, a, b):
    return dis.calc(a, b, None)


def _warp(img, flow_full):
    """Backward warp: out(x) = img(x + flow(x))."""
    h, w = flow_full.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow_full[..., 0], gy + flow_full[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _up_flow(f, W, H, s):
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR) / s


def stabilize(frames, guide=None, radius=2, strength=1.0, detail_size=0.0, protect=1.0, keep_sharpness=True, flow_width=960,
              debug=False, progress=None):
    """frames: (n, H, W, 3) float32 0..1 (any array-like with frames[i]); guide: same length, any size, or None.
    Yields (H, W, 3) float32 per frame, and with debug=True a second item per frame: (H, W) trust 0..1 of the neighbours.
    radius = neighbours each side; strength 0 = off, 1 = full; detail_size = blur sigma that splits fine from coarse
    (0 = auto, long side / 960); protect = how strict the checks are (higher = more of the frame's own detail kept)."""
    n = len(frames)
    H, W = frames[0].shape[:2]
    sig = detail_size if detail_size > 0 else max(1.0, max(W, H) / 960.0)
    fb_thr = 1.5 / max(protect, 1e-3)               # px at flow resolution
    co_thr = 0.035 / max(protect, 1e-3)             # coarse difference (0..1 picture units)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    src = guide if guide is not None else None
    cache = {}

    def parts(i):
        if i not in cache:
            f = np.asarray(frames[i], dtype=np.float32)
            coarse = cv2.GaussianBlur(f, (0, 0), sig, borderType=cv2.BORDER_REFLECT_101)
            gimg = np.asarray(src[i], dtype=np.float32) if src is not None else coarse
            gs, s = _grey_small(gimg, flow_width)
            cache[i] = (f, coarse, f - coarse, gs, s)
            for k in [k for k in cache if k < i - radius]:
                del cache[k]
        return cache[i]

    for t in range(n):
        f, coarse, fine, g_t, s = parts(t)
        if strength <= 0 or radius <= 0 or n < 2:
            out = f
            trust_map = np.ones((H, W), np.float32)
        else:
            acc = fine.copy()
            wsum = np.ones((H, W, 1), np.float32)
            trust_acc = np.zeros((H, W), np.float32)
            k = 0
            for d in range(-radius, radius + 1):
                j = t + d
                if d == 0 or j < 0 or j >= n:
                    continue
                _, c_j, fine_j, g_j, _ = parts(j)
                ftj = _flow(dis, g_t, g_j)                  # t -> j
                fjt = _flow(dis, g_j, g_t)                  # j -> t
                back = _warp(fjt, ftj)                      # j->t flow sampled where t's pixels land in j
                fb = np.sqrt(((ftj + back) ** 2).sum(-1))
                F = _up_flow(ftj, W, H, s)
                fine_w = _warp(fine_j, F)
                c_w = _warp(c_j, F)
                cerr = np.abs(c_w - coarse).mean(-1)
                trust = np.exp(-(cv2.resize(fb, (W, H), interpolation=cv2.INTER_LINEAR) / fb_thr) ** 2) * np.exp(-(cerr / co_thr) ** 2)
                w = (np.exp(-0.5 * (d / max(radius, 1)) ** 2) * trust).astype(np.float32)[..., None]
                acc += fine_w * w
                wsum += w
                trust_acc += trust
                k += 1
            avg = acc / wsum
            if keep_sharpness:
                a, b = float(fine.std()), float(avg.std())
                if b > 1e-6:
                    avg = avg * float(np.clip(a / b, 1.0, 1.6))
            out = np.clip(coarse + fine + (avg - fine) * strength, 0, 1)
            trust_map = trust_acc / max(k, 1)
        if progress:
            progress(t + 1, n)
        yield (out.astype(np.float32), trust_map) if debug else out.astype(np.float32)


# ------------------------------------------------------------------ K6 windows (the upscale_k6fs.py plan)
def k6_windows(n, win=57, step=41):
    if n <= win:
        return [(0, n)]
    w, s = [], 0
    while s + win < n:
        w.append((s, win))
        s += step
    w.append((n - win, win))
    return w


def join_weight(t, i, wins):
    """The weight of window i for frame t: a ramp up from its start where it overlaps the window before, a ramp down to its end
    where the window after overlaps it (counted from 1), else flat. In an overlap of ov frames between two windows the new one
    gets (k+1)/(ov+1) and the old one the rest: the linear cross-fade."""
    s, l = wins[i]
    w = float("inf")
    if i > 0 and t < wins[i - 1][0] + wins[i - 1][1]:
        w = min(w, t - s + 1)
    if i + 1 < len(wins) and t >= wins[i + 1][0]:
        w = min(w, s + l - t)
    return w if w != float("inf") else 1e9


def join_frame(t, wins, frame):
    """Frame t of the joined clip: frame(i, k) is frame k of window i. One window: its frame as it is; more: weighted blend.
    Any window layout, frames counted exactly once (the last window may overlap the one before by more than one step)."""
    have = [(i, s, l) for i, (s, l) in enumerate(wins) if s <= t < s + l]
    if not have:
        raise RuntimeError(f"frame {t} is in no window")
    if len(have) == 1:
        i, s, _l = have[0]
        return frame(i, t - s)
    acc, wsum = None, 0.0
    for i, s, l in have:
        w = float(join_weight(t, i, wins))
        f = frame(i, t - s) * w
        acc = f if acc is None else acc + f
        wsum += w
    return acc / wsum


def crossfade_join(parts, wins, n_total):
    """parts: list of (l, H, W, 3) arrays (each window's frames), wins: [(start, length)]. Linear cross-fade over all shared
    frames, as upscale_k6fs.join. Returns a list of n_total frames (per frame over all windows, see join_frame)."""
    out = [join_frame(t, wins, lambda i, k: parts[i][k]) for t in range(n_total)]
    if len(out) != n_total:
        raise RuntimeError(f"joined {len(out)} frames, expected {n_total}")
    return out
