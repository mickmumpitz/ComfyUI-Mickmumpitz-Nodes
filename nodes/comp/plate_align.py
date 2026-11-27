"""Plate Align (video).

Pulls an AI render back onto the timing and the geometry of its plate and puts it 1:1 onto the full-resolution
plate. A video model re-draws every frame and drifts a little: the picture runs a frame or two ahead of or
behind the plate, gets squashed or stretched by up to about 1 % and shifts by a few pixels.

Two steps:
1. TIMING. The plate is compared with render frames i-K..i+K on a grade-robust structure feature; a smooth
   sub-frame offset path is found (frames without motion take their neighbours' value, render time always runs
   forward) and the render is re-timed onto the plate: "smooth" = optical-flow in-betweens (no stutter),
   "whole frames" = only repeat / skip whole frames, "off". Offsets under about 0.2 frames are left alone.
2. GEOMETRY. Model "affine" (default): one robust affine fit per frame (shift, scale x/y, rotation, shear) on
   the trusted flow vectors, averaged over time and applied with ONE warp, so nothing is bent locally. The drift
   is almost completely linear, mostly a vertical squash plus a small shift. "affine + soft local" adds only a
   very smooth residual (local_strength).

Which flow vectors are trusted: flow plate->render and render->plate must agree (forward-backward check), the
pixel needs enough local contrast (flat sky / walls are interpolated), and pixels that differ clearly from the
plate after a global gain / offset match are left out, also without a mask input (grown by exclude_grow).

'fit' = how the plate was brought to the work size, so the way back is exact:
  - "pad" (default): KJ Image Resize v2 with keep_proportion pad / pad_edge (divisible_by 0). The plate is scaled
    uniformly and the missing rows / columns are padded; nothing of the plate is cut, so with output
    "plate (1:1)" every plate pixel gets its rendered pixel back. The padded border is never measured. Give
    work_width / work_height (the Resolution Picker size) when the images are an upscale, so odd paddings scale
    exactly.
  - "crop": ComfyUI ImageScale crop=center (same integer crop as comfy.utils.common_upscale, then resize). The
    strips the render never saw are filled with the plate or black ('outside').
Output 'mask' = the optional input mask carried to the same size / framing as 'images'.

Limits: areas without structure and the changed area itself are only interpolated; a person who moves
differently in the render is not "geometry" and is not fixed; shots whose whole set was replaced have nothing
to measure, the node then passes the render through (see 'min_coverage').

Memory: nothing of full size is kept besides the output clip (with 'plate (1:1)' each frame is put onto the
plate as soon as it is aligned). error_map comes out small (640 px wide: before | after).
"""
import cv2
import numpy as np
import torch

from ._utils import mask_np, progress, rgb

_PRESETS = {"ultrafast": getattr(cv2, "DISOPTICAL_FLOW_PRESET_ULTRAFAST", 0),
            "fast": getattr(cv2, "DISOPTICAL_FLOW_PRESET_FAST", 1),
            "medium": getattr(cv2, "DISOPTICAL_FLOW_PRESET_MEDIUM", 2)}


def _comfy_crop(pw, ph, rw, rh):
    """Exactly what ComfyUI ImageScale crop=center keeps of a (pw, ph) image for a (rw, rh) target:
    (x, y, w, h) in integer plate pixels (comfy.utils.common_upscale)."""
    oa, na = pw / ph, rw / rh
    x = y = 0
    if oa > na:
        x = round((pw - pw * (na / oa)) / 2)
    elif oa < na:
        y = round((ph - ph * (oa / na)) / 2)
    return x, y, pw - 2 * x, ph - 2 * y


def fit_cover(img, w, h, interp=cv2.INTER_AREA):
    """Center crop + resize exactly like ComfyUI ImageScale crop=center. No stretching beyond comfy's own."""
    H, W = img.shape[:2]
    x, y, cw, ch = _comfy_crop(W, H, w, h)
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=interp)


def geometry(pw, ph, rw, rh, fit="pad", work_w=0, work_h=0):
    """Mapping plate -> render: render_x = (plate_x + 0.5) * sx - 0.5 + ox (same for y).
    fit 'crop' = ImageScale crop=center, 'pad' = KJ Image Resize v2 pad / pad_edge (divisible_by 0)."""
    if fit.startswith("crop"):
        x, y, cw, ch = _comfy_crop(pw, ph, rw, rh)
        sx, sy = rw / cw, rh / ch
        return sx, sy, -x * sx, -y * sy
    W, H = (work_w, work_h) if work_w > 0 and work_h > 0 else (rw, rh)
    k = rw / W
    ratio = min(W / pw, H / ph)
    nw, nh = round(pw * ratio), round(ph * ratio)
    left, top = (W - nw) // 2, (H - nh) // 2
    return nw * k / pw, nh * k / ph, left * k, top * k


def fit_plate(img, rw, rh, geo, fit="pad", interp=cv2.INTER_AREA):
    """Plate (or mask) -> render geometry. Returns (fitted, content) - content = 1 where the plate is, 0 on padding."""
    if fit.startswith("crop"):
        return fit_cover(img, rw, rh, interp), np.ones((rh, rw), np.float32)
    ph, pw = img.shape[:2]
    sx, sy, ox, oy = geo
    nw, nh = max(1, round(pw * sx)), max(1, round(ph * sy))
    l, t = int(round(ox)), int(round(oy))
    small = cv2.resize(img, (nw, nh), interpolation=interp)
    r, b = max(0, rw - nw - l), max(0, rh - nh - t)
    out = cv2.copyMakeBorder(small, t, b, l, r, cv2.BORDER_REPLICATE)[:rh, :rw]
    content = np.zeros((rh, rw), np.float32)
    content[t:t + nh, l:l + nw] = 1.0
    return out, content


def _gray(img):
    return cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)


def _nconv(f, c, s):
    return cv2.GaussianBlur(f * c, (0, 0), s) / np.maximum(cv2.GaussianBlur(c, (0, 0), s), 1e-4)


def _flow_conf(render, plate, exclude=None, analysis_width=1344, preset="medium", err_threshold=0.1, max_shift=12.0,
               exclude_grow=20, fb_threshold=1.5, min_texture=4.0, auto_exclude=2.0):
    """render, plate: (H,W,3) float 0..1, plate already fitted to the render size.
    exclude: (H,W) float or None (white = changed area, not measured).
    Returns (field at analysis size (ah,aw,2) in analysis pixels, coverage 0..1, scale)."""
    H, W = render.shape[:2]
    aw = min(analysis_width, W)
    ah = max(1, round(H * aw / W))
    s = aw / W
    pl_s = cv2.resize(plate, (aw, ah), interpolation=cv2.INTER_AREA)
    rn_s = cv2.resize(render, (aw, ah), interpolation=cv2.INTER_AREA)
    gp, gr = _gray(pl_s), _gray(rn_s)
    dis = cv2.DISOpticalFlow_create(_PRESETS.get(preset, 2))
    flow = dis.calc(gp, gr, None)  # render(x + flow) ~ plate(x)
    bflow = dis.calc(gr, gp, None)
    gx, gy = np.meshgrid(np.arange(aw, dtype=np.float32), np.arange(ah, dtype=np.float32))
    back = cv2.remap(gr, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
    err = np.abs(back.astype(np.float32) - gp.astype(np.float32)) / 255.0
    bwr = cv2.remap(bflow, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
    fb = np.hypot(flow[..., 0] + bwr[..., 0], flow[..., 1] + bwr[..., 1])
    gpf = gp.astype(np.float32)
    tex = cv2.GaussianBlur(np.hypot(cv2.Sobel(gpf, cv2.CV_32F, 1, 0), cv2.Sobel(gpf, cv2.CV_32F, 0, 1)), (0, 0), 2)
    ms = max_shift * aw / 1344.0
    conf = (err < err_threshold) & (np.hypot(flow[..., 0], flow[..., 1]) < ms) & (fb < fb_threshold) & (tex > min_texture)
    ex = np.zeros((ah, aw), bool)
    if exclude is not None:
        ex |= cv2.resize(exclude.astype(np.float32), (aw, ah), interpolation=cv2.INTER_LINEAR) > 0.5
    if auto_exclude > 0:  # changed on purpose: much larger difference than typical, after a global gain/offset match
        a, b = rn_s.reshape(-1, 3), pl_s.reshape(-1, 3)
        k = np.ones(len(a), bool)
        for _ in range(2):   # a flat channel (black frame) has no slope - polyfit fails on it
            g = [np.polyfit(a[k, c], b[k, c], 1) if np.ptp(a[k, c]) > 1e-6 else (0.0, float(b[k, c].mean()))
                 for c in range(3)]
            d = np.abs(np.stack([a[:, c] * g[c][0] + g[c][1] for c in range(3)], 1) - b).max(1)
            k = d < max(0.03, np.percentile(d, 50) * 2)
        d = cv2.GaussianBlur(d.reshape(ah, aw).astype(np.float32), (0, 0), 3)
        ex |= d > max(0.15, auto_exclude * float(np.median(d)))  # clearly more different than the frame's typical (grade/detail) difference
    gpx = int(round(exclude_grow * s))
    if gpx > 0 and ex.any():
        ex = cv2.dilate(ex.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gpx + 1, 2 * gpx + 1))) > 0
    conf &= ~ex
    return flow, conf, ex, s, ms


def measure_affine(render, plate, exclude=None, max_points=30000, ransac_px=1.0, fallback=120.0, **kw):
    """ONE affine model for the whole frame (shift, scale x/y, rotation, shear) - the model's drift is almost
    linear (measured: mostly a vertical squash of 0.7-1.3 % plus a few px shift). Robust fit (RANSAC + least squares
    on the inliers) on the trusted flow vectors, so changed areas / people / lava drop out.
    Returns (M 2x3 in render pixels: plate position -> render position, n_inliers, coverage, residual field at
    analysis size (smooth, for 'soft local'), scale)."""
    flow, conf, ex, s, ms = _flow_conf(render, plate, exclude, **kw)
    ah, aw = flow.shape[:2]
    ys, xs = np.nonzero(conf)
    I = np.eye(2, 3, dtype=np.float64)
    if len(xs) < 200:
        return I, 0, float(conf.mean()), np.zeros((ah, aw, 2), np.float32), s
    if len(xs) > max_points:
        sel = np.random.default_rng(0).choice(len(xs), max_points, replace=False)
        xs, ys = xs[sel], ys[sel]
    A = np.stack([xs, ys], 1).astype(np.float32)
    B = A + flow[ys, xs]
    cv2.setRNGSeed(0)                                         # same input -> same result
    M, inl = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=ransac_px * aw / 1344.0,
                                  maxIters=2000, confidence=0.995, refineIters=10)
    if M is None:
        return I, 0, float(conf.mean()), np.zeros((ah, aw, 2), np.float32), s
    inl = inl.ravel() > 0
    X = np.column_stack([A[inl], np.ones(inl.sum(), np.float32)]).astype(np.float64)
    M = np.linalg.lstsq(X, B[inl].astype(np.float64), rcond=None)[0].T          # 2x3, analysis pixels
    # residual (what the affine model does not explain), very smooth - only used for 'soft local'
    gx, gy = _grid(aw, ah)
    af = np.dstack([M[0, 0] * gx + M[0, 1] * gy + M[0, 2] - gx, M[1, 0] * gx + M[1, 1] * gy + M[1, 2] - gy])
    cin = np.zeros((ah, aw), np.float32)
    cin[ys[inl], xs[inl]] = 1.0
    res = np.dstack([_nconv((flow - af)[..., k].astype(np.float32), cin, fallback * aw / 1344.0) for k in (0, 1)])
    # analysis -> render pixels:  x_a = (x + .5) s - .5
    L, t = M[:, :2], M[:, 2]
    Mf = np.column_stack([L, (L @ np.full(2, 0.5 * s - 0.5) + t + 0.5) / s - 0.5])
    return Mf, int(inl.sum()), float(conf.mean()), res.astype(np.float32), s


def smooth_models(Ms, wts, window):
    """Average the affine models over time (weighted by how many points each frame had)."""
    N = len(Ms)
    P = np.stack(Ms)
    r = max(0, int(window) // 2)
    out = []
    for i in range(N):
        a, b = max(0, i - r), min(N, i + r + 1)
        w = np.asarray(wts[a:b], np.float64)
        if w.sum() <= 0:     # nothing measured nearby: nearest measured frame, else identity
            m = [j for j in range(N) if wts[j] > 0]
            out.append(P[min(m, key=lambda j: abs(j - i))] if m else np.eye(2, 3))
            continue
        out.append((P[a:b] * w[:, None, None]).sum(0) / w.sum())
    return out


def warp_affine(render, M, res=None, s=1.0, strength=1.0):
    """Output pixel x shows render at M x (plus the optional smooth residual)."""
    H, W = render.shape[:2]
    M = np.eye(2, 3) + (np.asarray(M, np.float64) - np.eye(2, 3)) * strength
    if res is None:
        out = cv2.warpAffine(render.astype(np.float32), M, (W, H), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    else:
        gx, gy = _grid(W, H)
        r = cv2.resize(res, (W, H), interpolation=cv2.INTER_LINEAR) / s * strength
        mx = (M[0, 0] * gx + M[0, 1] * gy + M[0, 2] + r[..., 0]).astype(np.float32)
        my = (M[1, 0] * gx + M[1, 1] * gy + M[1, 2] + r[..., 1]).astype(np.float32)
        out = cv2.remap(render.astype(np.float32), mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1)


def describe_models(Ms, W, H):
    P = np.stack(Ms)
    sx, sy = np.hypot(P[:, 0, 0], P[:, 1, 0]), np.hypot(P[:, 0, 1], P[:, 1, 1])
    cx, cy = W / 2, H / 2                                  # shift of the frame centre
    tx = P[:, 0, 0] * cx + P[:, 0, 1] * cy + P[:, 0, 2] - cx
    ty = P[:, 1, 0] * cx + P[:, 1, 1] * cy + P[:, 1, 2] - cy
    return (f"render vs plate: scale x {np.median(sx) * 100:.2f}% y {np.median(sy) * 100:.2f}%, "
            f"shift {np.median(tx):+.1f}/{np.median(ty):+.1f} px (median)")


def to_plate(aligned, plate, outside="plate", geo=None):
    """Put an aligned render (rh, rw, C) back into the full plate frame (ph, pw), exact sub-pixel placement.
    geo = geometry(...) mapping; None = crop=center."""
    ph, pw = plate.shape[:2]
    rh, rw = aligned.shape[:2]
    if geo is None:
        geo = geometry(pw, ph, rw, rh, "crop")
    sx, sy, ox, oy = geo
    gx, gy = np.meshgrid(np.arange(pw, dtype=np.float32), np.arange(ph, dtype=np.float32))
    mx = (gx + 0.5) * sx - 0.5 + ox
    my = (gy + 0.5) * sy - 0.5 + oy
    src, interp = aligned.astype(np.float32), cv2.INTER_LANCZOS4
    if sx > 1.01 or sy > 1.01:  # render finer than the plate: pre-shrink, then remap
        fx, fy = 1.0 / sx, 1.0 / sy
        src = cv2.resize(src, (max(1, round(rw * fx)), max(1, round(rh * fy))), interpolation=cv2.INTER_AREA)
        fx, fy = src.shape[1] / rw, src.shape[0] / rh
        mx = (mx + 0.5) * fx - 0.5
        my = (my + 0.5) * fy - 0.5
        interp = cv2.INTER_LINEAR
    out = cv2.remap(src, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.remap(np.ones(src.shape[:2], np.float32), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if out.ndim == 3:
        valid = valid[..., None]
    fill = plate.astype(np.float32) if outside == "plate" else np.zeros_like(out)
    if fill.shape != out.shape:
        fill = np.zeros_like(out)
    return np.clip(out * valid + fill * (1 - valid), 0, 1)


def _tfeat(img, content, aw=320):
    """Timing feature: band-passed luminance at low res, normalized per frame (robust to grade / exposure)."""
    H, W = img.shape[:2]
    ah = max(8, round(H * aw / W))
    g = cv2.cvtColor(cv2.resize(np.clip(img, 0, 1).astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_RGB2GRAY)
    b = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 6.0)
    v = cv2.resize(content.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA) > 0.99
    sd = float(b[v].std()) if v.any() else 1.0
    return b / max(sd, 1e-4), v


def _tcost(a, b, valid):
    """Mean of the best 60 % pixel differences (changed areas / moving people drop out by themselves)."""
    d = np.abs(a - b)[valid]
    if d.size == 0:
        return 0.0
    k = max(1, int(d.size * 0.6))
    return float(np.partition(d, k - 1)[:k].mean())


def timing_costs(renders, plates, geo, fit, K, on_frame=None):
    """C[i, k] = difference of plate frame i and render frame i + k - K (clamped to the clip)."""
    N, H, W = renders.shape[:3]
    _, content0 = fit_plate(plates[0], W, H, geo, fit)
    rf = [_tfeat(renders[j], content0)[0] for j in range(N)]
    C = np.empty((N, 2 * K + 1), np.float64)
    for i in range(N):
        p, content = fit_plate(plates[min(i, len(plates) - 1)], W, H, geo, fit)
        pf, v = _tfeat(p, content)
        for k in range(2 * K + 1):
            C[i, k] = _tcost(pf, rf[min(max(i + k - K, 0), N - 1)], v)
        if on_frame:
            on_frame(i)
    return C


def _tsmooth(x, w, sigma):
    """Normalized Gaussian smoothing over time of x (N,) with weights w (N,)."""
    n = len(x)
    if n == 0:
        return x
    t = np.arange(n, dtype=np.float64)
    k = np.exp(-0.5 * ((t[:, None] - t[None, :]) / max(sigma, 1e-3)) ** 2)
    num, den = k @ (w * x), k @ w
    return num / np.maximum(den, 1e-12), den


def timing_path(C, K, smooth=4.0, deadzone=0.2):
    """Fractional render-time offset per output frame from the cost matrix C (N, 2K+1) (C[i,k]: plate i vs render i+k-K).
    Sub-frame minimum per frame (parabola) on time-smoothed costs, weighted by how sharp the minimum is,
    smoothed over time; frames without timing information (static camera, nothing moving) take the
    neighbours' value, or 0. Offsets below ~deadzone frames are dropped (the spatial warp handles those)."""
    N, D = C.shape
    t = np.arange(N, dtype=np.float64)
    kern = np.exp(-0.5 * ((t[:, None] - t[None, :]) / smooth) ** 2)
    Cs = (kern @ C) / kern.sum(1, keepdims=True)
    c = np.zeros(N)
    q = np.zeros(N)
    for i in range(N):
        row = Cs[i]
        k = int(np.argmin(row))
        lo, hi = row[max(k - 1, 0)], row[min(k + 1, D - 1)]
        if 0 < k < D - 1:
            den = lo - 2 * row[k] + hi
            c[i] = k - K + (0.5 * (lo - hi) / den if den > 1e-12 else 0.0)
        else:
            c[i] = k - K
        q[i] = max(0.0, (0.5 * (lo + hi) - row[k]) / max(row[k], 1e-9))   # sharpness of the minimum
    q = np.where(q > 0.01, q, 0.0)                                       # flat curve = no timing information
    cs, den = _tsmooth(c, q, 2 * smooth)
    cw, denw = _tsmooth(c, q, 12 * smooth)                               # far fallback
    a = np.clip(den / 0.05, 0, 1)
    cs = cs * a + cw * (1 - a)
    cs = np.where(denw > 1e-6, cs, 0.0)
    g = np.clip((np.abs(cs) - deadzone) / max(deadzone, 1e-3), 0, 1)
    cs = np.clip(cs * g, -K, K)
    # render time must keep running forward
    for i in range(1, N):
        cs[i] = max(cs[i], cs[i - 1] - 0.9)
    return cs, q


def interp_cost(C, K, d):
    N, D = C.shape
    x = np.clip(d + K, 0, D - 1)
    a = np.floor(x).astype(int)
    b = np.minimum(a + 1, D - 1)
    f = x - a
    i = np.arange(N)
    return C[i, a] * (1 - f) + C[i, b] * f


def _grid(W, H):
    return np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def retime_frame(renders, t, cache, analysis_width=960, preset="medium"):
    """Render at (fractional) time t. Whole frames are returned as they are; in-betweens: the nearer neighbour is
    moved along the optical flow to time t (one sharp resample, no blending of two frames)."""
    N = len(renders)
    t = float(np.clip(t, 0, N - 1))
    a = int(np.floor(t))
    f = t - a
    if f < 0.03 or a >= N - 1:
        return np.asarray(renders[a], np.float32)
    if f > 0.97:
        return np.asarray(renders[a + 1], np.float32)
    ra = np.asarray(renders[a], np.float32)
    rb = np.asarray(renders[a + 1], np.float32)
    H, W = ra.shape[:2]
    if a not in cache:
        aw = min(analysis_width, W)
        ah = max(8, round(H * aw / W))
        ga = _gray(cv2.resize(ra, (aw, ah), interpolation=cv2.INTER_AREA))
        gb = _gray(cv2.resize(rb, (aw, ah), interpolation=cv2.INTER_AREA))
        fl = cv2.DISOpticalFlow_create(_PRESETS.get(preset, 2)).calc(ga, gb, None)   # a(x) ~ b(x + fl)
        for key in list(cache):
            if key < a - 1:
                del cache[key]
        cache[a] = (fl, W / aw)
    fl, k = cache[a]
    F = cv2.resize(fl, (W, H), interpolation=cv2.INTER_LINEAR) * k
    gx, gy = _grid(W, H)
    if f <= 0.5:     # nearest frame, moved along the flow (one sharp resample, no blending = no ghosting / softness)
        out = cv2.remap(ra, gx - f * F[..., 0], gy - f * F[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    else:
        out = cv2.remap(rb, gx + (1 - f) * F[..., 0], gy + (1 - f) * F[..., 1], cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1)


def whole_frames(d, hysteresis=0.6):
    """Round a fractional offset path to whole frames without flicker."""
    out = np.zeros(len(d), np.int64)
    n = int(np.round(d[0])) if len(d) else 0
    for i, v in enumerate(d):
        if v > n + hysteresis:
            n += 1
        elif v < n - hysteresis:
            n -= 1
        out[i] = n
    return out


def estimate_timing(renders, plates, geo, fit="pad", max_offset=3, on_frame=None):
    """Returns (offsets (N,) float: output frame i shows render time i + d_i, info dict)."""
    N = len(renders)
    K = int(min(max_offset, max(0, (N - 1) // 3)))
    if K <= 0:
        return np.zeros(N), {"used": False}
    C = timing_costs(renders, plates, geo, fit, K, on_frame=on_frame)
    d, q = timing_path(C, K)
    gain = 1.0 - interp_cost(C, K, d).sum() / max(C[:, K].sum(), 1e-9)
    used = bool(np.abs(d).max() > 0)
    return (d if used else np.zeros(N)), {"used": used, "gain": float(gain), "K": K, "info_frames": int((q > 0).sum())}


def _small(img, w):
    H, W = img.shape[:2]
    return cv2.resize(np.asarray(img, np.float32), (w, max(1, round(H * w / W))), interpolation=cv2.INTER_AREA)


def mask_to_render(mk, W, H, geo, fit, pw, ph):
    """Mask (h,w) in render framing or in plate framing (any resolution) -> render size (H,W)."""
    if abs(mk.shape[1] / mk.shape[0] - W / H) < 0.002 * W / H:     # already in render framing
        return cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR)
    if mk.shape[:2] != (ph, pw):                                   # geo maps plate pixels: bring the mask to plate size
        mk = cv2.resize(mk, (pw, ph), interpolation=cv2.INTER_LINEAR)
    return fit_plate(mk, W, H, geo, fit)[0]


def align_frames(renders, plates, masks=None, temporal_smooth=5, strength=1.0, min_coverage=0.15,
                 on_frame=None, fit="pad", work_w=0, work_h=0, timing="smooth", max_time_offset=3, model="affine",
                 local_strength=0.5, to_full=False, outside="plate", error_width=640, **kw):
    """renders: (N,H,W,3); plates: (M,H',W',3), frame i uses plate min(i, M-1); masks: None or (K,h,w).
    timing: "smooth" | "whole frames" | "off" - re-time the render onto the plate before the spatial alignment.
    model: "affine" (one linear model per frame, nothing bent locally) | "affine + soft local" (plus a very smooth
    residual, local_strength).
    to_full: each aligned frame is put straight onto its full plate (outside: what fills the strips with fit crop).
    RAM: nothing of full size is kept besides the output (the fitted plates and the error maps only at
    error_width), the re-timed frame is rebuilt in the second pass instead of being stored.
    on_frame(step) is called once per step: N timing steps (if timing is on), then 2N.
    Returns aligned (N,H,W,3) (plate size with to_full), error maps (N,h,error_width,3) [before | after], stats list,
    geo, timing dict."""
    N, H, W = renders.shape[:3]
    ph, pw = plates.shape[1:3]
    geo = geometry(pw, ph, W, H, fit, work_w, work_h)
    t0 = 0
    d = np.zeros(N)
    tinfo = {"used": False, "mode": timing}
    if timing != "off" and max_time_offset > 0:
        d, ti = estimate_timing(renders, plates, geo, fit, max_time_offset, on_frame=on_frame)
        tinfo.update(ti)
        t0 = N
        if timing == "whole frames":
            d = whole_frames(d).astype(np.float64)
    tinfo["offsets"] = d
    tick = (lambda k: on_frame(t0 + k)) if on_frame else None
    ew = int(min(W, error_width)) // 2 * 2
    eh = max(1, round(H * (ew // 2) / W))
    soft = "soft" in model
    cache = {}
    small_p, small_e0, fields, covs, Ms_, nin = [], [], [], [], [], []
    for i in range(N):
        cur = retime_frame(renders, i + d[i], cache) if d[i] != 0 else np.asarray(renders[i], np.float32)
        p, content = fit_plate(plates[min(i, len(plates) - 1)], W, H, geo, fit)
        m = 1.0 - content                                   # padding is never measured
        if masks is not None:
            m = np.maximum(m, mask_to_render(masks[min(i, len(masks) - 1)], W, H, geo, fit, pw, ph))
        Mi, n_in, cov, f, s = measure_affine(cur, p, m, **kw)
        Ms_.append(Mi)
        nin.append(n_in)
        sp = _small(p, ew // 2)
        small_p.append(sp)
        small_e0.append(np.abs(_small(renders[i], ew // 2) - sp))  # before: original render
        fields.append(f if soft else None)
        covs.append(cov)
        del cur, p, m
        if tick:
            tick(i)
    cache.clear()
    r = max(0, int(temporal_smooth) // 2)
    wts = [n if c >= min_coverage else 0 for n, c in zip(nin, covs)]
    Msm = smooth_models(Ms_, wts, temporal_smooth)
    tinfo["models"] = Msm
    out = np.empty((N, ph, pw, 3) if to_full else (N, H, W, 3), np.float32)
    errs = np.empty((N, eh, ew, 3), np.float32)
    stats = []
    gx, gy = np.float32(W / 2), np.float32(H / 2)
    for i in range(N):
        res = None
        if soft:                                            # smooth residual, averaged over time
            a, b = max(0, i - r), min(N, i + r + 1)
            wts_ = np.array(covs[a:b], np.float32) + 1e-6
            res = (np.stack(fields[a:b]) * wts_[:, None, None, None]).sum(0) / wts_.sum() * local_strength
        cur = retime_frame(renders, i + d[i], cache) if d[i] != 0 else np.asarray(renders[i], np.float32)
        M = Msm[i]
        res_i = warp_affine(cur, M, res, s, strength)
        mag = float(np.hypot(M[0, 0] * gx + M[0, 1] * gy + M[0, 2] - gx, M[1, 0] * gx + M[1, 1] * gy + M[1, 2] - gy))
        out[i] = to_plate(res_i, plates[min(i, len(plates) - 1)], outside, geo) if to_full else res_i
        e1 = np.abs(_small(res_i, ew // 2) - small_p[i])
        errs[i] = np.concatenate([small_e0[i], e1], 1).clip(0, 1) * 3
        del cur, res_i
        stats.append((covs[i], mag))
        if tick:
            tick(N + i)
    cache.clear()
    return out, np.clip(errs, 0, 1), stats, geo, tinfo


def describe_timing(t, N):
    d = np.asarray(t.get("offsets", np.zeros(N)))
    if t.get("mode") == "off":
        return "timing off"
    moved = int((np.abs(d) > 1e-6).sum())
    if not moved:
        return "timing: no time shift found"
    return (f"timing ({t['mode']}): render {d.min():+.1f}..{d.max():+.1f} frames (mean {d.mean():+.1f}), "
            f"re-timed {moved} of {N} frames")


class PlateAlign:
    """Re-times the AI render onto the plate, pulls it back onto the plate's geometry and puts it 1:1 on the plate."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "AI result (RAW or upscaled), in the work framing the model rendered at."}),
                "plate": ("IMAGE", {"tooltip": "Original plate in full resolution, same timing. Frame i uses plate frame i (last frame repeated)."}),
                "fit": (["pad", "crop"], {"default": "pad", "tooltip": "How the plate was brought to the work size. pad = KJ Image Resize v2 keep_proportion pad / pad_edge, divisible_by 0 (nothing cut). crop = ImageScale crop=center."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = full correction, 0 = only put back onto the plate."}),
                "temporal_smooth": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2, "tooltip": "Average the correction over this many frames (no jitter)."}),
                "analysis_width": ("INT", {"default": 1344, "min": 512, "max": 4096, "step": 16, "tooltip": "Width the flow is measured at; the correction is scaled up to the result."}),
                "preset": (["medium", "fast", "ultrafast"], {"default": "medium", "tooltip": "Optical-flow quality (DIS). medium measured best."}),
                "err_threshold": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Pixels that still differ more than this after warping count as unsure and are not measured."}),
                "exclude_grow": ("INT", {"default": 20, "min": 0, "max": 256, "tooltip": "Grow the mask (changed area) by this many pixels before leaving it out of the measurement."}),
                "output": (["plate (1:1)", "render size"], {"default": "plate (1:1)", "tooltip": "plate (1:1): result at the plate's size and framing, ready to export 1:1 over the original plate. render size: same size as the input render."}),
                "outside": (["plate", "black"], {"default": "plate", "tooltip": "plate (1:1) only, fit = crop: what fills the strips the model never rendered. With fit = pad every plate pixel is rendered."}),
                "min_coverage": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "If less than this share of the frame could be measured (new environment, heavy relight), the frame takes the correction of its neighbours (only put back onto the plate if none could be measured)."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "White = changed on purpose (lava, creature, car). Not measured; carried to the output framing (output 'mask'). Work framing or plate framing."}),
                "work_width": ("INT", {"default": 0, "min": 0, "max": 16384, "forceInput": True, "tooltip": "Work size the model rendered at (Resolution Picker). Needed with fit = pad when images are an upscale, so the padding scales exactly. 0 = images size."}),
                "work_height": ("INT", {"default": 0, "min": 0, "max": 16384, "forceInput": True, "tooltip": "See work_width."}),
                "timing": (["smooth", "whole frames", "off"], {"default": "smooth", "tooltip": "First check if the render runs ahead of / behind the plate (often 1-2 frames, can drift) and re-time it onto the plate. smooth = sub-frame (flow in-betweens, no stutter). whole frames = only shift whole frames (repeat / skip one where it changes). off = no re-timing."}),
                "max_time_offset": ("INT", {"default": 3, "min": 0, "max": 12, "tooltip": "Largest time shift (frames, both directions) that is searched. 0 = timing off."}),
                "model": (["affine", "affine + soft local"], {"default": "affine", "tooltip": "affine = one linear correction per frame (shift, scale, rotation, shear) - the drift is almost linear, nothing is bent locally. affine + soft local = plus a very smooth remaining correction (local_strength)."}),
                "local_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Only for 'affine + soft local': how much of the smooth remaining correction is used."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "mask", "error_map", "info")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Comp"
    DESCRIPTION = ("First re-times the render onto the plate (video models often run 1-2 frames off), then pulls it back onto the plate (one affine correction per frame, measured by optical flow on the unchanged areas) "
                   "and puts it 1:1 onto the full-resolution plate (fit pad = nothing lost). mask = input mask in the output framing. "
                   "error_map = |render - plate| before (left) and after (right).")

    def run(self, images, plate, fit, strength, temporal_smooth, analysis_width, preset, err_threshold,
            exclude_grow, output, outside, min_coverage, mask=None, work_width=0, work_height=0,
            timing="smooth", max_time_offset=3, model="affine", local_strength=0.5):
        res = rgb(images)
        pl = rgb(plate)
        mk = mask_np(mask)
        N, H, W = res.shape[:3]
        ph, pw = pl.shape[1:3]
        geo = geometry(pw, ph, W, H, fit, work_width, work_height)
        identity = (ph, pw) == (H, W) and np.allclose(geo, (1, 1, 0, 0), atol=1e-6)
        to_full = output.startswith("plate") and not identity
        t_n = N if (timing != "off" and max_time_offset > 0) else 0
        out, err, stats, geo, tinfo = align_frames(res, pl, mk, temporal_smooth=temporal_smooth, strength=strength,
                                                   min_coverage=min_coverage, on_frame=progress(t_n + 2 * N), fit=fit,
                                                   work_w=work_width, work_h=work_height, timing=timing,
                                                   max_time_offset=max_time_offset, model=model,
                                                   local_strength=local_strength, to_full=to_full, outside=outside,
                                                   analysis_width=analysis_width, preset=preset,
                                                   err_threshold=err_threshold, exclude_grow=exclude_grow)
        oh, ow = out.shape[1:3]
        if mk is not None:
            mask_out = np.empty((N, oh, ow), np.float32)
            zero = np.zeros((ph, pw), np.float32)
            for i in range(N):
                m = mask_to_render(mk[min(i, len(mk) - 1)], W, H, geo, fit, pw, ph)
                mask_out[i] = to_plate(m, zero, "black", geo) if to_full else m
            np.clip(mask_out, 0, 1, out=mask_out)
        else:
            mask_out = np.zeros((1, oh, ow), np.float32)         # no mask in -> 1 empty frame out
        cov = np.array([c for c, _ in stats])
        mag = np.array([m for _, m in stats])
        passed = int((cov < min_coverage).sum())
        info = (f"{N} frames · fit {fit} · {describe_timing(tinfo, N)} · {model}: {describe_models(tinfo['models'], W, H)} · "
                f"measured on {cov.mean() * 100:.0f}% of the frame on average · "
                f"median correction {np.median(mag):.2f} px (max frame {mag.max():.2f} px)"
                f"{f' · {passed} frames took the correction of their neighbours (too little to measure)' if passed else ''}"
                f" · output {ow}x{oh}")
        return (torch.from_numpy(out), torch.from_numpy(mask_out), torch.from_numpy(err), info)


NODE_CLASS_MAPPINGS = {"MickmumpitzPlateAlign": PlateAlign}
NODE_DISPLAY_NAME_MAPPINGS = {"MickmumpitzPlateAlign": "Plate Align"}
