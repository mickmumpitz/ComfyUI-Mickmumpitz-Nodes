"""erp360_core.py: equirectangular (ERP) panorama math for the H3R 360-location system (numpy + OpenCV, CPU only).

Used by the H3R 360 nodes in this folder (location360.py) and by the studio module agent/h3r_location360.py of the H3R Realism
Pack, which loads this file by its path: it must stay importable on its own (numpy + OpenCV only, no relative imports).

Conventions (identical to ErpCanvasFromPhoto from ComfyUI-Mickmumpitz-Nodes, nodes/erp_panorama.py, so canvases match the 360 panorama LoRA):
  * ERP pixel (x, y), size W x H (W = 2 H): lon = (x + 0.5) / W * 2pi - pi, lat = pi/2 - (y + 0.5) / H * pi.
  * Ray: dx = cos(lat) sin(lon) (right), dy = sin(lat) (up), dz = cos(lat) cos(lon) (forward). Canvas centre column = yaw 0.
  * yaw_deg > 0 turns the camera to the RIGHT (toward larger x on the canvas); yaw +-180 = the left/right wrap seam.
  * pitch_deg > 0 tilts the camera UP.
  * Focal length is given full-frame equivalent on the 36 mm side of the sensor, laid along the LONG side of the output frame:
    16:9 landscape hfov = 2 atan(18 / f_mm) (35 mm = 54.4 deg, 50 mm = 39.6 deg); a 9:16 portrait frame uses it for the vertical.

Views are a true rectilinear (gnomonic) reprojection per output pixel (straight lines stay straight), never an ERP crop:
  ERP padded with a wrapped seam and pole-flipped rows (so samples across +-180 deg and over the poles are correct), Lanczos-4 remap,
  and supersampling + area downscale when the view minifies the pano. Vertical framing uses lens SHIFT (off-centre principal point)
  at pitch 0 so verticals stay vertical (no keystone)."""
import math

import cv2
import numpy as np

SENSOR_W_MM = 36.0                 # full-frame width: focal lengths are full-frame equivalent on the horizontal
MIN_FOCAL_MM = 28.0                # hard cap: wider needs allow_wide=True (no wide-angle look)
GREEN = (0, 255, 0)


# ------------------------------------------------------------------ lens
def focal_to_hfov(f_mm):
    return math.degrees(2.0 * math.atan(SENSOR_W_MM / 2.0 / float(f_mm)))


def hfov_to_focal(hfov_deg):
    return SENSOR_W_MM / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)


def _rot_world_to_cam(dx, dy, dz, yaw_deg, pitch_deg):
    """Yaw first, then pitch (rotate the rays by -(yaw, pitch)), as in ErpCanvasFromPhoto from ComfyUI-Mickmumpitz-Nodes."""
    ay, ap = math.radians(yaw_deg), math.radians(pitch_deg)
    if ay:
        ca, sa = math.cos(ay), math.sin(ay)
        dx, dz = ca * dx - sa * dz, sa * dx + ca * dz
    if ap:
        cp, sp = math.cos(ap), math.sin(ap)
        dy, dz = cp * dy - sp * dz, sp * dy + cp * dz
    return dx, dy, dz


def _rot_cam_to_world(dx, dy, dz, yaw_deg, pitch_deg, roll_deg=0.0):
    """Exact inverse of _rot_world_to_cam (roll about the optical axis first, if any)."""
    if roll_deg:
        ar = math.radians(roll_deg)
        cr, sr = math.cos(ar), math.sin(ar)
        dx, dy = cr * dx - sr * dy, sr * dx + cr * dy
    ay, ap = math.radians(yaw_deg), math.radians(pitch_deg)
    if ap:
        cp, sp = math.cos(ap), math.sin(ap)
        dy, dz = cp * dy + sp * dz, -sp * dy + cp * dz
    if ay:
        ca, sa = math.cos(ay), math.sin(ay)
        dx, dz = ca * dx + sa * dz, -sa * dx + ca * dz
    return dx, dy, dz


# ------------------------------------------------------------------ photo -> ERP canvas (port of ErpCanvasFromPhoto)
def canvas_from_photo(photo, width=1408, height=704, h_fov_deg=75.0, yaw_deg=0.0, pitch_deg=0.0, supersample=2.0, fill=GREEN):
    """photo: HxWx3 uint8 (RGB or BGR, passed through). Returns (canvas uint8 with `fill` in the hole, known mask bool, info).
    Same math as ErpCanvasFromPhoto from ComfyUI-Mickmumpitz-Nodes (per-pixel pinhole -> equirect forward warp, area pre-downscale to the on-canvas
    footprint, bicubic sample, border clamp); the hole is painted pure #00ff00 as in the T-360c training pairs."""
    W, H = int(width), int(height)
    src = np.ascontiguousarray(photo[..., :3])
    sh, sw = src.shape[:2]
    f = (sw / 2.0) / math.tan(math.radians(h_fov_deg) / 2.0)
    cx, cy = (sw - 1) / 2.0, (sh - 1) / 2.0
    lon = (np.arange(W, dtype=np.float64) + 0.5) / W * (2 * math.pi) - math.pi
    lat = (math.pi / 2.0) - (np.arange(H, dtype=np.float64) + 0.5) / H * math.pi
    lat_g, lon_g = np.meshgrid(lat, lon, indexing="ij")
    cl = np.cos(lat_g)
    dx, dy, dz = _rot_world_to_cam(cl * np.sin(lon_g), np.sin(lat_g), cl * np.cos(lon_g), yaw_deg, pitch_deg)
    front = dz > 1e-6
    dzc = np.where(front, dz, 1.0)
    xf = f * (dx / dzc) + cx
    yf = cy - f * (dy / dzc)
    valid = front & (xf >= 0) & (xf <= sw - 1) & (yf >= 0) & (yf <= sh - 1)
    foot_w = max(1.0, W * (h_fov_deg / 360.0))
    tgt_w = int(max(1, round(foot_w * max(1.0, float(supersample)))))
    src_s = src
    if tgt_w < sw:
        tgt_h = int(max(1, round(tgt_w * sh / sw)))
        src_s = cv2.resize(src, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA)
    ssh, ssw = src_s.shape[:2]
    mx = (xf / max(sw - 1, 1) * (ssw - 1)).astype(np.float32)       # align_corners=True mapping, as grid_sample in the node
    my = (yf / max(sh - 1, 1) * (ssh - 1)).astype(np.float32)
    samp = cv2.remap(src_s, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = fill
    canvas[valid] = samp[valid]
    info = {"photo_size": [sw, sh], "h_fov_deg": float(h_fov_deg), "yaw_deg": float(yaw_deg), "pitch_deg": float(pitch_deg),
            "canvas_size": [W, H], "known_pct": round(float(valid.mean() * 100.0), 2)}
    return canvas, valid, info


# ------------------------------------------------------------------ boundary harmonize (port of ErpHarmonizeBoundary)
def harmonize_boundary(pano, plate, known, strength=1.0, solve_scale=8, iterations=800, wrap_horizontal=True):
    """pano, plate: HxWx3 uint8 (plate = the canvas, any size; resized to pano). known: bool mask of the placed photo (canvas size).
    Smooth correction field pinned to (plate - pano) on the photo, relaxed outward (Jacobi / Poisson), wrapping across the seam.
    Returns (pano uint8, max correction in 0-255)."""
    img = pano.astype(np.float32) / 255.0
    H, W = img.shape[:2]
    plt = plate.astype(np.float32) / 255.0
    if plt.shape[:2] != (H, W):
        plt = cv2.resize(plt, (W, H), interpolation=cv2.INTER_LINEAR)
    k = known.astype(np.float32)
    if k.shape != (H, W):
        k = cv2.resize(k, (W, H), interpolation=cv2.INTER_LINEAR)
    k = (k > 0.5).astype(np.float32)
    if k.sum() < 16:
        return pano.copy(), 0.0
    diff = (plt - img) * k[..., None]
    s = max(1, int(solve_scale))
    h, w = max(4, H // s), max(8, W // s)
    kd = cv2.resize(k, (w, h), interpolation=cv2.INTER_AREA)
    dd = cv2.resize(diff, (w, h), interpolation=cv2.INTER_AREA)
    fixed = kd > 0.5
    vals = np.where(fixed[..., None], dd / np.maximum(kd, 1e-6)[..., None], 0.0).astype(np.float32)
    c = vals.copy()
    for _ in range(int(iterations)):
        if wrap_horizontal:
            left, right = np.roll(c, 1, axis=1), np.roll(c, -1, axis=1)
        else:
            left = np.concatenate([c[:, :1], c[:, :-1]], 1)
            right = np.concatenate([c[:, 1:], c[:, -1:]], 1)
        up = np.concatenate([c[:1], c[:-1]], 0)
        down = np.concatenate([c[1:], c[-1:]], 0)
        c = 0.25 * (left + right + up + down)
        c = np.where(fixed[..., None], vals, c)
    cf = cv2.resize(c, (W, H), interpolation=cv2.INTER_LINEAR)
    out = np.clip(img + cf * float(strength), 0, 1)
    return (out * 255.0 + 0.5).astype(np.uint8), round(float(np.abs(cf).max() * 255.0), 1)


# ------------------------------------------------------------------ leftover green
def green_mask(img, tol=70):
    """Pixels that are still (near) the #00ff00 fill colour. img uint8 RGB. tol = how far R and B may sit from 0 and G from 255."""
    a = img[..., :3].astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (g > 255 - tol) & (r < tol) & (b < tol) & (g - np.maximum(r, b) > 150)


def green_check(img, max_pct=0.3, max_band_pct=2.0, band=0.2):
    """Leftover fill colour in a generated pano. Flags when > max_pct % of all pixels, or > max_band_pct % of the top / bottom
    band (band = fraction of the height; T-360c: a top band can stay green) are still green. Returns a dict with ok / why."""
    m = green_mask(img)
    H = m.shape[0]
    bh = max(1, int(round(H * band)))
    tot = float(m.mean() * 100.0)
    top = float(m[:bh].mean() * 100.0)
    bot = float(m[-bh:].mean() * 100.0)
    why = []
    if tot > max_pct:
        why.append(f"{tot:.2f} % of the pano is still green fill")
    if top > max_band_pct:
        why.append(f"top band {top:.1f} % green")
    if bot > max_band_pct:
        why.append(f"bottom band {bot:.1f} % green")
    return {"ok": not why, "green_pct": round(tot, 3), "top_band_pct": round(top, 2), "bottom_band_pct": round(bot, 2),
            "why": "; ".join(why) or "no leftover green"}


# ------------------------------------------------------------------ ERP -> rectilinear view
def _pad_erp(erp, p):
    """Wrap the seam horizontally and continue over the poles (row -1-k = row k shifted by half a turn), so the remap never
    samples a fake border."""
    H, W = erp.shape[:2]
    half = W // 2
    x = np.concatenate([erp[:, -p:], erp, erp[:, :p]], 1)
    top = np.roll(erp[:p][::-1], half, axis=1)
    bot = np.roll(erp[-p:][::-1], half, axis=1)
    top = np.concatenate([top[:, -p:], top, top[:, :p]], 1)
    bot = np.concatenate([bot[:, -p:], bot, bot[:, :p]], 1)
    return np.concatenate([top, x, bot], 0)


def _f_px(out_w, out_h, f_mm):
    """Pixel focal length: the full-frame 36 mm side spans the long side of the output frame."""
    return (max(out_w, out_h) / 2.0) / math.tan(math.radians(focal_to_hfov(f_mm)) / 2.0)


def view_density(erp_w, out_w, f_mm, out_h=None):
    """Source ERP pixels per output pixel (centre of the view and at the left/right edge). < 1 = the view is upsampled (soft)."""
    f_px = _f_px(out_w, out_h or 0, f_mm)
    hf = 2 * math.atan(out_w / 2.0 / f_px)
    src_per_rad = erp_w / (2 * math.pi)
    centre = src_per_rad / f_px
    edge = centre * math.cos(hf / 2.0) ** 2           # gnomonic: output pixels at the edge cover less angle
    return round(centre, 3), round(edge, 3)


def needed_erp_width(out_w, f_mm, min_density=0.5, out_h=None):
    """ERP width at which the view's centre density reaches min_density source px per output px."""
    f_px = _f_px(out_w, out_h or 0, f_mm)
    return int(math.ceil(min_density * f_px * 2 * math.pi))


def _pannini_edge(hf, d):
    """Pannini image-plane x of the horizontal half-angle hf (radians), distance d."""
    return (d + 1.0) / (d + math.cos(hf)) * math.sin(hf)


def erp_view(erp, yaw_deg=0.0, pitch_deg=0.0, f_mm=50.0, out_w=1344, out_h=768, shift_y=0.0, shift_x=0.0, roll_deg=0.0,
             allow_wide=False, max_supersample=4, projection="rectilinear", pannini_d=0.7, hfov_deg=None):
    """Rectilinear (pinhole) view out of an ERP pano.
    f_mm: full-frame-equivalent focal length on the long side (16:9: 35 mm = 54.4 deg, 50 mm = 39.6 deg horizontal). < 28 mm raises unless allow_wide.
    shift_y / shift_x: lens shift as a fraction of the output height / width (+ = frame moves up / right) at the same camera
    direction: reframe vertically without tilting, so verticals stay vertical. Prefer this over pitch.
    Larger crops without the wide-angle feel:
    projection="pannini" (general Pannini, distance pannini_d 0..1): verticals stay straight, the edges are not stretched like a wide
    rectilinear lens, so a wide view (hfov_deg 80-100) still looks like a normal camera. hfov_deg overrides f_mm (then no 28 mm limit:
    the Pannini view is not a wide-angle look). Level camera only (pitch 0).
    Returns (view uint8 HxWx3, info dict with density numbers)."""
    if hfov_deg is not None:
        f_mm = hfov_to_focal(float(hfov_deg))
    pannini = str(projection).lower() == "pannini"
    if f_mm < MIN_FOCAL_MM and not allow_wide and not pannini:
        raise ValueError(f"{f_mm:g} mm is wider than the {MIN_FOCAL_MM:g} mm limit (wide-angle look); pass allow_wide=True to override")
    H, W = erp.shape[:2]
    dens_c, dens_e = view_density(W, out_w, f_mm, out_h)
    ss = int(min(max_supersample, max(1, math.ceil(dens_c - 1e-6)))) if dens_c > 1.0 else 1
    ow, oh = out_w * ss, out_h * ss
    f_px = _f_px(ow, oh, f_mm)
    hf = 2 * math.atan(ow / 2.0 / f_px)
    cx = (ow - 1) / 2.0 - shift_x * ow
    cy = (oh - 1) / 2.0 + shift_y * oh
    u = np.arange(ow, dtype=np.float64)
    v = np.arange(oh, dtype=np.float64)
    vv, uu = np.meshgrid(v, u, indexing="ij")
    if pannini:
        d = float(pannini_d)
        scale = (ow / 2.0) / _pannini_edge(hf / 2.0, d)        # image-plane units -> px, the long side spans hfov
        px = (uu - cx) / scale
        py = (cy - vv) / scale
        k = px * px / (d + 1.0) ** 2
        dscr = np.maximum(k * k * d * d - (k + 1.0) * (k * d * d - 1.0), 0.0)
        clon = (-k * d + np.sqrt(dscr)) / (k + 1.0)
        S = (d + 1.0) / (d + clon)
        lon_c = np.arctan2(px, S * clon)
        lat_c = np.arctan(py / S)
        dx = np.cos(lat_c) * np.sin(lon_c)
        dy = np.sin(lat_c)
        dz = np.cos(lat_c) * np.cos(lon_c)
        f_px = scale                                             # for the vfov / density numbers below (centre scale)
    else:
        dx = (uu - cx) / f_px
        dy = (cy - vv) / f_px
        dz = np.ones_like(dx)
        n = np.sqrt(dx * dx + dy * dy + 1.0)
        dx, dy, dz = dx / n, dy / n, dz / n
    dx, dy, dz = _rot_cam_to_world(dx, dy, dz, yaw_deg, pitch_deg, roll_deg)
    lon = np.arctan2(dx, dz)
    lat = np.arcsin(np.clip(dy, -1, 1))
    xs = (lon + math.pi) / (2 * math.pi) * W - 0.5
    ys = (math.pi / 2 - lat) / math.pi * H - 0.5
    xs = np.mod(xs, W)
    p = 8
    pad = _pad_erp(erp, p)
    out = cv2.remap(pad, (xs + p).astype(np.float32), (ys + p).astype(np.float32), cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    if ss > 1:
        out = cv2.resize(out, (out_w, out_h), interpolation=cv2.INTER_AREA)
    vfov = math.degrees(2 * math.atan(oh / 2.0 / f_px))
    if pannini:
        dens_c = round((W / (2 * math.pi)) / (f_px / ss), 3)  # centre density at the output size
    info = {"yaw_deg": float(yaw_deg), "pitch_deg": float(pitch_deg), "focal_mm": float(f_mm), "hfov_deg": round(math.degrees(hf), 2),
            "vfov_deg": round(vfov, 2), "shift_y": float(shift_y), "shift_x": float(shift_x), "size": [out_w, out_h],
            "erp_size": [W, H], "src_px_per_out_px_centre": dens_c, "src_px_per_out_px_edge": dens_e, "supersample": ss,
            "upsampled": dens_c < 1.0, "projection": "pannini" if pannini else "rectilinear",
            "pannini_d": float(pannini_d) if pannini else None}
    return out, info


# ------------------------------------------------------------------ straightness check (verification)
def line_straightness(img, min_len_frac=0.12, band_px=12):
    """Straight-line check on long edges (verification of the views).
    Long edges = probabilistic Hough segments on Canny edges (length >= min_len_frac of the short side). For each segment the edge
    pixels within band_px of its chord are fitted with a parabola along the segment; bow = the curvature term at mid-length (px).
    A rectilinear view keeps long lines straight (bow ~ 0-1 px); a plain ERP crop bends them (bow grows with length and distance
    from the horizon). straight_cov = share of all edge pixels that lie within 1.5 px of a long straight segment.
    Returns {lines, median_bow_px, p90_bow_px, straight_cov, verticals, verticals_tilt_deg_median}."""
    g = cv2.cvtColor(np.ascontiguousarray(img[..., :3]), cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 160)
    H, W = g.shape
    L = int(min(H, W) * min_len_frac)
    segs = cv2.HoughLinesP(e, 1, np.pi / 360, threshold=60, minLineLength=L, maxLineGap=4)
    if segs is None:
        return {"lines": 0}
    segs = np.asarray(segs).reshape(-1, 4)
    ys, xs = np.nonzero(e)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    cover = np.zeros((H, W), np.uint8)
    devs, vt = [], []
    for x1, y1, x2, y2 in segs[:300]:
        cv2.line(cover, (int(x1), int(y1)), (int(x2), int(y2)), 1, 3)
        d = np.array([x2 - x1, y2 - y1], np.float32)
        ln = float(np.hypot(*d))
        if ln < L:
            continue
        d /= ln
        nrm = np.array([-d[1], d[0]], np.float32)
        rel = pts - np.array([x1, y1], np.float32)
        t = rel @ d
        off = rel @ nrm
        sel = (t > -0.1 * ln) & (t < 1.1 * ln) & (np.abs(off) < band_px)
        if sel.sum() < 0.6 * ln:
            continue
        tt, oo = t[sel] / ln, off[sel]
        A = np.stack([tt * tt, tt, np.ones_like(tt)], 1)
        c, *_ = np.linalg.lstsq(A, oo, rcond=None)
        devs.append(abs(c[0]) / 4.0)                        # parabola a*t^2 on t in [0,1]: bow at mid-length vs chord = a/4
        ang = math.degrees(math.atan2(abs(d[0]), abs(d[1])))  # 0 = vertical
        if ang < 15:
            vt.append(ang)
    cov = float((cover[e > 0] > 0).mean()) if (e > 0).any() else 0.0
    if not devs:
        return {"lines": 0, "straight_cov": round(cov, 3)}
    return {"lines": len(devs), "median_bow_px": round(float(np.median(devs)), 2), "p90_bow_px": round(float(np.percentile(devs, 90)), 2),
            "straight_cov": round(cov, 3), "verticals": len(vt),
            "verticals_tilt_deg_median": round(float(np.median(vt)), 2) if vt else None}
