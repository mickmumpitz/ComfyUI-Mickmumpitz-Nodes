"""Before/after numbers for the Detail Stabilizer. No model files needed.

  python measure.py [--crop X Y W H] [--gt ORIGINAL.mp4] [--motion CLEAN.mp4] [--json out.jsonl] video...

Everything is measured at 2560x1440 (videos are resized), brightness scale 0..255, fine detail = picture minus
gaussian blur sigma 3 (same split as flicker_meter.py).

  detail      mean size of the fine detail (sharpness; should stay about the same)
  finest      strength of the very finest, pixel-size detail over the whole picture (Laplacian variance);
              the strictest sharpness check
  flicker     mean frame-to-frame change of the fine detail (same number as flicker_meter.py)
  rhythm4     strongest "every 4th step" position divided by the other three (1.0 = no rhythm)
  rhythmIC    steps on the MiniMax-H3 pack borders (0,4,8,12,16 of every 17) divided by the other steps
  mc_flicker  frame-to-frame change of the fine detail after following the motion (motion measured on --motion,
              else --gt, else the video's own coarse part). Lower = steadier.
  psnr        against --gt (dB, brightness only), if given
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

W0, H0 = 2560, 1440
dev = "cuda" if torch.cuda.is_available() else "cpu"


def read_gray(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] != W0 or f.shape[0] != H0:
            f = cv2.resize(f, (W0, H0), interpolation=cv2.INTER_CUBIC)
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return out


def split(g):
    g = g.astype(np.float32)
    lo = cv2.GaussianBlur(g, (0, 0), 3)
    return g - lo, lo


def warp(x, flow):
    h, w = x.shape[-2:]
    gy, gx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    gx = 2 * (gx + flow[..., 0]) / (w - 1) - 1
    gy = 2 * (gy + flow[..., 1]) / (h - 1) - 1
    return F.grid_sample(x, torch.stack((gx, gy), -1).unsqueeze(0), mode="bicubic", padding_mode="border",
                         align_corners=True)


def flows(grays):
    """flow[t] maps frame t onto frame t-1 (sample t-1 at pixel+flow), measured at half size on the coarse part."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    small = [cv2.resize(cv2.GaussianBlur(g, (0, 0), 3), (W0 // 2, H0 // 2), interpolation=cv2.INTER_AREA) for g in grays]
    out = [None]
    for t in range(1, len(small)):
        f = dis.calc(small[t], small[t - 1], None)
        out.append(cv2.resize(f, (W0, H0), interpolation=cv2.INTER_LINEAR) * 2.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", type=int, nargs=4, default=[0, 0, W0, H0])
    ap.add_argument("--gt")
    ap.add_argument("--motion")
    ap.add_argument("--json")
    ap.add_argument("videos", nargs="+")
    a = ap.parse_args()
    x, y, w, h = a.crop
    gt = read_gray(a.gt) if a.gt else None
    msrc = read_gray(a.motion) if a.motion else gt
    shared_flow = flows(msrc) if msrc is not None else None
    print(f"{'video':58s} detail finest flicker rhythm4 rhythmIC mc_flicker  psnr")
    for path in a.videos:
        g = read_gray(path)
        n = len(g)
        fl = shared_flow if shared_flow is not None else flows(g)
        d, det, mc, ps, lap = [], [], [], [], []
        prev = None
        for t in range(n):
            hp, _ = split(g[t])
            det.append(np.abs(hp[y:y + h, x:x + w]).mean())
            lap.append(cv2.Laplacian(g[t].astype(np.float32), cv2.CV_32F).var())
            if gt is not None and t < len(gt):
                mse = ((g[t].astype(np.float32) - gt[t].astype(np.float32)) ** 2).mean()
                ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-9)))
            if prev is not None:
                d.append(np.abs(hp - prev)[y:y + h, x:x + w].mean())
                if t < len(fl):
                    pw = warp(torch.from_numpy(prev).to(dev)[None, None], torch.from_numpy(fl[t]).to(dev))[0, 0]
                    mc.append((torch.from_numpy(hp).to(dev) - pw).abs()[y:y + h, x:x + w].mean().item())
            prev = hp
        d = np.array(d)
        m4 = np.array([d[i::4].mean() for i in range(4)])
        r4 = m4.max() / np.delete(m4, m4.argmax()).mean()
        border = np.array([(i % 17) in (0, 4, 8, 12, 16) for i in range(len(d))])
        ric = d[border].mean() / d[~border].mean()
        res = dict(video=os.path.basename(path), crop=a.crop, frames=n, detail=float(np.mean(det)), finest=float(np.mean(lap)), flicker=float(d.mean()),
                   rhythm4=float(r4), rhythmIC=float(ric), mc_flicker=float(np.mean(mc)),
                   psnr=float(np.mean(ps)) if ps else None)
        print(f"{res['video'][:58]:58s} {res['detail']:6.2f} {res['finest']:6.1f} {res['flicker']:7.2f} {r4:7.2f} {ric:8.2f} "
              f"{res['mc_flicker']:10.2f} {res['psnr'] if ps else float('nan'):6.2f}", flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
