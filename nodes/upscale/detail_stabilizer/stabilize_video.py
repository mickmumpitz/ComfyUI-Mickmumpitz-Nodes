"""Command-line runner for the Detail Stabilizer (no ComfyUI needed).

  python stabilize_video.py IN.mp4 OUT.mp4 [--guide GUIDE.mkv] [--radius 4] [--strength 1] [--detail-size 3]
         [--protection 1] [--keep-sharpness 1] [--flow-height 720] [--debug DEBUG.mp4] [--crf 12]

Needs ffmpeg/ffprobe on the PATH, plus torch, opencv-python and numpy. Never overwrites an existing file.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import DEFAULTS, stabilize  # noqa: E402


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,color_space,color_range", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    matrix = s.get("color_space") or ""
    if matrix not in ("bt709", "bt470bg", "smpte170m"):
        matrix = "bt709" if s["height"] >= 720 else "smpte170m"
    rng = "pc" if s.get("color_range") == "pc" else "tv"
    return s["width"], s["height"], s["r_frame_rate"], matrix, rng


def read_video(path):
    """All frames as one uint8 array [N,H,W,3] (RGB)."""
    w, h, fps, matrix, rng = probe(path)
    m = "bt709" if matrix == "bt709" else "bt601"
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf",
           f"scale=in_color_matrix={m}:in_range={rng}:flags=accurate_rnd+full_chroma_int,format=rgb24",
           "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    frames = []
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
    proc.wait()
    return np.stack(frames), fps, matrix, rng


class Writer:
    def __init__(self, path, w, h, fps, matrix, rng, crf, audio_from=None):
        m = "bt709" if matrix == "bt709" else "bt601"
        cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", fps,
               "-i", "-"]
        if audio_from:
            cmd += ["-i", audio_from, "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"]
        cmd += ["-vf", f"scale=out_color_matrix={m}:out_range={rng}:flags=accurate_rnd+full_chroma_int,format=yuv420p",
                "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-colorspace", matrix,
                "-color_range", rng, "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgb_u8):
        self.proc.stdin.write(rgb_u8.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed while writing")


def main():
    ap = argparse.ArgumentParser(description="Steady flickering fine detail in a video.")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--guide", help="clean, flicker-free version of the same clip (any size), e.g. the upscaler's input")
    ap.add_argument("--radius", type=int, default=DEFAULTS["radius"])
    ap.add_argument("--strength", type=float, default=DEFAULTS["strength"])
    ap.add_argument("--detail-size", type=float, default=DEFAULTS["detail_size"])
    ap.add_argument("--protection", type=float, default=DEFAULTS["protection"])
    ap.add_argument("--keep-sharpness", type=float, default=DEFAULTS["keep_sharpness"])
    ap.add_argument("--flow-height", type=int, default=DEFAULTS["flow_height"])
    ap.add_argument("--debug", help="also write a video showing where protection kicked in (white = protected)")
    ap.add_argument("--crf", type=int, default=12)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    for p in (a.output, a.debug):
        if p and os.path.exists(p):
            sys.exit(f"refusing to overwrite {p}")
    t0 = time.time()
    frames, fps, matrix, rng = read_video(a.input)
    n, h, w, _ = frames.shape
    guide = None
    if a.guide:
        guide = read_video(a.guide)[0]
        if len(guide) != n:
            sys.exit(f"guide has {len(guide)} frames, input has {n}")
    print(f"{n} frames {w}x{h}, read in {time.time() - t0:.1f}s", flush=True)

    out = Writer(a.output, w, h, fps, matrix, rng, a.crf, audio_from=a.input)
    dbg = Writer(a.debug, w, h, fps, matrix, rng, 20) if a.debug else None

    def to_u8(t):
        return (t * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()

    t1 = time.time()
    stabilize(
        get_frame=lambda i: torch.from_numpy(frames[i]).float() / 255.0, n=n,
        put_frame=lambda i, t: out.write(to_u8(t)),
        get_guide=(lambda i: torch.from_numpy(guide[i]).float() / 255.0) if guide is not None else None,
        put_debug=(lambda i, t: dbg.write(to_u8(t.unsqueeze(-1).expand(-1, -1, 3)))) if dbg else None,
        radius=a.radius, strength=a.strength, detail_size=a.detail_size, protection=a.protection,
        keep_sharpness=a.keep_sharpness, flow_height=a.flow_height, device=a.device,
        progress=lambda i, m: print(f"\r{i}/{m}", end="", flush=True) if i % 10 == 0 or i == m else None,
    )
    out.close()
    if dbg:
        dbg.close()
    vram = f", peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if torch.cuda.is_available() else ""
    print(f"\nstabilized in {time.time() - t1:.1f}s, total {time.time() - t0:.1f}s{vram} -> {a.output}")


if __name__ == "__main__":
    main()
