# SPDX-License-Identifier: Apache-2.0
# This file is a modified port of code from NVlabs/Sana (Copyright NVIDIA Corporation and the Sana authors),
# models/Open-H3-Regenerate-2K/IC at commit 1e3c9c27ce56ca03b203cff9f63bed225a1599cd, released under the
# Apache License 2.0 (see nodes/openh3_ic/LICENSE and THIRD_PARTY_LICENSES). Changes: rewritten as ComfyUI nodes on
# top of ComfyUI's MiniMax-H3 model (LoRA key mapping, sampler hooks, file I/O); see the docstring below.
"""Open-H3-Regenerate-2K-IC in ComfyUI: a port of NVlabs/Sana `models/Open-H3-Regenerate-2K/IC` (commit 1e3c9c27).

Each node names the official file it follows.  What the port takes from ComfyUI core unchanged: the Ref2VA packed
sequence [text | reference video rows | audio rows | target video rows], the 0.999 / 0.001 reference rows at
timestep max(1 - sigma, 0.999), the Qwen3-VL presentation of <Video 1> (2 fps frame pairs with timestamps), the H3 VAE
and the 3D-conv latent upscaler.  What it adds: the official draft reader, the task prompt, the HyperFlow two-time
embedding, the Sharp AdaLN curve branches on an unpruned base, the IC LoRA in its Diffusers layout, the pinned silent
audio rows, the HyperFlow sigma grids and the official H.264 writer.
"""
import json
import logging
import math
import os
import re
import shutil
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

import comfy.lora
import comfy.model_management
import comfy.model_prefetch
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.utils
import folder_paths

from ..._paths import readable_path, writable_path

LOG = logging.getLogger("OpenH3IC")
PREFIX = "diffusion_model."
A, B = ".lora_A.weight", ".lora_B.weight"

# ---------------------------------------------------------------------------------------------------------------------
# media.py
# ---------------------------------------------------------------------------------------------------------------------
FRAMES = 124
MIN_REAL = 113


def _cover(x, height, width):
    h, w = x.shape[-2:]
    if (h, w) == (height, width):
        return x
    scale = max(height / h, width / w)
    sh, sw = max(height, round(h * scale)), max(width, round(w * scale))
    x = F.interpolate(x, size=(sh, sw), mode="bilinear", align_corners=False, antialias=scale < 1)
    i, j = (sh - height) // 2, (sw - width) // 2
    return x[..., i:i + height, j:j + width]


def read_draft(path, height, width):
    """media.read_draft: -> float [124, 3, height, width] in [0, 1], number of real frames, source fps."""
    import av
    out = torch.empty((FRAMES, 3, height, width), dtype=torch.float32)
    valid = 0
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_type = "AUTO"
        fps = float(stream.average_rate or 24.)
        wanted = [int(i * fps / 24.) for i in range(FRAMES)]
        for index, frame in enumerate(video.decode(stream)):
            if index < wanted[valid]:
                continue
            x = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)[None].float() / 255.
            x = _cover(x, height, width)
            while valid < FRAMES and wanted[valid] == index:
                out[valid] = x[0]
                valid += 1
            if valid == FRAMES:
                break
    if valid < MIN_REAL:
        raise ValueError(f"{path}: {valid} frames at 24 fps; the model needs at least {MIN_REAL} (about 4.7 s)")
    out[valid:] = out[valid - 1]
    return out.clamp(0, 1), valid, fps


def write_video(frames, path, audio_from=None, crf=12):
    """media.write_video: uint8 [T, H, W, 3] -> H.264 at 24 fps with the first audio stream of `audio_from`."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    t, h, w, _ = frames.shape
    cmd = [ffmpeg, "-nostdin", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24",
           "-i", "-"]
    if audio_from:
        # deviation from media.py: `-t` instead of `-shortest`, so a draft whose audio track is a little shorter
        # than its video does not cost the result its last frame; the audio is still cut to the video
        cmd += ["-i", str(audio_from), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-t", f"{t / 24:.6f}"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


class OpenH3ICLoadDraft:
    """The official draft reader: 124 frames picked at 24 fps, cover-resize and centre-crop to the LQ canvas."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "path": ("STRING", {"default": ""}),
            "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
            "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
        }}

    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("frames", "real_frames", "path")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, path, width, height):
        path = readable_path(path)
        pixels, real, fps = read_draft(path, height, width)
        LOG.info("draft %s: %d real frames at 24 fps (source %.2f fps)", path, real, fps)
        return (pixels.permute(0, 2, 3, 1).contiguous(), real, path)


# ---------------------------------------------------------------------------------------------------------------------
# encode.py (prompt)
# ---------------------------------------------------------------------------------------------------------------------
TASK = ("Enhance <Video 1> into a high-quality version of the same video. "
        "Preserve the scene, objects, camera motion, timing, and composition of every frame. "
        "Restore fine details and remove degradation. Do not continue or change the scene.")


class OpenH3ICPrompt:
    """TASK + "\\n\\nScene description: " + caption (the prompt the draft was generated from; may be empty)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"caption": ("STRING", {"default": "", "multiline": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, caption):
        return (TASK + "\n\nScene description: " + (caption or ""),)


# ---------------------------------------------------------------------------------------------------------------------
# hyperflow.py, sharp.py, lora.py
# ---------------------------------------------------------------------------------------------------------------------
def _lora_path(name):
    path = folder_paths.get_full_path("loras", name)
    if path is None:
        raise FileNotFoundError(f"'{name}' was not found in the ComfyUI loras folder")
    return path


def _target(module, inner):
    """Diffusers module name -> (ComfyUI weight key or (key, row slice), reorder for the B rows)."""
    name = module.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    if name.startswith("transformer_blocks."):
        name = "blocks." + name[len("transformer_blocks."):]
    if name == "norm_out.linear":
        name = "final_layer.adaln_proj.linear"
    name = name.replace("time_embedder.linear_1", "time_embedder.proj_in").replace("time_embedder.linear_2", "time_embedder.proj_out")
    name = name.replace(".attn.to_out.0", ".attn.out_proj")
    for index, tag in enumerate(("to_q", "to_k", "to_v")):
        if name.endswith(".attn." + tag):   # ComfyUI fuses q, k, v into qkv_proj, in that row order (sharp.py)
            return (PREFIX + name[:-len(tag)] + "qkv_proj.weight", (0, index * inner, inner)), None
    if name.endswith(".ff.net.0.proj"):     # Diffusers rows [value, gate] -> ComfyUI mlp.fc1 rows [gate, value] (sharp.py)
        return PREFIX + name[:-len(".ff.net.0.proj")] + ".mlp.fc1.weight", "swap_halves"
    if name.endswith(".ff.net.2"):
        return PREFIX + name[:-len(".ff.net.2")] + ".mlp.fc2.weight", None
    return PREFIX + name + ".weight", None


def _diffusers_patches(state, model_sd, inner, scale, tag, skip=()):
    """LoRA pairs `transformer.<module>.lora_{A,B}.weight` -> ComfyUI patches.  delta = scale * B @ A."""
    roots = sorted(k[:-len(A)] for k in state if k.endswith(A))
    lora, key_map = {}, {}
    for root in roots:
        module = root[len("transformer."):]
        if module.startswith(skip):
            continue
        a, b = state[root + A], state[root + B]
        target, reorder = _target(module, inner)
        key = target if isinstance(target, str) else target[0]
        if key not in model_sd:
            raise KeyError(f"{tag}: {module} -> {key} is not a weight of this model")
        rows = model_sd[key].shape[0] if isinstance(target, str) else target[1][2]
        if (b.shape[0], a.shape[1]) != (rows, model_sd[key].shape[1]):
            raise ValueError(f"{tag}: {module} delta {(b.shape[0], a.shape[1])} does not fit {key} {tuple(model_sd[key].shape)}")
        if reorder == "swap_halves":
            value, gate = b.chunk(2, dim=0)
            b = torch.cat([gate, value], dim=0)
        if scale != 1.0:
            b = b.float() * scale
        uid = f"{tag}.{module}"
        lora[uid + A], lora[uid + B] = a, b.contiguous()
        key_map[uid] = target
    return lora, key_map


def _add(model, lora, key_map, strength, tag):
    patches = comfy.lora.load_lora(lora, key_map, log_missing=True)
    if len(patches) != len(key_map):
        raise RuntimeError(f"{tag}: {len(patches)} of {len(key_map)} adapters were understood by the LoRA loader")
    applied = model.add_patches(patches, strength)
    if len(applied) != len(key_map):
        raise RuntimeError(f"{tag}: {len(applied)} of {len(key_map)} adapters found their weight")
    return len(applied)


class EndpointEmbedder(torch.nn.Module):
    """A copy of the base time embedder (before any LoRA) with the `endpoint_time_embedder.*` LoRA merged."""

    def __init__(self, w_in, b_in, w_out, b_out):
        super().__init__()
        self.freq_dim = w_in.shape[1]
        self.proj_in = torch.nn.Linear(w_in.shape[1], w_in.shape[0])
        self.proj_out = torch.nn.Linear(w_out.shape[1], w_out.shape[0])
        with torch.no_grad():
            self.proj_in.weight.copy_(w_in), self.proj_in.bias.copy_(b_in)
            self.proj_out.weight.copy_(w_out), self.proj_out.bias.copy_(b_out)
        self.requires_grad_(False)

    def forward(self, t):   # as comfy.ldm.minimax.model.TimeEmbedder
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(F.silu(self.proj_in(emb)))


def _base_tensor(model, key):
    """A weight of the model as the checkpoint ships it (FP32, CPU), not touched by any patch."""
    init = getattr(model, "cached_patcher_init", None)
    path = init[1][0] if init and len(init) > 1 and init[1] and isinstance(init[1][0], str) else None
    name = key[len(PREFIX):]
    if path and os.path.isfile(path):
        # plain byte-range read: mapping a 34 GB checkpoint a second time can exhaust the Windows commit limit
        import struct
        dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
        with open(path, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            for candidate in (name, key, "model." + key):
                if candidate in header:
                    info = header[candidate]
                    if info["dtype"] not in dtypes:
                        raise TypeError(f"{candidate} is stored quantized ({info['dtype']})")
                    start, end = info["data_offsets"]
                    f.seek(8 + n + start)
                    data = bytearray(f.read(end - start))
                    return torch.frombuffer(data, dtype=dtypes[info["dtype"]]).reshape(info["shape"]).float().clone()
    backup = model.backup.get(key)
    tensor = backup.weight if backup is not None else comfy.utils.get_attr(model.model, key)
    if type(tensor).__name__ == "QuantizedTensor" or not tensor.is_floating_point():
        raise TypeError(f"{key} is quantized; cannot copy the time embedder")
    return tensor.detach().float().cpu().clone()


class Runtime:
    """What one transformer call needs on top of the patched weights: the two-time embedding and the Sharp curves."""

    def __init__(self, endpoint, gate, table, curves, strength):
        self.endpoint, self.gate = endpoint, float(gate)
        self.table, self.curves, self.strength = table, curves, float(strength)
        self.cache = {}
        self.calls = []   # (sigma, sigma_next, t rows, r rows) of the last sampling run, for the port's log

    def deltas(self, t):
        key = tuple(round(v, 9) for v in t.tolist())
        if key not in self.cache:
            # sharp.CurveContext.pre + CurveLinear: strength * B(A(curve(t))), the curve interpolated at t
            tc = t.detach().float().cpu()
            assert tc.min() >= 0 and tc.max() <= 1
            pos = tc * (len(self.table) - 1)
            lo = pos.floor().long().clamp(max=len(self.table) - 2)
            coords = torch.lerp(self.table[lo], self.table[lo + 1], (pos - lo).unsqueeze(-1))
            self.cache = {key: torch.stack([self.strength * F.linear(F.linear(coords, a), b) for a, b in self.curves])}
        return self.cache[key]

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        net = executor.class_obj
        sigmas = transformer_options.get("sample_sigmas")
        if sigmas is None:
            raise RuntimeError("HyperFlow needs the sampler's sigma schedule (sample_sigmas)")
        # the model's own t of the generated rows (comfy.ldm.minimax.model._forward)
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        sigma = float(sigma_v)
        sched = sigmas.detach().float().cpu()
        i = int((sched - sigma).abs().argmin())
        if abs(float(sched[i]) - sigma) > 1e-4 or i + 1 >= len(sched):
            raise RuntimeError(f"sigma {sigma} is not a step start of the schedule {sched.tolist()} (use the euler sampler)")
        r_gen = 1.0 - float(sched[i + 1])     # hyperflow.endpoints: generated rows aim at 1 - sigma_next
        state = {"deltas": None}
        runtime = self

        def time_hook(module, args, output):
            with comfy.model_prefetch.pause_malloc_graph():
                t = args[0].float()
                gen = (t - t_v).abs() <= 1e-6
                if int(gen.sum()) != 1:
                    raise RuntimeError(f"expected one generated timestep row, got {t.tolist()} for t={t_v}")
                r = t.clone()
                r[gen] = r_gen            # every other row (reference 0.999, audio 1) keeps r = t
                runtime.endpoint.to(t.device)
                t_emb = output.float()
                out = t_emb + runtime.gate * (runtime.endpoint(r) - t_emb)
                if runtime.curves:
                    state["deltas"] = runtime.deltas(t).to(t.device)   # the curve takes t, not r
                runtime.calls.append((sigma, 1.0 - r_gen, t.tolist(), r.tolist()))
                return out.to(output.dtype)

        def curve_hook(index):
            def hook(module, args, output):
                with comfy.model_prefetch.pause_malloc_graph():
                    delta = state["deltas"][index]
                    if delta.shape != output.shape:
                        raise RuntimeError(f"Sharp curve {index}: {tuple(delta.shape)} vs {tuple(output.shape)}")
                    return output + delta.to(output.dtype)
            return hook

        handles = [net.time_embedder.register_forward_hook(time_hook)]
        if self.curves:
            handles += [block.adaln_proj.linear.register_forward_hook(curve_hook(n)) for n, block in enumerate(net.blocks)]
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            for handle in handles:
                handle.remove()


class OpenH3ICApplyAdapters:
    """infer.py stage 2 on an unpruned Ref2VA model: HyperFlow 8-step (merged, with its two-time embedder), then
    LMS Sharp (merged at `sharp`, plus its 50 AdaLN curve branches), then the IC LoRA (rank 384, scale 1)."""

    @classmethod
    def INPUT_TYPES(cls):
        loras = folder_paths.get_filename_list("loras")
        return {"required": {
            "model": ("MODEL",),
            "hyperflow": (loras,),
            "sharp_lora": (loras,),
            "sharp": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
            "sharp_curve": ("STRING", {"default": "open_h3_ic/lms_curve.bin"}),
            "ic_lora": (loras,),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, model, hyperflow, sharp_lora, sharp, sharp_curve, ic_lora):
        net = model.model.diffusion_model
        if getattr(net, "use_adaln_curves", False) or not hasattr(net, "time_embedder"):
            raise ValueError("Open-H3 IC needs the unpruned Ref2VA model: this checkpoint has no time embedder "
                             "(pruned, curve-form), which HyperFlow's two-time embedding relies on")
        m = model.clone()
        model_sd = model.model.state_dict()
        inner = net.blocks[0].attn.heads * net.blocks[0].attn.head_dim
        report = {}

        # 1. HyperFlow (hyperflow.install)
        path = _lora_path(hyperflow)
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if meta.get("hyperflow") != "true":
            raise ValueError(f"{hyperflow} is not a HyperFlow weights file (official layout with its header)")
        state = load_file(path, device="cpu")
        rank = int(meta["lora_rank"])
        scale = float(meta["lora_alpha"]) / rank
        assert all(state[k].shape[0] == rank for k in state if k.endswith(A))
        lora, key_map = _diffusers_patches(state, model_sd, inner, scale, "hyperflow", skip=("endpoint_time_embedder.",))
        report["hyperflow_linears"] = _add(m, lora, key_map, 1.0, "hyperflow")
        ep = {}
        for n, name in ((1, "proj_in"), (2, "proj_out")):
            root = f"transformer.endpoint_time_embedder.linear_{n}"
            w = _base_tensor(model, f"{PREFIX}time_embedder.{name}.weight")
            ep[name] = (w + scale * (state[root + B].float() @ state[root + A].float()),
                        _base_tensor(model, f"{PREFIX}time_embedder.{name}.bias"))
        endpoint = EndpointEmbedder(*ep["proj_in"], *ep["proj_out"])
        report["hyperflow_linears"] += 2
        report["hyperflow_gate"] = float(meta["hyperflow_gate"])
        del state, lora

        # 2. LMS Sharp (sharp.install); its file is already in ComfyUI's layout
        curves, table = [], None
        if sharp:
            raw = load_file(_lora_path(sharp_lora), device="cpu")
            roots = sorted(k[:-len(A)] for k in raw if k.endswith(A))
            assert set(raw) == {r + s for r in roots for s in (A, B)}
            lora, key_map, curve = {}, {}, {}
            for root in roots:
                a, b = raw[root + A].float(), raw[root + B].float()
                if ".adaln_proj.linear" in root and a.shape[1] == 8:
                    curve[int(re.match(r"diffusion_model\.blocks\.(\d+)\.adaln_proj\.linear$", root)[1])] = (a, b)
                    continue
                key = root + ".weight"
                if key not in model_sd or (b.shape[0], a.shape[1]) != tuple(model_sd[key].shape):
                    raise ValueError(f"sharp: {root} does not fit this model")
                lora[root + A], lora[root + B] = a, b    # W += strength * B @ A, no alpha factor
                key_map[root] = key
            assert sorted(curve) == list(range(len(net.blocks))) == list(range(50)), sorted(curve)
            report["sharp_linears"] = _add(m, lora, key_map, float(sharp), "sharp")
            curves = [curve[n] for n in range(50)]
            for n, (a, b) in enumerate(curves):
                assert b.shape[0] == net.blocks[n].adaln_proj.linear.weight.shape[0]
            data = open(_lora_path(sharp_curve), "rb").read()
            table = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(1025, 8).clone()
            report["sharp_curves"] = len(curves)
            del raw, lora
        report["sharp"] = float(sharp)

        # 3. IC LoRA (lora.install): alpha = rank = 384, scale 1
        state = load_file(_lora_path(ic_lora), device="cpu")
        roots = sorted(k[:-len(A)] for k in state if k.endswith(A))
        assert len(roots) == 312 and set(state) == {r + s for r in roots for s in (A, B)}, len(roots)
        lora, key_map = _diffusers_patches(state, model_sd, inner, 384. / state[roots[0] + A].shape[0], "ic")
        report["ic_linears"] = _add(m, lora, key_map, 1.0, "ic")
        del state, lora

        runtime = Runtime(endpoint, meta["hyperflow_gate"], table, curves, sharp)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "openh3_ic", runtime.wrapper)
        m.model_options.setdefault("openh3_ic", {})["runtime"] = runtime
        text = json.dumps(report)
        LOG.info("adapters: %s", text)
        return (m, text)


def hyperflow_grid(name):
    """hyperflow.sigmas: the 9-point raw grid of the file header, shifted with the video shift (12)."""
    with safe_open(_lora_path(name), framework="pt", device="cpu") as f:
        meta = f.metadata()
    raw = torch.tensor(json.loads(meta["hyperflow_sigmas"]), dtype=torch.float32)
    shift = float(meta["hyperflow_video_shift"])
    return [float(s) for s in shift * raw / (1. + (shift - 1.) * raw)]


class OpenH3ICSigmas:
    """infer.sigmas_for: hf8 = the full HyperFlow grid, up3 / up4 = its last 3 / 4 steps."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"hyperflow": (folder_paths.get_filename_list("loras"),),
                             "sampler": (["up3", "up4", "hf8"],)}}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, hyperflow, sampler):
        grid = hyperflow_grid(hyperflow)
        if sampler != "hf8":
            grid = grid[8 - int(sampler[2:]):]
        LOG.info("sigmas %s: %s", sampler, [round(s, 6) for s in grid])
        return (torch.tensor(grid, dtype=torch.float32),)


# ---------------------------------------------------------------------------------------------------------------------
# layout.py (audio rows)
# ---------------------------------------------------------------------------------------------------------------------
class OpenH3ICComposeLatent:
    """Target latent for the sampler: the start video latent plus the fixed silence latent, the audio masked out of
    the denoising so its rows stay clean at timestep 1 (layout.row_timesteps: audio_timestep = 1)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"video": ("LATENT",),
                             "silence": ("STRING", {"default": "open_h3_ic/silence_audio_124f.safetensors"})}}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "run"
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, video, silence):
        samples = video["samples"]
        v = samples.tensors[0] if samples.is_nested else samples
        audio = load_file(_lora_path(silence), device="cpu")["audio_latents"].float()   # [2, 32, A]
        assert audio.ndim == 3 and audio.shape[:2] == (2, 32), tuple(audio.shape)
        frames = sum((1, 4, 4, 4, 4)[k % 5] for k in range(v.shape[2]))
        if audio.shape[-1] != round(frames / 24 * 40):
            raise ValueError(f"the silence latent has {audio.shape[-1]} frames, a {frames}-frame clip needs {round(frames / 24 * 40)}")
        a = audio.permute(1, 0, 2)[None].to(v.device).contiguous()                       # ComfyUI: [1, 32, 2, A]
        masks = (torch.ones((1, 1) + tuple(v.shape[2:])), torch.zeros((1, 1) + tuple(a.shape[2:])))
        return ({"samples": comfy.nested_tensor.NestedTensor((v.float(), a)),
                 "noise_mask": comfy.nested_tensor.NestedTensor(masks)},)


# ---------------------------------------------------------------------------------------------------------------------
# infer.py stage 4 (cut to the draft's length, keep the centre rows, H.264 crf 12 with the draft's audio)
# ---------------------------------------------------------------------------------------------------------------------
class OpenH3ICSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "output_path": ("STRING", {"default": ""}),
            "real_frames": ("INT", {"default": 124, "min": 1, "max": 100000}),
            "keep_rows": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "0 keeps every row; 1080 for 1080p"}),
            "crf": ("INT", {"default": 12, "min": 0, "max": 51}),
        }, "optional": {"audio_from": ("STRING", {"default": "", "forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, images, output_path, real_frames, keep_rows, crf, audio_from=""):
        output_path = writable_path(output_path)
        if audio_from:
            audio_from = readable_path(audio_from)
        if os.path.exists(output_path):
            raise FileExistsError(f"{output_path} exists; choose another name")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        frames = images[:real_frames, ..., :3]
        if keep_rows and keep_rows < frames.shape[1]:
            top = (frames.shape[1] - keep_rows) // 2
            frames = frames[:, top:top + keep_rows]
        out = torch.cat([(frames[t:t + 8].clamp(0, 1) * 255).round().byte() for t in range(0, frames.shape[0], 8)]).cpu().numpy()
        write_video(out, output_path, audio_from=audio_from or None, crf=crf)
        LOG.info("wrote %s: %dx%d, %d frames", output_path, out.shape[2], out.shape[1], out.shape[0])
        return {"ui": {"text": [output_path]}, "result": (output_path,)}


class OpenH3ICRunLog:
    """Writes what the sampler really did (sigma, endpoint and timestep rows of every transformer call) next to the
    result; wire `after` to the sampler output so it runs once sampling is over."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "after": ("LATENT",), "report": ("STRING", {"forceInput": True}),
                             "log_path": ("STRING", {"default": ""})}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "Mickmumpitz/Upscale/Open-H3 IC"

    def run(self, model, after, report, log_path):
        runtime = model.model_options["openh3_ic"]["runtime"]
        calls = [dict(sigma=s, sigma_next=n, t_rows=t, r_rows=r) for s, n, t, r in runtime.calls]
        runtime.calls = []
        shapes = [list(x.shape) for x in after["samples"].unbind()] if after["samples"].is_nested else [list(after["samples"].shape)]
        data = dict(adapters=json.loads(report), transformer_calls=calls, latent_shapes=shapes)
        log_path = writable_path(log_path)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(data, f, indent=1)
        LOG.info("run log: %s", json.dumps(calls))
        return {"ui": {"text": [log_path]}}


# Node IDs with the pack prefix, so they cannot collide with a stand-alone ComfyUI-OpenH3-IC install.
NODE_CLASS_MAPPINGS = {
    "MickmumpitzOpenH3ICLoadDraft": OpenH3ICLoadDraft,
    "MickmumpitzOpenH3ICPrompt": OpenH3ICPrompt,
    "MickmumpitzOpenH3ICApplyAdapters": OpenH3ICApplyAdapters,
    "MickmumpitzOpenH3ICSigmas": OpenH3ICSigmas,
    "MickmumpitzOpenH3ICComposeLatent": OpenH3ICComposeLatent,
    "MickmumpitzOpenH3ICSaveVideo": OpenH3ICSaveVideo,
    "MickmumpitzOpenH3ICRunLog": OpenH3ICRunLog,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "MickmumpitzOpenH3ICLoadDraft": "Open-H3 IC · Load Draft (official reader)",
    "MickmumpitzOpenH3ICPrompt": "Open-H3 IC · Official Prompt",
    "MickmumpitzOpenH3ICApplyAdapters": "Open-H3 IC · HyperFlow + Sharp + IC LoRA",
    "MickmumpitzOpenH3ICSigmas": "Open-H3 IC · Sigma Grid",
    "MickmumpitzOpenH3ICComposeLatent": "Open-H3 IC · Compose Target Latent (silent audio pinned)",
    "MickmumpitzOpenH3ICSaveVideo": "Open-H3 IC · Save Video (official writer)",
    "MickmumpitzOpenH3ICRunLog": "Open-H3 IC · Run Log",
}
