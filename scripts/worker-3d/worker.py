#!/usr/bin/env python3
"""
Videepo Shared Pinned Linux GPU Worker CLI.
Subcommands:
  - health : Verify PyTorch CUDA/Blackwell readiness and installed pilot modules.
  - vda    : Run Video Depth Anything (Pilot 1) on an input video clip and emit float16 disparity .npy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def cmd_health(_args: argparse.Namespace) -> int:
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
    capability = ".".join(str(x) for x in torch.cuda.get_device_capability(0)) if cuda_ok else None
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
    vda_ok = False
    try:
        from video_depth_anything.video_depth import VideoDepthAnything  # noqa: F401
        vda_ok = True
    except Exception:
        vda_ok = False

    payload = {
        "ok": cuda_ok and vda_ok,
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "compute_capability": capability,
        "vram_total_gb": vram_gb,
        "pilots": {
            "vda": vda_ok,
        },
    }
    print(json.dumps(payload))
    return 0 if payload["ok"] else 1


def _read_video_rgb(video_path: Path) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {video_path}")
    frames = []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 16.0)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Input video contained 0 readable frames: {video_path}")
    return np.stack(frames, axis=0), fps


def cmd_vda(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    inp = Path(args.input)
    out = Path(args.output)
    ckpt = Path(args.checkpoint)
    if not inp.is_file():
        raise FileNotFoundError(f"Input video not found: {inp}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"VDA checkpoint not found: {ckpt}")

    encoder = str(args.encoder or "vits").strip().lower()
    if encoder not in MODEL_CONFIGS:
        raise ValueError(f"Unsupported encoder: {encoder}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA is not available inside videepo-3d-worker container")

    from video_depth_anything.video_depth import VideoDepthAnything

    frames, fps = _read_video_rgb(inp)
    t_load = time.perf_counter()

    model = VideoDepthAnything(**MODEL_CONFIGS[encoder], metric=False)
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    t_model = time.perf_counter()

    depths, _ = model.infer_video_depth(
        frames,
        target_fps=fps,
        input_size=int(args.input_size),
        device=device,
        fp32=bool(args.fp32),
    )
    t_infer = time.perf_counter()

    arr = np.asarray(depths, dtype=np.float16)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, out)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 2)
        if device == "cuda"
        else 0.0
    )
    summary = {
        "ok": True,
        "encoder": encoder,
        "frames": int(arr.shape[0]),
        "height": int(arr.shape[1]),
        "width": int(arr.shape[2]),
        "input_size": int(args.input_size),
        "fp32": bool(args.fp32),
        "device": device,
        "peak_vram_gb": peak_vram_gb,
        "load_video_sec": round(t_load - t0, 3),
        "load_model_sec": round(t_model - t_load, 3),
        "infer_sec": round(t_infer - t_model, 3),
        "total_sec": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(summary))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Videepo Shared 3D/Geometry GPU Worker")
    sub = parser.add_subparsers(dest="command", required=True)

    p_health = sub.add_parser("health", help="Check CUDA and installed pilot modules")
    p_health.set_defaults(func=cmd_health)

    p_vda = sub.add_parser("vda", help="Run Video Depth Anything temporal disparity estimation")
    p_vda.add_argument("--input", required=True, help="Path to input video file")
    p_vda.add_argument("--output", required=True, help="Path to output float16 .npy disparity stack")
    p_vda.add_argument("--checkpoint", required=True, help="Path to video_depth_anything_*.pth")
    p_vda.add_argument("--encoder", default="vits", choices=["vits", "vitb", "vitl"])
    p_vda.add_argument("--input-size", type=int, default=518)
    p_vda.add_argument("--fp32", action="store_true")
    p_vda.add_argument("--allow-cpu", action="store_true")
    p_vda.set_defaults(func=cmd_vda)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
