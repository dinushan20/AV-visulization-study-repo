#!/usr/bin/env python3
"""
Preprocess a huge segmentation JSON (often multiple GB) into a binary uint8 mask tensor
that can be memory-mapped at runtime.

Input JSON format expected (as used in this repo):
- Top-level is an array where each item is one frame mask.
- Each frame mask is either:
    * a nested list-of-lists (H x W) of class IDs, OR
    * a JSON-encoded string of such a list (rare, but handled)

Output:
- <segmentation>.mask_u8.npy  (shape: [num_frames, H, W], dtype=uint8)
- <segmentation>.mask_u8.meta.json  (metadata / sanity info)

Usage:
  python preprocess_segmentation_masks.py \
      --video static/orig_videos/morning_video_01.mp4 \
      --seg_json static/video_segmentation/A/morning_video_01.json

Notes:
- This does a full parse of the JSON ONCE (offline). Afterwards, your Flask app can load the
  .npy file via mmap_mode="r" and skip JSON parsing entirely.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Tuple

import cv2
import ijson
import numpy as np


def _video_info(video_path: str) -> Tuple[int, int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid video dimensions for: {video_path} (w={w}, h={h})")
    if n <= 0:
        # Some codecs don't report frame count reliably; we still can stream-write with a growing file,
        # but .npy memmap requires a fixed shape. In that case, fall back to counting JSON frames first.
        n = -1
    return n, h, w


def _count_json_frames(seg_json_path: str) -> int:
    # Slow, but only used when the video doesn't report frame count.
    count = 0
    with open(seg_json_path, "rb") as f:
        for _ in ijson.items(f, "item"):
            count += 1
    return count


def preprocess(seg_json: str, video: str, out_npy: str | None = None) -> Path:
    seg_json_path = Path(seg_json).resolve()
    video_path = Path(video).resolve()

    if not seg_json_path.exists():
        raise FileNotFoundError(seg_json_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    n_frames, h, w = _video_info(str(video_path))
    if n_frames == -1:
        n_frames = _count_json_frames(str(seg_json_path))

    if out_npy is None:
        out_path = seg_json_path.with_suffix("")  # remove .json
        out_npy_path = Path(str(out_path) + ".mask_u8.npy")
    else:
        out_npy_path = Path(out_npy).resolve()

    out_npy_path.parent.mkdir(parents=True, exist_ok=True)

    # Create a writable memmap .npy file (supports later np.load(mmap_mode="r"))
    mm = np.lib.format.open_memmap(
        str(out_npy_path),
        mode="w+",
        dtype=np.uint8,
        shape=(n_frames, h, w),
    )

    frames_written = 0
    first_frame_shape = None

    with open(seg_json_path, "rb") as f:
        for idx, item in enumerate(ijson.items(f, "item")):
            if idx >= n_frames:
                break

            if isinstance(item, str):
                item = json.loads(item)

            arr = np.asarray(item)
            if arr.ndim == 3:
                arr = np.squeeze(arr)

            if first_frame_shape is None:
                first_frame_shape = tuple(arr.shape)

            # Ensure correct size; nearest-neighbor keeps labels intact
            if arr.shape != (h, w):
                # cv2 wants (width, height)
                arr = cv2.resize(arr.astype(np.uint16), (w, h), interpolation=cv2.INTER_NEAREST)

            # Clip to [0,255] and store as uint8
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8, copy=False)
            mm[idx, :, :] = arr_u8
            frames_written += 1

    mm.flush()

    meta = {
        "seg_json": str(seg_json_path),
        "video": str(video_path),
        "json_size_bytes": seg_json_path.stat().st_size,
        "out_npy": str(out_npy_path),
        "dtype": "uint8",
        "shape": [int(n_frames), int(h), int(w)],
        "frames_written": int(frames_written),
        "first_frame_shape_in_json": list(first_frame_shape) if first_frame_shape else None,
    }
    meta_path = Path(str(out_npy_path) + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return out_npy_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to the original video file (.mp4)")
    ap.add_argument("--seg_json", required=True, help="Path to the segmentation JSON file (.json)")
    ap.add_argument("--out", default=None, help="Optional output .npy path. Default: next to seg_json.")
    args = ap.parse_args()

    out = preprocess(args.seg_json, args.video, args.out)
    print(f"OK: wrote {out}")


if __name__ == "__main__":
    main()
