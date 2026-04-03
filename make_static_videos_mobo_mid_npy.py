import os
import json
import argparse
from pathlib import Path

import cv2
import numpy as np

MASK_ID_TO_CATEGORY = {
    5:  ("pole",          "traffic_signs"),
    6:  ("traffic light", "traffic_signs"),
    7:  ("traffic sign",  "traffic_signs"),
    11: ("person",        "people"),
    12: ("rider",         "people"),
    13: ("car",           "vehicles"),
    14: ("truck",         "vehicles"),
    15: ("bus",           "vehicles"),
    16: ("train",         "vehicles"),
    17: ("motorcycle",    "people"),
    18: ("bicycle",       "people"),
}

MID_RGB = {
    "vehicles": (28, 105, 227),
    "people": (255, 0, 0),
    "traffic_signs": (222, 187, 25),
}

MID_ALPHA = 140


def build_colors():
    return {
        "vehicles": (*MID_RGB["vehicles"], MID_ALPHA),
        "people": (*MID_RGB["people"], MID_ALPHA),
        "traffic_signs": (*MID_RGB["traffic_signs"], MID_ALPHA),
    }


def render_static_from_mask(video_path: str, mask_path: str, output_path: str):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    colors = build_colors()
    visible_set = set(colors.keys())

    masks = np.load(mask_path, mmap_mode="r")
    if masks.ndim != 3:
        raise ValueError(f"Expected mask array shape [frames, H, W], got {masks.shape}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if masks.shape[1:] != (frame_height, frame_width):
        raise ValueError(
            f"Mask resolution {masks.shape[1:]} does not match video {(frame_height, frame_width)}"
        )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output file: {output_path}")

    total = min(frame_count, len(masks))

    for frame_idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break

        mask = masks[frame_idx]
        overlay_img = np.zeros_like(frame, dtype=np.uint8)
        alpha_u8 = np.zeros((frame_height, frame_width), dtype=np.uint8)

        for cls_id in np.unique(mask):
            cls_id_int = int(cls_id)
            if cls_id_int == 0:
                continue

            base, group = MASK_ID_TO_CATEGORY.get(cls_id_int, (None, None))

            if group in visible_set:
                cat_name = group
            elif base in visible_set:
                cat_name = base
            else:
                continue

            rgba = colors[cat_name]
            if rgba[3] <= 0:
                continue

            m = (mask == cls_id_int)
            overlay_img[m] = (rgba[2], rgba[1], rgba[0])  # RGB -> BGR
            alpha_u8[m] = int(rgba[3])

        if alpha_u8.any():
            a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
            frame = (
                overlay_img.astype(np.float32) * a
                + frame.astype(np.float32) * (1.0 - a)
            ).astype(np.uint8)

        out.write(frame)

        if (frame_idx + 1) % 50 == 0 or (frame_idx + 1) == total:
            print(f"[{Path(output_path).name}] frame {frame_idx + 1}/{total}", flush=True)

    cap.release()
    out.release()

    return {
        "output_path": output_path,
        "frames_written": total,
        "mid_rgb": MID_RGB,
        "mid_alpha": MID_ALPHA,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--mask_a", required=True)
    parser.add_argument("--mask_b", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    stem = Path(args.video).stem
    out_high = os.path.join(args.out_dir, f"{stem}_R_high.mp4")
    out_comp = os.path.join(args.out_dir, f"{stem}_R_competitor.mp4")

    print("Using MOBO midpoint RGB colors:")
    print(MID_RGB)
    print(f"Using midpoint alpha: {MID_ALPHA}")

    info_high = render_static_from_mask(args.video, args.mask_a, out_high)
    info_comp = render_static_from_mask(args.video, args.mask_b, out_comp)

    summary_path = os.path.join(args.out_dir, f"{stem}_mobo_midpoint_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "high": info_high,
                "competitor": info_comp,
            },
            f,
            indent=2,
        )

    print("\nDone.")
    print(f"High video:       {out_high}")
    print(f"Competitor video: {out_comp}")
    print(f"Summary:          {summary_path}")


if __name__ == "__main__":
    main()