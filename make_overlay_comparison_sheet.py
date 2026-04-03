import os
import argparse
from pathlib import Path

import cv2
import numpy as np

# Same mapping as your video_coloring.py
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

# MOBO midpoint displayed RGB values from your current main.py pipeline
MID_RGB = {
    "vehicles": (28, 105, 227),
    "people": (255, 0, 0),
    "traffic_signs": (222, 187, 25),
}

MID_ALPHA = 140

DEFAULT_TIMESTAMPS = [10, 21, 30, 35, 41, 46, 59]


def build_colors():
    return {
        "vehicles": (*MID_RGB["vehicles"], MID_ALPHA),
        "people": (*MID_RGB["people"], MID_ALPHA),
        "traffic_signs": (*MID_RGB["traffic_signs"], MID_ALPHA),
    }


def overlay_frame_from_mask(frame: np.ndarray, mask: np.ndarray, colors: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    overlay_img = np.zeros_like(frame, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    visible_set = set(colors.keys())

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

    return frame


def extract_overlay_frames(video_path: str, mask_path: str, timestamps_sec: list[int], out_dir: str, prefix: str):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    os.makedirs(out_dir, exist_ok=True)

    masks = np.load(mask_path, mmap_mode="r")
    if masks.ndim != 3:
        raise ValueError(f"Expected mask shape [frames, H, W], got {masks.shape}")

    colors = build_colors()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if masks.shape[1:] != (height, width):
        raise ValueError(
            f"Mask resolution {masks.shape[1:]} does not match video {(height, width)}"
        )

    frames_by_timestamp = {}

    for sec in timestamps_sec:
        frame_idx = int(round(sec * fps))

        if frame_idx >= frame_count:
            print(f"[warning] timestamp {sec}s -> frame {frame_idx} exceeds video length, skipping")
            continue
        if frame_idx >= len(masks):
            print(f"[warning] timestamp {sec}s -> frame {frame_idx} exceeds mask length, skipping")
            continue

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            print(f"[warning] failed reading frame at {sec}s (frame {frame_idx})")
            continue

        mask = masks[frame_idx]
        overlay_frame = overlay_frame_from_mask(frame, mask, colors)

        out_path = os.path.join(out_dir, f"{prefix}_{sec:02d}s.png")
        cv2.imwrite(out_path, overlay_frame)
        frames_by_timestamp[sec] = overlay_frame

        print(f"[{prefix}] saved {out_path}")

    cap.release()
    return frames_by_timestamp


def add_top_label(img: np.ndarray, text: str, label_height: int = 50) -> np.ndarray:
    h, w = img.shape[:2]
    canvas = np.full((h + label_height, w, 3), 255, dtype=np.uint8)
    canvas[label_height:, :, :] = img

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    color = (0, 0, 0)

    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    x = max(10, (w - text_size[0]) // 2)
    y = 32
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    return canvas


def add_left_label(img: np.ndarray, text: str, label_width: int = 170) -> np.ndarray:
    h, w = img.shape[:2]
    canvas = np.full((h, w + label_width, 3), 255, dtype=np.uint8)
    canvas[:, label_width:, :] = img

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.9
    thickness = 2
    color = (0, 0, 0)

    text_size = cv2.getTextSize(text, font, scale, thickness)[0]
    x = max(10, (label_width - text_size[0]) // 2)
    y = max(30, h // 2)
    cv2.putText(canvas, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    return canvas


def resize_same_height(images: list[np.ndarray], target_height: int):
    resized = []
    for img in images:
        h, w = img.shape[:2]
        new_w = int(round(w * (target_height / h)))
        resized.append(cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA))
    return resized


def build_comparison_sheet(
    frames_a: dict,
    frames_b: dict,
    timestamps_sec: list[int],
    output_path: str,
    row1_label: str = "High / Model A",
    row2_label: str = "Competitor / Model B",
    tile_height: int = 220,
    gap: int = 8,
):
    available_times = [t for t in timestamps_sec if t in frames_a and t in frames_b]
    if not available_times:
        raise RuntimeError("No common timestamps were successfully extracted for both models.")

    row1_imgs = [add_top_label(frames_a[t], f"{t}s") for t in available_times]
    row2_imgs = [add_top_label(frames_b[t], f"{t}s") for t in available_times]

    row1_imgs = resize_same_height(row1_imgs, tile_height + 50)
    row2_imgs = resize_same_height(row2_imgs, tile_height + 50)

    max_h = max(img.shape[0] for img in row1_imgs + row2_imgs)
    row1_imgs = resize_same_height(row1_imgs, max_h)
    row2_imgs = resize_same_height(row2_imgs, max_h)

    def concat_row(imgs):
        pieces = []
        for i, img in enumerate(imgs):
            pieces.append(img)
            if i < len(imgs) - 1:
                pieces.append(np.full((img.shape[0], gap, 3), 255, dtype=np.uint8))
        return np.concatenate(pieces, axis=1)

    row1 = concat_row(row1_imgs)
    row2 = concat_row(row2_imgs)

    row1 = add_left_label(row1, row1_label)
    row2 = add_left_label(row2, row2_label)

    separator = np.full((20, row1.shape[1], 3), 255, dtype=np.uint8)
    sheet = np.concatenate([row1, separator, row2], axis=0)

    cv2.imwrite(output_path, sheet)
    print(f"[sheet] saved {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to original video")
    parser.add_argument("--mask_a", required=True, help="Path to model A .mask_u8.npy")
    parser.add_argument("--mask_b", required=True, help="Path to model B .mask_u8.npy")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument(
        "--timestamps",
        nargs="*",
        type=int,
        default=DEFAULT_TIMESTAMPS,
        help="Timestamps in seconds, e.g. --timestamps 10 21 30 35 41 46 59",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Using MOBO midpoint RGB colors:")
    print(MID_RGB)
    print(f"Using midpoint alpha: {MID_ALPHA}")
    print(f"Timestamps: {args.timestamps}")

    frames_a = extract_overlay_frames(
        video_path=args.video,
        mask_path=args.mask_a,
        timestamps_sec=args.timestamps,
        out_dir=args.out_dir,
        prefix="A_high",
    )

    frames_b = extract_overlay_frames(
        video_path=args.video,
        mask_path=args.mask_b,
        timestamps_sec=args.timestamps,
        out_dir=args.out_dir,
        prefix="B_competitor",
    )

    stem = Path(args.video).stem
    sheet_path = os.path.join(args.out_dir, f"{stem}_comparison_sheet.png")

    build_comparison_sheet(
        frames_a=frames_a,
        frames_b=frames_b,
        timestamps_sec=args.timestamps,
        output_path=sheet_path,
        row1_label="High / Model A",
        row2_label="Competitor / Model B",
    )

    print("\nDone.")
    print(f"Comparison sheet: {sheet_path}")


if __name__ == "__main__":
    main()