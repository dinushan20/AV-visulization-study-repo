import argparse
import colorsys
import json
import os

import cv2
import ijson
import numpy as np

# Import helpers/constants from your existing overlay code
from video_coloring import get_category_colors, MASK_ID_TO_CATEGORY


VISIBLE_CATS = ["vehicles", "people", "traffic_signs"]


def hsl_hue_to_rgb255(hue_deg: float) -> tuple[int, int, int]:
    # Matches your main.py idea: L=0.5, S=1.0 (i.e., L=50, S=100)
    h = (hue_deg % 360.0) / 360.0
    r, g, b = colorsys.hls_to_rgb(h, 0.5, 1.0)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def alpha_to_u8(alpha: float) -> int:
    alpha = max(0.0, min(1.0, float(alpha)))
    return int(round(alpha * 255))


def load_json_item_at(json_path: str, index: int):
    with open(json_path, "r", encoding="utf-8") as f:
        for i, item in enumerate(ijson.items(f, "item")):
            if i == index:
                if isinstance(item, str):
                    return json.loads(item)
                return item
    raise IndexError(f"JSON ended before index={index} ({json_path})")


def grab_frame(video_path: str, t_sec: float) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Cannot read frame at t={t_sec}s from {video_path}")
    return frame


def apply_overlay_one_frame(
    frame_bgr: np.ndarray,
    seg_frame,
    category_colors_map,  # (r,g,b)->name, for polygon JSON
    rgba_by_cat: dict[str, tuple[int, int, int, int]],
    a_cut_u8: int,
    use_a_cut: bool,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    overlay_img = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    def a_after_cut(a: int) -> int:
        if not use_a_cut:
            return a
        return a if a >= a_cut_u8 else 0

    # --- polygon JSON path ---
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        for poly in seg_frame.get("polygons", []):
            pen = poly.get("properties", {}).get("pen", {})
            key = (pen.get("r"), pen.get("g"), pen.get("b"))
            if key not in category_colors_map:
                continue

            cat = category_colors_map[key]
            if cat not in rgba_by_cat:
                continue

            r, g, b, a = rgba_by_cat[cat]
            a = a_after_cut(a)
            if a <= 0:
                continue

            pts = poly.get("polygon")
            if not pts or len(pts) < 3:
                continue

            points = np.array([(p["x"], p["y"]) for p in pts], dtype=np.int32)
            cv2.fillPoly(overlay_img, [points], (b, g, r))
            cv2.fillPoly(alpha_u8, [points], int(a))

        if alpha_u8.any():
            a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
            out = (overlay_img.astype(np.float32) * a +
                   frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
            return out

        return frame_bgr

    # --- mask JSON path ---
    mask = np.array(seg_frame, dtype=np.int32)
    if mask.ndim == 3:
        mask = np.squeeze(mask)

    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

    visible_set = set(rgba_by_cat.keys())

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

        r, g, b, a = rgba_by_cat[cat_name]
        a = a_after_cut(a)
        if a <= 0:
            continue

        m = (mask == cls_id_int)
        overlay_img[m] = (b, g, r)
        alpha_u8[m] = int(a)

    if alpha_u8.any():
        a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
        out = (overlay_img.astype(np.float32) * a +
               frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
        return out

    return frame_bgr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to the original .mp4")
    ap.add_argument("--t", type=float, default=3.0, help="Timestamp (seconds) for the screenshot frame")
    ap.add_argument("--seg_root", default="static/video_segmentation", help="Root dir containing A/B/C subfolders")
    ap.add_argument("--models", nargs="+", default=["A", "B", "C"], help="Models to include (e.g., A B C)")
    ap.add_argument("--alphas", nargs="+", type=float, default=[1.0, 0.5, 0.12, 0.10, 0.08],
                    help="Alpha levels to test")
    ap.add_argument("--use_a_cut", action="store_true", help="Enable alpha cut-off behavior")
    ap.add_argument("--a_cut", type=float, default=0.10,
                    help="Cut threshold in alpha units (0..1). Example: 0.12 means below 0.12 becomes 0 if --use_a_cut")
    ap.add_argument("--hue_vehicles", type=float, default=252.0)
    ap.add_argument("--hue_people", type=float, default=0.0)
    ap.add_argument("--hue_traffic_signs", type=float, default=60.0)
    ap.add_argument("--out", default="hsl_alpha_grid.png", help="Output PNG filename")
    args = ap.parse_args()

    # Get mapping + bounds from your existing config
    category_colors_map, combined_categories, visible_cats_from_json, all_color_keys, bounds = get_category_colors()

    # Force the 3 categories we care about for this test grid
    visible_cats = ["vehicles", "people", "traffic_signs"]


    # Prepare base frame from the original video
    frame_bgr = grab_frame(args.video, args.t)

    # Precompute RGB hues (HSL -> RGB)
    hv = hsl_hue_to_rgb255(args.hue_vehicles)
    hp = hsl_hue_to_rgb255(args.hue_people)
    hs = hsl_hue_to_rgb255(args.hue_traffic_signs)

    # a_cut in u8
    a_cut_u8 = alpha_to_u8(args.a_cut)

    # Build grid rows (one per model) and columns (one per alpha)
    rows = []
    video_stem = os.path.splitext(os.path.basename(args.video))[0]

    for m in args.models:
        json_path = os.path.join(args.seg_root, m, f"{video_stem}.json")

        # Load the segmentation item at the video frame index corresponding to timestamp.
        # We estimate frame index by reading FPS from the video.
        cap = cv2.VideoCapture(args.video)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        frame_idx = int(round(args.t * fps))

        seg_frame = load_json_item_at(json_path, frame_idx)

        cols = []
        for a in args.alphas:
            rgba_by_cat = {
                "vehicles": (*hv, alpha_to_u8(a)),
                "people": (*hp, alpha_to_u8(a)),
                "traffic_signs": (*hs, alpha_to_u8(a)),
            }

            img = apply_overlay_one_frame(
                frame_bgr.copy(),
                seg_frame,
                category_colors_map,
                rgba_by_cat,
                a_cut_u8=a_cut_u8,
                use_a_cut=args.use_a_cut,
            )

            # label
            label = f"Model {m} | alpha={a:.2f} | a_cut={'ON' if args.use_a_cut else 'OFF'} ({args.a_cut:.2f})"
            cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), thickness=-1)
            cv2.putText(img, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            cols.append(img)

        rows.append(np.concatenate(cols, axis=1))

    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(args.out, grid)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
