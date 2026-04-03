import argparse
import colorsys
import json
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from video_coloring import get_category_colors, load_segmentation_frames_fast, MASK_ID_TO_CATEGORY, _fill_overlay_and_alpha


def hsl_hue_to_rgb255(h_deg: float, s: float = 1.0, l: float = 0.5) -> Tuple[int, int, int]:
    # colorsys uses HLS: (h, l, s)
    r, g, b = colorsys.hls_to_rgb((h_deg % 360.0) / 360.0, l, s)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def read_frame_at_time(video_path: str, t_sec: float) -> Tuple[np.ndarray, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0:
        fps = 30.0

    frame_idx = int(round(t_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame at t={t_sec} (frame={frame_idx})")

    return frame, frame_idx, fps


def overlay_one_frame(
    frame_bgr: np.ndarray,
    seg_frame: Any,
    category_colors_map: Dict[Tuple[int, int, int], str],
    colors_rgba_by_cat: Dict[str, Tuple[int, int, int, int]],
    debug: bool = False,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]

    # Normalize: sometimes seg_frame can be JSON string
    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

    overlay_img = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    # Case 1: polygon JSON
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        polys = seg_frame.get("polygons", [])
        if debug:
            print(f"polygons: {len(polys)}")

        for poly in polys:
            pen = poly.get("properties", {}).get("pen", {})
            rgb = (pen.get("r"), pen.get("g"), pen.get("b"))
            if rgb not in category_colors_map:
                continue

            cat = category_colors_map[rgb]
            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None or int(rgba[3]) <= 0:
                continue

            pts_main = poly.get("polygon")
            if pts_main:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, pts_main, rgba)

            outer = poly.get("outer")
            if outer:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, outer, rgba)

    # Case 2: mask JSON (list-of-list or numpy array)
    else:
        try:
            mask = np.array(seg_frame, dtype=np.int32)
        except Exception:
            mask = np.array(json.loads(seg_frame), dtype=np.int32)

        if mask.ndim == 3:
            mask = np.squeeze(mask)

        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

        visible_set = set(colors_rgba_by_cat.keys())
        unique_ids = np.unique(mask)
        if debug:
            print(f"mask unique ids: {unique_ids[:20]}{'...' if len(unique_ids) > 20 else ''}")

        for cls_id in unique_ids:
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

            rgba = colors_rgba_by_cat[cat_name]
            if int(rgba[3]) <= 0:
                continue

            m = (mask == cls_id_int)
            overlay_img[m] = (int(rgba[2]), int(rgba[1]), int(rgba[0]))  # BGR
            alpha_u8[m] = int(rgba[3])

    if not alpha_u8.any():
        if debug:
            print("WARNING: alpha_u8 is empty -> no overlay drawn (mapping mismatch?)")
        return frame_bgr

    a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
    out = (overlay_img.astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return out


def add_label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_alphas(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--alphas", default="0.0,0.1,0.3,0.6,1.0")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--h_v", type=float, default=0.5, help="normalized hue for vehicles (0..1), default=0.5 center")
    ap.add_argument("--h_p", type=float, default=0.5, help="normalized hue for people   (0..1), default=0.5 center")
    ap.add_argument("--h_t", type=float, default=0.5, help="normalized hue for signs    (0..1), default=0.5 center")

    args = ap.parse_args()

    # This reads segmentation_categories.json and builds penRGB->combinedCategory mapping
    category_colors_map, combined_categories, visible_categories, all_colors, bounds = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame_at_time(args.video, args.t)
    base_name = os.path.splitext(os.path.basename(args.video))[0]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    alphas = parse_alphas(args.alphas)

    # Hues computed exactly like main.py (normalized -> constrained hue ranges)
    h_v = max(0.0, min(1.0, float(args.h_v)))
    h_p = max(0.0, min(1.0, float(args.h_p)))
    h_t = max(0.0, min(1.0, float(args.h_t)))

    hue_vehicles = 232.0 + h_v * 40.0              # [232, 272]
    hue_people   = (340.0 + h_p * 40.0) % 360.0    # [340, 20] wrap
    hue_signs    = 40.0  + h_t * 40.0              # [40, 80]

    rgb_vehicles = hsl_hue_to_rgb255(hue_vehicles)
    rgb_people   = hsl_hue_to_rgb255(hue_people)
    rgb_signs    = hsl_hue_to_rgb255(hue_signs)


    # Only these 3 categories
    cats = ["vehicles", "people", "traffic_signs"]

    rows = []
    for model in models:
        seg_json = os.path.join(args.seg_root, model, f"{base_name}.json")
        if not os.path.exists(seg_json):
            raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

        seg_frames = load_segmentation_frames_fast(seg_json)

        # pick frame
        if isinstance(seg_frames, np.ndarray):
            i = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
            seg_frame = seg_frames[i]
        else:
            i = min(max(frame_idx, 0), len(seg_frames) - 1)
            seg_frame = seg_frames[i]

        tiles = []
        for a in alphas:
            a = float(a)
            a_u8 = int(round(max(0.0, min(1.0, a)) * 255))

            # No a_cut: we use the alpha exactly as requested
            colors_rgba_by_cat = {
                "vehicles": (*rgb_vehicles, a_u8),
                "people": (*rgb_people, a_u8),
                "traffic_signs": (*rgb_signs, a_u8),
            }

            out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat, debug=args.debug)
            tiles.append(add_label(out, f"Model {model} | alpha={a:.2f}"))

        rows.append(np.concatenate(tiles, axis=1))

    grid = np.concatenate(rows, axis=0)
    ok = cv2.imwrite(args.out, grid)
    if not ok:
        raise RuntimeError(f"Could not write output image: {args.out}")

    print(f"Saved: {args.out}")
    print(f"FPS={fps:.2f} t={args.t} -> frame={frame_idx}")


if __name__ == "__main__":
    main()
