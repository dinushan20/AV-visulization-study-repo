# hsl_alpha_hue_grid_test.py
# Generates screenshot grids to compare:
#   (1) alpha visibility (alpha mode)
#   (2) hue-range samples (hue mode: low/mid/high) using the SAME hue mapping as main.py
#
# Usage examples:
#   Alpha grid (hue fixed at mid):
#     python hsl_alpha_hue_grid_test.py --mode alpha --video static/orig_videos/morning_video_01.mp4 --t 3.0 --out alpha_grid.png
#
#   Hue grid for vehicles (vary hv = 0.0, 0.5, 1.0), alpha fixed:
#     python hsl_alpha_hue_grid_test.py --mode hue --vary vehicles --video static/orig_videos/morning_video_01.mp4 --t 3.0 --out hue_grid_vehicles.png
#
#   Hue grid for people:
#     python hsl_alpha_hue_grid_test.py --mode hue --vary people --video static/orig_videos/morning_video_01.mp4 --t 3.0 --out hue_grid_people.png
#
#   Hue grid for traffic signs:
#     python hsl_alpha_hue_grid_test.py --mode hue --vary traffic_signs --video static/orig_videos/morning_video_01.mp4 --t 3.0 --out hue_grid_signs.png
#
# Notes:
# - This script does NOT apply any a_cut logic. Alpha is used exactly as provided.
# - Hue mapping matches main.py:
#     vehicles: 232 + hv*40  -> [232..272]
#     people:   (340 + hp*40) % 360 -> wrap [340..20]
#     signs:    40 + ht*40   -> [40..80]
# - Default hue samples are low/mid/high = 0.0, 0.5, 1.0

import argparse
import colorsys
import json
import os
from typing import Any, Dict, List, Tuple, Optional

import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha,
)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def hsl_hue_to_rgb255(h_deg: float, s: float = 1.0, l: float = 0.5) -> Tuple[int, int, int]:
    # colorsys uses HLS: (h, l, s) with h,l,s in [0..1]
    r, g, b = colorsys.hls_to_rgb((h_deg % 360.0) / 360.0, l, s)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def hues_from_normalized(h_v: float, h_p: float, h_t: float) -> Tuple[float, float, float]:
    # EXACTLY like main.py
    hue_vehicles = 232.0 + clamp01(h_v) * 40.0              # [232, 272]
    hue_people = (340.0 + clamp01(h_p) * 40.0) % 360.0      # [340, 20] wrap
    hue_signs = 40.0 + clamp01(h_t) * 40.0                  # [40, 80]
    return hue_vehicles, hue_people, hue_signs


def read_frame(video_path: str, t_sec: float, frame_override: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not fps or fps <= 0:
        fps = 30.0

    if frame_override is None:
        frame_idx = int(round(t_sec * fps))
    else:
        frame_idx = int(frame_override)

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame (frame={frame_idx}) from {video_path}")

    return frame, frame_idx, fps


def add_label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_floats_csv(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def overlay_one_frame(
    frame_bgr: np.ndarray,
    seg_frame: Any,
    category_colors_map: Dict[Tuple[int, int, int], str],
    colors_rgba_by_cat: Dict[str, Tuple[int, int, int, int]],
    debug: bool = False,
) -> np.ndarray:
    """
    Draw overlay based on either:
      - polygon JSON: frame is dict with "polygons" list, each having properties.pen and polygon/outer
      - mask JSON/array: frame is array-like with class IDs

    colors_rgba_by_cat expects keys: "vehicles", "people", "traffic_signs"
    """
    h, w = frame_bgr.shape[:2]

    # Normalize: seg_frame could be a JSON string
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

            cat = category_colors_map[rgb]  # "vehicles" / "people" / "traffic_signs" after combining
            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None or int(rgba[3]) <= 0:
                continue

            pts_main = poly.get("polygon")
            if pts_main:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, pts_main, rgba)

            outer = poly.get("outer")
            if outer:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, outer, rgba)

    # Case 2: mask JSON/array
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, default=3.0)
    ap.add_argument("--frame", type=int, default=None, help="optional exact frame index (overrides --t)")
    ap.add_argument("--out", required=True)

    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--debug", action="store_true")

    ap.add_argument("--mode", choices=["alpha", "hue"], default="alpha")
    ap.add_argument("--alphas", default="0.0,0.1,0.3,0.6,1.0",
                    help="mode=alpha: alpha samples (0..1)")

    ap.add_argument("--vary", choices=["vehicles", "people", "traffic_signs"], default="vehicles",
                    help="mode=hue: which category hue to vary (others remain at mid)")
    ap.add_argument("--h_samples", default="0.0,0.5,1.0",
                    help="mode=hue: normalized hue samples (0..1), e.g. 0,0.5,1")
    ap.add_argument("--alpha_fixed", type=float, default=0.6,
                    help="mode=hue: alpha for all categories (0..1)")

    args = ap.parse_args()

    # Reads segmentation_categories.json and builds penRGB->combinedCategory mapping
    category_colors_map, combined_categories, visible_categories, all_colors, bounds = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame(args.video, args.t, args.frame)
    base_name = os.path.splitext(os.path.basename(args.video))[0]

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    # Prepare samples
    alpha_samples = parse_floats_csv(args.alphas)
    hue_samples = parse_floats_csv(args.h_samples)
    alpha_fixed = clamp01(args.alpha_fixed)
    alpha_fixed_u8 = int(round(alpha_fixed * 255))

    rows = []
    for model in models:
        seg_json = os.path.join(args.seg_root, model, f"{base_name}.json")
        if not os.path.exists(seg_json):
            raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

        seg_frames = load_segmentation_frames_fast(seg_json)

        # pick segmentation frame (clamp)
        if isinstance(seg_frames, np.ndarray):
            i = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
            seg_frame = seg_frames[i]
        else:
            i = min(max(frame_idx, 0), len(seg_frames) - 1)
            seg_frame = seg_frames[i]

        tiles = []

        if args.mode == "alpha":
            # hue fixed at mid for all categories (normalized 0.5)
            hue_v, hue_p, hue_t = hues_from_normalized(0.5, 0.5, 0.5)
            rgb_vehicles = hsl_hue_to_rgb255(hue_v)
            rgb_people = hsl_hue_to_rgb255(hue_p)
            rgb_signs = hsl_hue_to_rgb255(hue_t)

            for a in alpha_samples:
                a_u8 = int(round(clamp01(a) * 255))

                colors_rgba_by_cat = {
                    "vehicles": (*rgb_vehicles, a_u8),
                    "people": (*rgb_people, a_u8),
                    "traffic_signs": (*rgb_signs, a_u8),
                }

                out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat, debug=args.debug)
                tiles.append(add_label(out, f"Model {model} | alpha={clamp01(a):.2f} | hues mid"))

        else:
            # mode == "hue": vary one category hue; alpha fixed for all
            for hs in hue_samples:
                hs = clamp01(hs)

                hv, hp, ht = 0.5, 0.5, 0.5
                if args.vary == "vehicles":
                    hv = hs
                elif args.vary == "people":
                    hp = hs
                else:
                    ht = hs

                hue_v, hue_p, hue_t = hues_from_normalized(hv, hp, ht)
                rgb_vehicles = hsl_hue_to_rgb255(hue_v)
                rgb_people = hsl_hue_to_rgb255(hue_p)
                rgb_signs = hsl_hue_to_rgb255(hue_t)

                colors_rgba_by_cat = {
                    "vehicles": (*rgb_vehicles, alpha_fixed_u8),
                    "people": (*rgb_people, alpha_fixed_u8),
                    "traffic_signs": (*rgb_signs, alpha_fixed_u8),
                }

                out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat, debug=args.debug)

                if args.vary == "vehicles":
                    label = f"Model {model} | hv={hs:.2f}->{hue_v:.0f}° | alpha={alpha_fixed:.2f}"
                elif args.vary == "people":
                    label = f"Model {model} | hp={hs:.2f}->{hue_p:.0f}° | alpha={alpha_fixed:.2f}"
                else:
                    label = f"Model {model} | ht={hs:.2f}->{hue_t:.0f}° | alpha={alpha_fixed:.2f}"

                tiles.append(add_label(out, label))

        rows.append(np.concatenate(tiles, axis=1))

    grid = np.concatenate(rows, axis=0)
    ok = cv2.imwrite(args.out, grid)
    if not ok:
        raise RuntimeError(f"Could not write output image: {args.out}")

    print(f"Saved: {args.out}")
    print(f"FPS={fps:.2f} t={args.t} -> frame={frame_idx}  (use --frame to override)")


if __name__ == "__main__":
    main()
