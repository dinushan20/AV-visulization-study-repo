import argparse
import json
import math
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha,
)


# ----------------------------
# OKLCH -> sRGB helper functions
# ----------------------------
def clamp01(x: float) -> float:
    x = float(x)
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _srgb_from_linear(c: float) -> float:
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def oklch_to_srgb255(L: float, C: float, h_deg: float) -> Tuple[int, int, int]:
    """
    OKLCH (L in [0,1], C ~ [0,0.4], hue in degrees) -> sRGB 0..255
    """
    h = math.radians(h_deg % 360.0)
    a = C * math.cos(h)
    b = C * math.sin(h)

    # OKLab -> LMS (nonlinear)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    # cube
    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    # LMS -> linear sRGB
    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    # clamp (out-of-gamut)
    r_lin = 0.0 if r_lin < 0.0 else (1.0 if r_lin > 1.0 else r_lin)
    g_lin = 0.0 if g_lin < 0.0 else (1.0 if g_lin > 1.0 else g_lin)
    b_lin = 0.0 if b_lin < 0.0 else (1.0 if b_lin > 1.0 else b_lin)

    r = _srgb_from_linear(r_lin)
    g = _srgb_from_linear(g_lin)
    b = _srgb_from_linear(b_lin)

    r = int(round(255.0 * (0.0 if r < 0.0 else (1.0 if r > 1.0 else r))))
    g = int(round(255.0 * (0.0 if g < 0.0 else (1.0 if g > 1.0 else g))))
    b = int(round(255.0 * (0.0 if b < 0.0 else (1.0 if b > 1.0 else b))))
    return r, g, b


def t_to_oklch_rgb255(
    t: float,
    base_hue: float,
    L0: float,
    L1: float,
    C0: float,
    C1: float,
    delta_h: float,
) -> Tuple[int, int, int]:
    t = clamp01(t)
    L = L0 + (L1 - L0) * t
    C = C0 + (C1 - C0) * t
    h = (base_hue + delta_h * (t - 0.5)) % 360.0
    return oklch_to_srgb255(L, C, h)


# ----------------------------
# Video frame + overlay helpers
# ----------------------------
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

    # seg_frame could be JSON string -> parse
    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

    overlay_img = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    # polygon JSON
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        polys = seg_frame.get("polygons", [])
        if debug:
            print(f"polygons: {len(polys)}")

        for poly in polys:
            pen = poly.get("properties", {}).get("pen", {})
            rgb = (pen.get("r"), pen.get("g"), pen.get("b"))
            if rgb not in category_colors_map:
                continue

            cat = category_colors_map[rgb]  # vehicles/people/traffic_signs
            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None or int(rgba[3]) <= 0:
                continue

            pts_main = poly.get("polygon")
            if pts_main:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, pts_main, rgba)

            outer = poly.get("outer")
            if outer:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, outer, rgba)

    # mask JSON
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
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_floats(csv: str) -> List[float]:
    return [float(x.strip()) for x in csv.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t", type=float, default=3.0, help="time (sec) in the video")
    ap.add_argument("--out", required=True)

    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--seg_root", default="static/video_segmentation")

    ap.add_argument("--alphas", default="0.0,0.1,0.3,0.6,1.0")
    ap.add_argument("--tvals", default="0.0,0.5,1.0")

    ap.add_argument("--vary", default="all", choices=["all", "vehicles", "people", "traffic_signs"],
                    help="which class changes t; others stay at 0.5 if not 'all'")

    ap.add_argument("--include_raw", action="store_true", help="add first column as raw frame")

    # Supervisor anchors (defaults)
    ap.add_argument("--L0", type=float, default=0.60)
    ap.add_argument("--L1", type=float, default=0.84)
    ap.add_argument("--C0", type=float, default=0.10)
    ap.add_argument("--C1", type=float, default=0.22)
    ap.add_argument("--delta_h", type=float, default=0.0, help="0..10 recommended, 0 means strict hue constancy")

    # Base hues
    ap.add_argument("--H_veh", type=float, default=220.0)
    ap.add_argument("--H_ppl", type=float, default=350.0)
    ap.add_argument("--H_sig", type=float, default=55.0)

    ap.add_argument("--scale", type=float, default=0.55, help="resize each tile to keep grid manageable")
    ap.add_argument("--debug", action="store_true")

    args = ap.parse_args()

    # Load mapping from segmentation_categories.json (pen RGB -> combined category)
    category_colors_map, combined_categories, visible_categories, all_colors, bounds = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame_at_time(args.video, args.t)
    base_name = os.path.splitext(os.path.basename(args.video))[0]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    alphas = parse_floats(args.alphas)
    tvals = parse_floats(args.tvals)

    # Pre-calc resized shape
    if args.scale != 1.0:
        frame_bgr = cv2.resize(frame_bgr, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)

    # Build grid rows:
    # Rows = (model × tval), Columns = alphas  (+ optional raw column)
    rows = []

    for model in models:
        seg_json = os.path.join(args.seg_root, model, f"{base_name}.json")
        if not os.path.exists(seg_json):
            raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

        seg_frames = load_segmentation_frames_fast(seg_json)

        # pick segmentation frame index (clamp)
        if isinstance(seg_frames, np.ndarray):
            i = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
            seg_frame = seg_frames[i]
        else:
            i = min(max(frame_idx, 0), len(seg_frames) - 1)
            seg_frame = seg_frames[i]

        for t in tvals:
            # choose per-class t values
            t_mid = 0.5
            if args.vary == "all":
                t_veh = t_ppl = t_sig = t
            elif args.vary == "vehicles":
                t_veh, t_ppl, t_sig = t, t_mid, t_mid
            elif args.vary == "people":
                t_veh, t_ppl, t_sig = t_mid, t, t_mid
            else:  # traffic_signs
                t_veh, t_ppl, t_sig = t_mid, t_mid, t

            # compute RGB for each class from OKLCH mapping
            rgb_veh = t_to_oklch_rgb255(t_veh, args.H_veh, args.L0, args.L1, args.C0, args.C1, args.delta_h)
            rgb_ppl = t_to_oklch_rgb255(t_ppl, args.H_ppl, args.L0, args.L1, args.C0, args.C1, args.delta_h)
            rgb_sig = t_to_oklch_rgb255(t_sig, args.H_sig, args.L0, args.L1, args.C0, args.C1, args.delta_h)

            tiles = []

            if args.include_raw:
                tiles.append(add_label(frame_bgr, f"RAW | M{model}"))

            for a in alphas:
                a_u8 = int(round(max(0.0, min(1.0, a)) * 255))

                colors_rgba_by_cat = {
                    "vehicles": (*rgb_veh, a_u8),
                    "people": (*rgb_ppl, a_u8),
                    "traffic_signs": (*rgb_sig, a_u8),
                }

                out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat, debug=args.debug)

                label = f"M{model} | vary={args.vary} | t={t:.2f} | a={a:.2f}"
                tiles.append(add_label(out, label))

            rows.append(np.concatenate(tiles, axis=1))

    grid = np.concatenate(rows, axis=0)

    ok = cv2.imwrite(args.out, grid)
    if not ok:
        raise RuntimeError(f"Could not write output image: {args.out}")

    print(f"Saved: {args.out}")
    print(f"Video FPS={fps:.2f}, t={args.t} sec -> frame_idx={frame_idx}")
    print(f"Seg frame idx used: {i}")


if __name__ == "__main__":
    main()
