import argparse
import json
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

# -----------------------------
# OKLCH -> sRGB conversion
# -----------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def srgb_encode(u: float) -> float:
    if u <= 0.0031308:
        return 12.92 * u
    return 1.055 * (u ** (1.0 / 2.4)) - 0.055


def oklch_to_rgb255(L: float, C: float, h_deg: float) -> Tuple[int, int, int]:
    # OKLCH -> OKLab
    h = np.deg2rad(h_deg % 360.0)
    a = C * float(np.cos(h))
    b = C * float(np.sin(h))

    # OKLab -> LMS (nonlinear)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    # LMS -> linear sRGB
    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    # clamp linear
    r_lin = max(0.0, min(1.0, r_lin))
    g_lin = max(0.0, min(1.0, g_lin))
    b_lin = max(0.0, min(1.0, b_lin))

    # gamma encode
    r = srgb_encode(r_lin)
    g = srgb_encode(g_lin)
    bb = srgb_encode(b_lin)

    r = int(round(max(0.0, min(1.0, r)) * 255))
    g = int(round(max(0.0, min(1.0, g)) * 255))
    bb = int(round(max(0.0, min(1.0, bb)) * 255))
    return r, g, bb


def t_to_oklch_rgb255(
    t: float,
    base_hue_deg: float,
    delta_h_deg: float,
    L0: float, L1: float,
    C0: float, C1: float,
) -> Tuple[int, int, int]:
    t = clamp01(t)
    # hue: h(t)=h_i + δ_h*(t-0.5)
    h = (base_hue_deg + delta_h_deg * (t - 0.5)) % 360.0
    L = L0 + (L1 - L0) * t
    C = C0 + (C1 - C0) * t
    return oklch_to_rgb255(L, C, h)

# -----------------------------
# Video / overlay helpers
# -----------------------------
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
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]

    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

    overlay_img = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    # polygon JSON
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        polys = seg_frame.get("polygons", [])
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

    # mask JSON
    else:
        mask = np.array(seg_frame, dtype=np.int32)
        if mask.ndim == 3:
            mask = np.squeeze(mask)

        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

        visible_set = set(colors_rgba_by_cat.keys())
        unique_ids = np.unique(mask)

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
        return frame_bgr

    a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
    out = (overlay_img.astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    return out


def add_label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_list_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--models", default="A,B,C")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--alphas", default="0.1,0.6,1.0")
    ap.add_argument("--t_levels", default="0.0,0.5,1.0")

    # supervisor setup
    ap.add_argument("--L0", type=float, default=0.60)
    ap.add_argument("--L1", type=float, default=0.84)
    ap.add_argument("--C0", type=float, default=0.10)
    ap.add_argument("--C1", type=float, default=0.22)
    ap.add_argument("--delta_h", type=float, default=0.0)

    # PER-CLASS BASE HUES (this is the key fix)
    ap.add_argument("--h_vehicles", type=float, default=220.0)
    ap.add_argument("--h_people", type=float, default=350.0)
    ap.add_argument("--h_signs", type=float, default=55.0)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    category_colors_map, combined_categories, visible_categories, all_colors, bounds = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame_at_time(args.video, args.tsec)
    base_name = os.path.splitext(os.path.basename(args.video))[0]

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    alphas = parse_list_floats(args.alphas)
    t_levels = parse_list_floats(args.t_levels)

    for alpha in alphas:
        a_u8 = int(round(clamp01(alpha) * 255))

        rows = []
        for model in models:
            seg_json = os.path.join(args.seg_root, model, f"{base_name}.json")
            if not os.path.exists(seg_json):
                raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

            seg_frames = load_segmentation_frames_fast(seg_json)
            if isinstance(seg_frames, np.ndarray):
                i = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
                seg_frame = seg_frames[i]
            else:
                i = min(max(frame_idx, 0), len(seg_frames) - 1)
                seg_frame = seg_frames[i]

            tiles = []
            for tval in t_levels:
                # SAME t applied to all classes,
                # but each class has its own base hue (vehicles/people/signs)
                rgb_v = t_to_oklch_rgb255(tval, args.h_vehicles, args.delta_h, args.L0, args.L1, args.C0, args.C1)
                rgb_p = t_to_oklch_rgb255(tval, args.h_people, args.delta_h, args.L0, args.L1, args.C0, args.C1)
                rgb_s = t_to_oklch_rgb255(tval, args.h_signs, args.delta_h, args.L0, args.L1, args.C0, args.C1)

                colors_rgba_by_cat = {
                    "vehicles": (*rgb_v, a_u8),
                    "people": (*rgb_p, a_u8),
                    "traffic_signs": (*rgb_s, a_u8),
                }

                out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat)
                out = add_label(out, f"Model {model} | alpha={alpha:.1f} | t={tval:.1f}")
                tiles.append(out)

            rows.append(np.concatenate(tiles, axis=1))

        grid = np.concatenate(rows, axis=0)
        out_path = os.path.join(args.out_dir, f"grid_alpha_high_range{alpha:.1f}_t3col.png")
        ok = cv2.imwrite(out_path, grid)
        if not ok:
            raise RuntimeError(f"Could not write: {out_path}")
        print(f"Saved: {out_path}")

    print(f"Done. FPS={fps:.2f}, tsec={args.tsec} -> frame={frame_idx}")


if __name__ == "__main__":
    main()
