#!/usr/bin/env python3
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
# Small utils
# -----------------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def parse_list_floats(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def srgb_encode(u: float) -> float:
    # linear-light sRGB -> gamma-encoded sRGB
    if u <= 0.0031308:
        return 12.92 * u
    return 1.055 * (u ** (1.0 / 2.4)) - 0.055


def linear_to_rgb255(r_lin: float, g_lin: float, b_lin: float) -> Tuple[int, int, int]:
    # clamp in linear (should already be in-gamut if gamut-mapped)
    r_lin = max(0.0, min(1.0, r_lin))
    g_lin = max(0.0, min(1.0, g_lin))
    b_lin = max(0.0, min(1.0, b_lin))

    r = srgb_encode(r_lin)
    g = srgb_encode(g_lin)
    b = srgb_encode(b_lin)

    r8 = int(round(max(0.0, min(1.0, r)) * 255))
    g8 = int(round(max(0.0, min(1.0, g)) * 255))
    b8 = int(round(max(0.0, min(1.0, b)) * 255))
    return r8, g8, b8


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(rgb[0], rgb[1], rgb[2])


# -----------------------------
# OKLCH -> linear sRGB (no clamping)
# -----------------------------
def oklch_to_linear_srgb(L: float, C: float, h_deg: float) -> Tuple[float, float, float]:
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

    # LMS -> linear sRGB (NO clamp here)
    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return r_lin, g_lin, b_lin


def in_gamut(r_lin: float, g_lin: float, b_lin: float) -> bool:
    return (0.0 <= r_lin <= 1.0) and (0.0 <= g_lin <= 1.0) and (0.0 <= b_lin <= 1.0)


def oklch_to_rgb255_gamut_safe(L: float, C: float, h_deg: float, enable_gamut_map: bool = True) -> Tuple[Tuple[int, int, int], bool, float]:
    """
    Returns (rgb255, did_reduce_chroma, used_C).
    If out-of-gamut and enable_gamut_map=True: binary-search reduce chroma until it fits sRGB.
    """
    r_lin, g_lin, b_lin = oklch_to_linear_srgb(L, C, h_deg)
    if in_gamut(r_lin, g_lin, b_lin):
        return linear_to_rgb255(r_lin, g_lin, b_lin), False, C

    if not enable_gamut_map:
        # will look like "fallback" because we clamp later
        return linear_to_rgb255(r_lin, g_lin, b_lin), True, C

    lo, hi = 0.0, C
    best = 0.0
    for _ in range(24):
        mid = (lo + hi) * 0.5
        rr, gg, bb = oklch_to_linear_srgb(L, mid, h_deg)
        if in_gamut(rr, gg, bb):
            best = mid
            lo = mid
        else:
            hi = mid

    rr, gg, bb = oklch_to_linear_srgb(L, best, h_deg)
    return linear_to_rgb255(rr, gg, bb), True, best


def t_to_oklch_rgb255(
    t: float,
    base_hue_deg: float,
    L0: float, L1: float,
    C0: float, C1: float,
    enable_gamut_map: bool = True,
) -> Tuple[Tuple[int, int, int], bool, float, float, float]:
    """
    Hue fixed (base_hue_deg). Only L and C change with t.
    Returns: (rgb, did_reduce_chroma, used_C, L, C_target)
    """
    t = clamp01(t)
    L = L0 + (L1 - L0) * t
    C_target = C0 + (C1 - C0) * t
    rgb, did_map, used_C = oklch_to_rgb255_gamut_safe(L, C_target, base_hue_deg, enable_gamut_map=enable_gamut_map)
    return rgb, did_map, used_C, L, C_target


# -----------------------------
# Video / overlay helpers (your original logic)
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
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# -----------------------------
# MAIN: 3 Hue-sets (columns) x 3 L/C levels (rows), fixed alpha, Model A only
# -----------------------------
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--video", required=True)
    ap.add_argument("--tsec", type=float, default=3.0)

    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")  # only model A
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--out_name", default="matrix_H3xLC3_modelA.png")

    # fixed alpha (NO alpha sweep)
    ap.add_argument("--alpha", type=float, default=0.6)

    # 3 L/C levels (rows)
    ap.add_argument("--t_levels", default="0.0,0.5,1.0")

    # L/C anchors
    ap.add_argument("--L0", type=float, default=0.60)
    ap.add_argument("--L1", type=float, default=0.84)
    ap.add_argument("--C0", type=float, default=0.10)
    ap.add_argument("--C1", type=float, default=0.22)

    # 3 hue presets (columns) — one hue-set = (vehicle, people, signs)
    ap.add_argument("--h_vehicles_list", default="285,252.5,220")
    ap.add_argument("--h_people_list", default="330,352.5,15")
    ap.add_argument("--h_signs_list", default="40,60,80")

    # to avoid "fallbacks"
    ap.add_argument("--disable_gamut_map", action="store_true", help="If set, will NOT reduce chroma to fit sRGB.")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    t_levels = parse_list_floats(args.t_levels)
    hv = parse_list_floats(args.h_vehicles_list)
    hp = parse_list_floats(args.h_people_list)
    hs = parse_list_floats(args.h_signs_list)

    if len(t_levels) != 3:
        raise ValueError("Expected exactly 3 t_levels (e.g. 0.0,0.5,1.0).")
    if not (len(hv) == len(hp) == len(hs) == 3):
        raise ValueError("Expected exactly 3 hue presets for vehicles/people/signs (3 columns).")

    enable_gamut_map = not args.disable_gamut_map
    alpha_u8 = int(round(clamp01(args.alpha) * 255))

    category_colors_map, *_ = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame_at_time(args.video, args.tsec)
    base_name = os.path.splitext(os.path.basename(args.video))[0]

    seg_json = os.path.join(args.seg_root, args.model, f"{base_name}.json")
    if not os.path.exists(seg_json):
        raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

    seg_frames = load_segmentation_frames_fast(seg_json)
    if isinstance(seg_frames, np.ndarray):
        idx = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
        seg_frame = seg_frames[idx]
    else:
        idx = min(max(frame_idx, 0), len(seg_frames) - 1)
        seg_frame = seg_frames[idx]

    # Build 3x3 grid:
    # rows = t_levels (LC variations), cols = hue presets
    matrix_rows = []

    print("\n--- COLOR TABLE (per cell) ---")
    for r, tval in enumerate(t_levels):
        row_tiles = []
        for c in range(3):
            rgb_v, map_v, usedCv, Lv, Cv_t = t_to_oklch_rgb255(
                tval, hv[c], args.L0, args.L1, args.C0, args.C1, enable_gamut_map=enable_gamut_map
            )
            rgb_p, map_p, usedCp, Lp, Cp_t = t_to_oklch_rgb255(
                tval, hp[c], args.L0, args.L1, args.C0, args.C1, enable_gamut_map=enable_gamut_map
            )
            rgb_s, map_s, usedCs, Ls, Cs_t = t_to_oklch_rgb255(
                tval, hs[c], args.L0, args.L1, args.C0, args.C1, enable_gamut_map=enable_gamut_map
            )

            colors_rgba_by_cat = {
                "vehicles": (*rgb_v, alpha_u8),
                "people": (*rgb_p, alpha_u8),
                "traffic_signs": (*rgb_s, alpha_u8),
            }

            out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat)

            label = (
                f"Hset#{c+1} (V={hv[c]} P={hp[c]} S={hs[c]}) | "
                f"tLC={tval:.1f} | alpha={args.alpha:.1f}"
            )
            out = add_label(out, label)
            row_tiles.append(out)

            # console logging (so you can copy hex values into your guide)
            print(
                f"Row {r+1} (t={tval:.1f}) Col {c+1}: "
                f"V {rgb_to_hex(rgb_v)} (h={hv[c]}, L={Lv:.2f}, C={usedCv:.3f}{'*' if map_v else ''}) | "
                f"P {rgb_to_hex(rgb_p)} (h={hp[c]}, L={Lp:.2f}, C={usedCp:.3f}{'*' if map_p else ''}) | "
                f"S {rgb_to_hex(rgb_s)} (h={hs[c]}, L={Ls:.2f}, C={usedCs:.3f}{'*' if map_s else ''})"
            )

        matrix_rows.append(np.concatenate(row_tiles, axis=1))

    grid = np.concatenate(matrix_rows, axis=0)

    out_path = os.path.join(args.out_dir, args.out_name)
    ok = cv2.imwrite(out_path, grid)
    if not ok:
        raise RuntimeError(f"Could not write: {out_path}")

    print(f"\nSaved: {out_path}")
    print(f"Done. FPS={fps:.2f}, tsec={args.tsec} -> frame={frame_idx}\n")


if __name__ == "__main__":
    main()
