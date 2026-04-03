import argparse
import json
import os
import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha
)

# --------------------------
# OKLCH -> sRGB conversion
# --------------------------

def oklch_to_srgb255(L: float, C: float, h_deg: float):
    """
    OKLCH (L 0..1, C ~0..0.4, h in degrees) -> sRGB 0..255
    Uses standard OKLab conversion.
    """
    h = np.deg2rad(h_deg)
    a_ = C * np.cos(h)
    b_ = C * np.sin(h)

    # OKLab -> LMS'
    l_ = L + 0.3963377774 * a_ + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a_ - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a_ - 1.2914855480 * b_

    # cube
    l = l_**3
    m = m_**3
    s = s_**3

    # LMS -> linear sRGB
    r_lin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g_lin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_lin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    # linear -> gamma sRGB
    def gamma(u):
        u = max(0.0, min(1.0, u))
        return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1.0 / 2.4)) - 0.055

    r = gamma(r_lin)
    g = gamma(g_lin)
    b = gamma(b_lin)

    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def read_frame_at_time(video_path: str, t_sec: float):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = int(round(t_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame at t={t_sec} (frame={frame_idx})")

    return frame, frame_idx, fps


def overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat):
    h, w = frame_bgr.shape[:2]

    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

    overlay_img = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    # polygon JSON
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        for poly in seg_frame.get("polygons", []):
            pen = poly.get("properties", {}).get("pen", {})
            rgb = (pen.get("r"), pen.get("g"), pen.get("b"))
            if rgb not in category_colors_map:
                continue

            cat = category_colors_map[rgb]
            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None or int(rgba[3]) <= 0:
                continue

            pts = poly.get("polygon")
            if pts:
                _fill_overlay_and_alpha(overlay_img, alpha_u8, pts, rgba)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A", choices=["A", "B", "C"])
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--out", required=True)

    # knobs
    ap.add_argument("--alpha", type=float, required=True)   # 0..1
    ap.add_argument("--t", type=float, required=True)       # 0..1 OKLCH strength

    # base hues (degrees)
    ap.add_argument("--hVeh", type=float, default=220.0)
    ap.add_argument("--hPeo", type=float, default=350.0)
    ap.add_argument("--hSig", type=float, default=55.0)

    # optional tiny hue wiggle: delta_h*(t-0.5)
    ap.add_argument("--delta_h", type=float, default=0.0)

    # OKLCH anchors (supervisor suggestion)
    ap.add_argument("--L0", type=float, default=0.60)
    ap.add_argument("--L1", type=float, default=0.84)
    ap.add_argument("--C0", type=float, default=0.10)
    ap.add_argument("--C1", type=float, default=0.22)

    args = ap.parse_args()

    category_colors_map, *_ = get_category_colors()

    frame_bgr, frame_idx, fps = read_frame_at_time(args.video, args.tsec)
    base_name = os.path.splitext(os.path.basename(args.video))[0]
    seg_json = os.path.join(args.seg_root, args.model, f"{base_name}.json")
    if not os.path.exists(seg_json):
        raise FileNotFoundError(f"Missing segmentation JSON: {seg_json}")

    seg_frames = load_segmentation_frames_fast(seg_json)
    if isinstance(seg_frames, np.ndarray):
        i = min(max(frame_idx, 0), seg_frames.shape[0] - 1)
        seg_frame = seg_frames[i]
    else:
        i = min(max(frame_idx, 0), len(seg_frames) - 1)
        seg_frame = seg_frames[i]

    # --- apply supervisor mapping ---
    t = clamp01(args.t)
    L = args.L0 + (args.L1 - args.L0) * t
    C = args.C0 + (args.C1 - args.C0) * t

    # optional tiny hue shift around base hue
    hVeh = (args.hVeh + args.delta_h * (t - 0.5)) % 360.0
    hPeo = (args.hPeo + args.delta_h * (t - 0.5)) % 360.0
    hSig = (args.hSig + args.delta_h * (t - 0.5)) % 360.0

    rgb_veh = oklch_to_srgb255(L, C, hVeh)
    rgb_peo = oklch_to_srgb255(L, C, hPeo)
    rgb_sig = oklch_to_srgb255(L, C, hSig)

    a_u8 = int(round(clamp01(args.alpha) * 255))

    colors_rgba_by_cat = {
        "vehicles": (*rgb_veh, a_u8),
        "people": (*rgb_peo, a_u8),
        "traffic_signs": (*rgb_sig, a_u8),
    }

    out = overlay_one_frame(frame_bgr, seg_frame, category_colors_map, colors_rgba_by_cat)

    ok = cv2.imwrite(args.out, out)
    if not ok:
        raise RuntimeError(f"Could not write: {args.out}")

    print(f"Saved: {args.out}")
    print(f"model={args.model} tsec={args.tsec} frame={frame_idx} fps={fps:.2f}")
    print(f"alpha={args.alpha} t={args.t} -> L={L:.3f} C={C:.3f} hues=({hVeh:.1f},{hPeo:.1f},{hSig:.1f})")


if __name__ == "__main__":
    main()
