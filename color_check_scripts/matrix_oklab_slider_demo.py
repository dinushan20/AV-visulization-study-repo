import argparse, os, json, math
from typing import Any, Dict, Tuple, List

import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha,
)

RGB = Tuple[int, int, int]


# ---------- helpers ----------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1 / 2.4)) - 0.055


# ---------- Oklab conversion (Ottosson) ----------
def rgb255_to_oklab(rgb: RGB) -> Tuple[float, float, float]:
    r8, g8, b8 = rgb
    r = srgb_to_linear(r8 / 255.0)
    g = srgb_to_linear(g8 / 255.0)
    b = srgb_to_linear(b8 / 255.0)

    # linear sRGB -> LMS
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_ = l ** (1 / 3)
    m_ = m ** (1 / 3)
    s_ = s ** (1 / 3)

    # LMS -> Oklab
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b2 = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return (L, a, b2)


def oklab_to_rgb255(Lab: Tuple[float, float, float]) -> RGB:
    L, a, b2 = Lab

    # Oklab -> LMS (nonlinear)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b2
    m_ = L - 0.1055613458 * a - 0.0638541728 * b2
    s_ = L - 0.0894841775 * a - 1.2914855480 * b2

    l = l_ ** 3
    m = m_ ** 3
    s = s_ ** 3

    # LMS -> linear sRGB
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    # clamp in linear gamut
    r = max(0.0, min(1.0, r))
    g = max(0.0, min(1.0, g))
    b = max(0.0, min(1.0, b))

    # encode to sRGB
    r8 = int(round(linear_to_srgb(r) * 255))
    g8 = int(round(linear_to_srgb(g) * 255))
    b8 = int(round(linear_to_srgb(b) * 255))
    return (r8, g8, b8)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_oklab(c0: RGB, c1: RGB, t: float) -> RGB:
    t = clamp01(t)
    L0, a0, b0 = rgb255_to_oklab(c0)
    L1, a1, b1 = rgb255_to_oklab(c1)
    return oklab_to_rgb255((lerp(L0, L1, t), lerp(a0, a1, t), lerp(b0, b1, t)))


def color_from_low_mid_high_oklab(low: RGB, mid: RGB, high: RGB, t: float, gamma: float = 1.0) -> RGB:
    """
    Continuous slider t in [0,1]
    - t<=0.5 : low -> mid
    - t>0.5  : mid -> high
    gamma is optional (constant) to amplify early differences under alpha blending.
    """
    t = clamp01(t)
    if gamma != 1.0:
        t = t ** gamma

    if t <= 0.5:
        u = t / 0.5
        return lerp_oklab(low, mid, u)
    else:
        u = (t - 0.5) / 0.5
        return lerp_oklab(mid, high, u)


# ---------- overlay ----------
def overlay_one_frame(frame_bgr: np.ndarray, seg_frame: Any,
                      category_colors_map: Dict[Tuple[int, int, int], str],
                      colors_rgba_by_cat: Dict[str, Tuple[int, int, int, int]]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)

    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

    # polygon JSON
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        for poly in seg_frame.get("polygons", []):
            pen = poly.get("properties", {}).get("pen", {})
            rgb = (pen.get("r"), pen.get("g"), pen.get("b"))
            if rgb not in category_colors_map:
                continue
            cat = category_colors_map[rgb]
            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None or rgba[3] <= 0:
                continue
            pts = poly.get("polygon")
            if pts:
                _fill_overlay_and_alpha(overlay, alpha, pts, rgba)
            outer = poly.get("outer")
            if outer:
                _fill_overlay_and_alpha(overlay, alpha, outer, rgba)
    else:
        mask = np.array(seg_frame, dtype=np.int32)
        if mask.ndim == 3:
            mask = np.squeeze(mask)
        if mask.shape != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        visible = set(colors_rgba_by_cat.keys())
        for cls_id in np.unique(mask):
            cls_id = int(cls_id)
            if cls_id == 0:
                continue
            base, group = MASK_ID_TO_CATEGORY.get(cls_id, (None, None))
            cat = group if group in visible else base if base in visible else None
            if not cat:
                continue
            r, g, b, a = colors_rgba_by_cat[cat]
            m = (mask == cls_id)
            overlay[m] = (b, g, r)   # BGR
            alpha[m] = int(a)

    if not alpha.any():
        return frame_bgr

    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return (overlay.astype(np.float32) * a + frame_bgr.astype(np.float32) * (1 - a)).astype(np.uint8)


def add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def tile_wrap(images: List[np.ndarray], cols: int) -> np.ndarray:
    cols = max(1, cols)
    rows = []
    for i in range(0, len(images), cols):
        chunk = images[i:i + cols]
        if len(chunk) < cols:
            hh, ww = chunk[0].shape[:2]
            pad = np.zeros((hh, ww, 3), dtype=np.uint8)
            chunk = chunk + [pad] * (cols - len(chunk))
        rows.append(np.concatenate(chunk, axis=1))
    return np.concatenate(rows, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)   # continuous slider samples
    ap.add_argument("--cols", type=int, default=7)     # wrap output width
    ap.add_argument("--gamma", type=float, default=1.0)  # try 0.85 if changes still feel subtle
    ap.add_argument("--out", default="matrix_RGBAnchors_Oklab_Continuous.png")
    args = ap.parse_args()

    # Video frame
    cap = cv2.VideoCapture(args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = int(round(args.tsec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read video frame")

    # Segmentation frame
    base = os.path.splitext(os.path.basename(args.video))[0]
    seg_json = os.path.join(args.seg_root, args.model, f"{base}.json")
    seg_frames = load_segmentation_frames_fast(seg_json)
    if isinstance(seg_frames, np.ndarray):
        n = seg_frames.shape[0]
        seg_frame = seg_frames[min(max(frame_idx, 0), n - 1)]
    else:
        n = len(seg_frames)
        seg_frame = seg_frames[min(max(frame_idx, 0), n - 1)]

    category_colors_map, *_ = get_category_colors()

    #mid calculate with conversion to OKLAB values
    # anchors_rgb = {
    # "vehicles":      ((110, 130, 230), (112, 84, 218), (108, 0, 204)),
    # "people":        ((224,  80, 150), (214, 76,  95), (204, 68,   0)),
    # "traffic_signs": ((214, 173,  91), (202,182,  64), (190,190,   0)),
    # }

    #mid calculate without conversion to OKLAB values
    # anchors_rgb = {
    # "vehicles":      ((110, 130, 230), (50, 0, 255), (108, 0, 204)),
    # "people":        ((224, 80, 150), (255, 0, 0), (204, 68, 0)),
    # "traffic_signs": ((214, 173, 91), (254, 255, 0), (190, 190, 0)),
    # }

    #mid calculate without conversion to OKLAB values calculating mid from RGB linearly
    anchors_rgb = {
    "vehicles":     ((110, 130, 230), (109, 65, 217), (108, 0, 204)),
    "people":       ((224, 80, 150), (214, 74, 75),  (204, 68, 0)),
    "traffic_signs": ((214, 173, 91), (202, 182, 46), (190, 190, 0)),
    }

    a_u8 = int(round(clamp01(args.alpha) * 255))
    steps = max(2, args.steps)
    t_levels = [i / (steps - 1) for i in range(steps)]

    classes = ["vehicles", "people", "traffic_signs"]

    for vary_cls in classes:
        tiles = []
        for t in t_levels:
            colors_rgba = {}
            for cls in classes:
                low, mid, high = anchors_rgb[cls]
                tt = t if cls == vary_cls else 0.5  # vary only one class
                rgb = color_from_low_mid_high_oklab(low, mid, high, tt, gamma=args.gamma)
                colors_rgba[cls] = (*rgb, a_u8)

            out = overlay_one_frame(frame, seg_frame, category_colors_map, colors_rgba)
            out = add_label(out, f"vary={vary_cls}  t={t:.2f}  others=0.50  alpha={args.alpha:.2f}")
            tiles.append(out)

        grid = tile_wrap(tiles, cols=args.cols)

        base_out, ext = os.path.splitext(args.out)
        out_path = f"{base_out}_{vary_cls}{ext if ext else '.png'}"
        cv2.imwrite(out_path, grid)
        print("Saved:", out_path)




if __name__ == "__main__":
    main()
