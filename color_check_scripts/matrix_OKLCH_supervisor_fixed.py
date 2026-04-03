import argparse, os, json, math
from typing import Any, Dict, Tuple

import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha,
)

# ==================== OKLCH CONVERSIONS (Ottosson) ====================
def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1/2.4)) - 0.055

def srgb_to_oklch(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rl = srgb_to_linear(r)
    gl = srgb_to_linear(g)
    bl = srgb_to_linear(b)
    lms = np.array([0.4122214708, 0.5363325363, 0.0514459929]) * rl + \
          np.array([0.2119034982, 0.6806995451, 0.1073969566]) * gl + \
          np.array([0.0883024619, 0.2817188376, 0.6299787005]) * bl
    l_, m_, s_ = np.cbrt(lms)
    Lab = np.array([0.2104542553, 0.7936177850, -0.0040720468]) * l_ + \
          np.array([1.9779984951, -2.4285922050, 0.4505937099]) * m_ + \
          np.array([0.0259040371, 0.7827717662, -0.8086757660]) * s_
    L, a, bb = float(Lab[0]), float(Lab[1]), float(Lab[2])
    C = math.hypot(a, bb)
    h = math.degrees(math.atan2(bb, a)) % 360.0 if C > 1e-12 else 0.0
    return L, C, h

def oklch_to_linear_srgb(L: float, C: float, h_deg: float) -> Tuple[float, float, float]:
    h = math.radians(h_deg % 360.0)
    a = C * math.cos(h)
    b = C * math.sin(h)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_**3, m_**3, s_**3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return r, g, b

def gamut_map_chroma(L: float, C: float, h_deg: float, iters: int = 30) -> Tuple[float, bool]:
    if all(0.0 <= x <= 1.0 for x in oklch_to_linear_srgb(L, C, h_deg)):
        return C, False
    lo, hi = 0.0, C
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if all(0.0 <= x <= 1.0 for x in oklch_to_linear_srgb(L, mid, h_deg)):
            lo = mid
        else:
            hi = mid
    return lo, True

def oklch_to_rgb255(L: float, C: float, h_deg: float) -> Tuple[Tuple[int, int, int], bool]:
    C_use, _ = gamut_map_chroma(L, C, h_deg)
    r_lin, g_lin, b_lin = oklch_to_linear_srgb(L, C_use, h_deg)
    r = linear_to_srgb(max(0.0, min(1.0, r_lin)))
    g = linear_to_srgb(max(0.0, min(1.0, g_lin)))
    b = linear_to_srgb(max(0.0, min(1.0, b_lin)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255))), True

# ==================== INTERPOLATION ====================
def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def pwlerp(x0: float, xm: float, x1: float, t: float) -> float:
    t = clamp01(t)
    if t <= 0.5:
        return x0 + (xm - x0) * (2 * t)
    return xm + (x1 - xm) * (2 * (t - 0.5))

def hue_lerp_shortest(h0: float, h1: float, u: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = ((b - a + 540.0) % 360.0) - 180.0
    return (a + d * u) % 360.0

def pwhue(h0: float, hm: float, h1: float, t: float) -> float:
    t = clamp01(t)
    if t <= 0.5:
        return hue_lerp_shortest(h0, hm, 2 * t)
    return hue_lerp_shortest(hm, h1, 2 * (t - 0.5))

# ==================== CLASS-SPECIFIC CHROMA (supervisor request) ====================
def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "people":      # Red → can be very vivid
        return 1.22 if (330 <= h or h <= 35) else 1.10
    elif cls == "vehicles":  # Blue
        return 0.88
    elif cls == "traffic_signs":  # Yellow → easily neon
        return 0.76
    return 1.0

# ==================== ANCHORS (flexible mids, different widths) ====================
ANCHORS_OKLCH = {
    "vehicles":      {"L": [0.54, 0.63, 0.72], "C": [0.205, 0.172, 0.138], "H": [232.0, 255.0, 272.0]},
    "people":        {"L": [0.57, 0.67, 0.74], "C": [0.182, 0.248, 0.192], "H": [340.0,   8.0,  25.0]},
    "traffic_signs": {"L": [0.78, 0.86, 0.81], "C": [0.132, 0.158, 0.129], "H": [ 48.0,  67.0,  84.0]},
}

# ==================== OVERLAY (exactly the same as your original) ====================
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

# ==================== MAIN ====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--cols",  type=int, default=5)
    ap.add_argument("--out", default="matrix_OKLCH_supervisor_5x5.png")
    args = ap.parse_args()

    # Load video frame
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = int(round(args.tsec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Could not read frame at t={args.tsec}s from {args.video}")

    # Load segmentation
    base = os.path.splitext(os.path.basename(args.video))[0]
    seg_json = os.path.join(args.seg_root, args.model, f"{base}.json")
    seg_frames = load_segmentation_frames_fast(seg_json)
    n = seg_frames.shape[0] if isinstance(seg_frames, np.ndarray) else len(seg_frames)
    seg_frame = seg_frames[min(max(frame_idx, 0), n - 1)]

    category_colors_map, *_ = get_category_colors()

    t_lc_levels  = [i / (args.steps - 1) for i in range(args.steps)]
    t_hue_levels = [i / (args.cols  - 1) for i in range(args.cols)]

    a_u8 = int(round(clamp01(args.alpha) * 255))

    rows = []
    for t_lc in t_lc_levels:
        tiles = []
        for t_hue in t_hue_levels:
            colors_rgba = {}
            for cls in ["vehicles", "people", "traffic_signs"]:
                anch = ANCHORS_OKLCH[cls]
                h = pwhue(anch["H"][0], anch["H"][1], anch["H"][2], t_hue)
                L = pwlerp(anch["L"][0], anch["L"][1], anch["L"][2], t_lc)
                C_base = pwlerp(anch["C"][0], anch["C"][1], anch["C"][2], t_lc)
                C = C_base * get_chroma_multiplier(cls, h)

                L = max(0.01, min(0.99, L))
                C = max(0.01, C)

                rgb, _ = oklch_to_rgb255(L, C, h)
                colors_rgba[cls] = (*rgb, a_u8)

            out = overlay_one_frame(frame, seg_frame, category_colors_map, colors_rgba)
            out = add_label(out, f"t_hue={t_hue:.2f} t_lc={t_lc:.2f} α={args.alpha:.2f}")
            tiles.append(out)
        rows.append(np.concatenate(tiles, axis=1))

    grid = np.concatenate(rows, axis=0)
    cv2.imwrite(args.out, grid)
    print(f"Saved: {args.out}  ({args.steps}×{args.cols} matrix)")

if __name__ == "__main__":
    main()