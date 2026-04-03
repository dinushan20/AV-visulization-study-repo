import argparse, os, json, math
from dataclasses import dataclass
from typing import Any, Dict, Tuple, Optional

import cv2
import numpy as np

from video_coloring import (
    get_category_colors,
    load_segmentation_frames_fast,
    MASK_ID_TO_CATEGORY,
    _fill_overlay_and_alpha,
)

RGB255 = Tuple[int, int, int]


# ---------- sRGB <-> linear ----------
def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4

def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1 / 2.4)) - 0.055

def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    h = h_deg % 360.0
    if cls == "people":      # Red range → can be vivid
        return 1.22 if (330 <= h or h <= 35) else 1.10
    elif cls == "vehicles":  # Blue range
        return 0.88
    elif cls == "traffic_signs":  # Yellow range → easily neon
        return 0.76
    return 1.0

# ---------- OKLab / OKLCH (Ottosson matrices) ----------
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951,-2.4285922050,  0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)

def hue_delta_deg(a: float, b: float) -> float:
    """Shortest signed distance from hue a to hue b in degrees, in [-180, 180)."""
    return ((b - a + 540.0) % 360.0) - 180.0

def hue_cos_window(h: float, center: float, halfwidth: float) -> float:
    """
    Smooth window in [0,1] around center hue with cosine falloff.
    halfwidth is the distance (deg) where it reaches 0.
    """
    d = abs(hue_delta_deg(center, h))
    if d >= halfwidth:
        return 0.0
    # cosine from 1 at center to 0 at edge
    x = d / halfwidth  # 0..1
    return 0.5 * (1.0 + math.cos(math.pi * x))

def get_lightness_bias(cls: str, h_deg: float) -> float:
    """
    b_class(H): predetermined hue-dependent lightness bias.
    Small values only (OKLab L is roughly [0,1]).
    """
    h = h_deg % 360.0

    if cls == "traffic_signs":
        # Yellow region: slightly lower L to reduce glare / keep contrast
        # center ~95°, active roughly 55..135°
        return -0.03 * hue_cos_window(h, center=95.0, halfwidth=40.0)

    if cls == "vehicles":
        # Blue region: slightly raise L so deep blues don't look too dark
        # center ~250°, active roughly 190..310°
        return +0.02 * hue_cos_window(h, center=250.0, halfwidth=60.0)

    if cls == "people":
        # Red region: tiny darkening in strong reds (optional; set to 0.0)
        return -0.01 * hue_cos_window(h, center=0.0, halfwidth=45.0)

    return 0.0

def srgb_to_oklch(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rl, gl, bl = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    lms = M1 @ np.array([rl, gl, bl], dtype=np.float64)
    l_, m_, s_ = np.cbrt(lms)
    Lab = M2 @ np.array([l_, m_, s_], dtype=np.float64)
    L, a, bb = float(Lab[0]), float(Lab[1]), float(Lab[2])
    C = float(math.hypot(a, bb))
    h = float(math.degrees(math.atan2(bb, a)) % 360.0) if C > 1e-12 else 0.0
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
    bb = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return float(r), float(g), float(bb)

def in_gamut(rgb_lin: Tuple[float, float, float]) -> bool:
    r, g, b = rgb_lin
    return (0.0 <= r <= 1.0) and (0.0 <= g <= 1.0) and (0.0 <= b <= 1.0)

def gamut_map_chroma(L: float, C: float, h_deg: float, iters: int = 24) -> Tuple[float, bool]:
    if in_gamut(oklch_to_linear_srgb(L, C, h_deg)):
        return C, False
    lo, hi = 0.0, max(0.0, C)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if in_gamut(oklch_to_linear_srgb(L, mid, h_deg)):
            lo = mid
        else:
            hi = mid
    return lo, True

def oklch_to_rgb255(L: float, C: float, h_deg: float) -> Tuple[RGB255, bool]:
    C_use, mapped = gamut_map_chroma(L, C, h_deg)
    r_lin, g_lin, b_lin = oklch_to_linear_srgb(L, C_use, h_deg)
    r = linear_to_srgb(max(0.0, min(1.0, r_lin)))
    g = linear_to_srgb(max(0.0, min(1.0, g_lin)))
    b = linear_to_srgb(max(0.0, min(1.0, b_lin)))
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255))), mapped


# ---------- interpolation helpers ----------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def pwlerp(x0: float, xm: float, x1: float, t: float) -> float:
    t = clamp01(t)
    if t <= 0.5:
        return x0 + (xm - x0) * (2.0 * t)
    return xm + (x1 - xm) * (2.0 * (t - 0.5))

def hue_lerp_shortest(h0: float, h1: float, u: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = ((b - a + 540.0) % 360.0) - 180.0
    return (a + d * u) % 360.0

def pwhue(h0: float, hm: float, h1: float, t: float) -> float:
    t = clamp01(t)
    if t <= 0.5:
        return hue_lerp_shortest(h0, hm, 2.0 * t)
    return hue_lerp_shortest(hm, h1, 2.0 * (t - 0.5))

def bump_mid(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)


# ---------- per-class anchors + rules ----------
def anchors_rgb_default() -> Dict[str, Tuple[RGB255, RGB255, RGB255]]:
    # low, mid, high (from your current anchor setup)
    return {
        "vehicles": ((110, 130, 230), (50, 0, 255), (108, 0, 204)),
        "people": ((224, 80, 150), (255, 0, 0), (204, 68, 0)),
        "traffic_signs": ((214, 173, 91), (254, 255, 0), (190, 190, 0)),
    }

@dataclass(frozen=True)
class OKLCHAnchors:
    L: Tuple[float, float, float]
    C: Tuple[float, float, float]
    H: Tuple[float, float, float]

def build_oklch_anchors_from_rgb(
    anchors_rgb: Dict[str, Tuple[RGB255, RGB255, RGB255]]
) -> Dict[str, OKLCHAnchors]:
    out: Dict[str, OKLCHAnchors] = {}
    for cls, (low, mid, high) in anchors_rgb.items():
        L0, C0, H0 = srgb_to_oklch(low[0]/255.0, low[1]/255.0, low[2]/255.0)
        Lm, Cm, Hm = srgb_to_oklch(mid[0]/255.0, mid[1]/255.0, mid[2]/255.0)
        L1, C1, H1 = srgb_to_oklch(high[0]/255.0, high[1]/255.0, high[2]/255.0)
        out[cls] = OKLCHAnchors(L=(L0, Lm, L1), C=(C0, Cm, C1), H=(H0, Hm, H1))
    return out

@dataclass(frozen=True)
class ClassRules:
    kC_base: float = 1.0
    kC_mid_bump: float = 0.0
    L_bias: float = 0.0
    L_mid_bump: float = 0.0
    L_min: float = 0.0
    L_max: float = 1.0
    C_min: float = 0.0
    C_max: float = 0.55

DEFAULT_RULES: Dict[str, ClassRules] = {
    "vehicles": ClassRules(kC_base=0.92, kC_mid_bump=-0.03, C_max=0.50),
    "people": ClassRules(kC_base=1.08, kC_mid_bump=0.12, C_max=0.55),
    "traffic_signs": ClassRules(kC_base=0.90, kC_mid_bump=-0.02, C_max=0.45),
}

def color_from_curves(
    cls: str,
    t: float,
    anchors_oklch: Dict[str, OKLCHAnchors],
    rules: Optional[Dict[str, ClassRules]] = None,
    gamma: float = 1.0,
) -> Tuple[RGB255, bool]:
    if rules is None:
        rules = DEFAULT_RULES
    t = clamp01(t)
    if gamma != 1.0:
        t = t ** gamma

    anc = anchors_oklch[cls]
    L = pwlerp(anc.L[0], anc.L[1], anc.L[2], t)
    C = pwlerp(anc.C[0], anc.C[1], anc.C[2], t)
    H = pwhue(anc.H[0], anc.H[1], anc.H[2], t)

    r = rules.get(cls, ClassRules())
    bm = bump_mid(t)

    C2 = C * (r.kC_base * (1.0 + r.kC_mid_bump * bm))
    L2 = L + r.L_bias + r.L_mid_bump * bm + get_lightness_bias(cls, H)

    hue_factor = get_chroma_multiplier(cls, H)   # copy from first script
    C2 = C2 * hue_factor


    L2 = max(r.L_min, min(r.L_max, L2))
    C2 = max(r.C_min, min(r.C_max, C2))

    return oklch_to_rgb255(L2, C2, H)


# ---------- overlay (same as your other matrix scripts) ----------
def overlay_one_frame(frame_bgr: np.ndarray, seg_frame: Any,
                      category_colors_map: Dict[Tuple[int, int, int], str],
                      colors_rgba_by_cat: Dict[str, Tuple[int, int, int, int]]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)

    if isinstance(seg_frame, str):
        seg_frame = json.loads(seg_frame)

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
            overlay[m] = (b, g, r)
            alpha[m] = int(a)

    if not alpha.any():
        return frame_bgr

    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return (overlay.astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)

def add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)  # rows
    ap.add_argument("--cols", type=int, default=5)   # cols
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", default="matrix_OKLCH_curves_5x5.png")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    # Load video frame
    cap = cv2.VideoCapture(args.video)
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    frame_idx = int(round(args.tsec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read video frame")

    base = os.path.splitext(os.path.basename(args.video))[0]
    seg_json = os.path.join(args.seg_root, args.model, f"{base}.json")
    seg_frames = load_segmentation_frames_fast(seg_json)
    n = seg_frames.shape[0] if isinstance(seg_frames, np.ndarray) else len(seg_frames)
    seg_frame = seg_frames[min(max(frame_idx, 0), n - 1)]

    category_colors_map, *_ = get_category_colors()

    anchors_oklch = build_oklch_anchors_from_rgb(anchors_rgb_default())

    rows = args.steps
    cols = args.cols
    total = rows * cols
    if total <= 1:
        t_values = [0.5]
    else:
        t_values = [i / (total - 1) for i in range(total)]

    a_u8 = int(round(clamp01(args.alpha) * 255))

    grid_rows = []
    idx = 0
    for r in range(rows):
        tiles = []
        for c in range(cols):
            t = t_values[idx]
            idx += 1

            colors_rgba = {}
            mapped_any = False
            for cls in ["vehicles", "people", "traffic_signs"]:
                rgb, mapped = color_from_curves(cls, t, anchors_oklch, gamma=args.gamma)
                mapped_any = mapped_any or mapped
                colors_rgba[cls] = (*rgb, a_u8)

            out = overlay_one_frame(frame, seg_frame, category_colors_map, colors_rgba)
            label = f"t={t:.3f}  alpha={args.alpha:.2f}  gamma={args.gamma:.2f}"
            if mapped_any:
                label += "  gamutMapped"
            out = add_label(out, label)
            tiles.append(out)

        grid_rows.append(np.concatenate(tiles, axis=1))

    grid = np.concatenate(grid_rows, axis=0)
    cv2.imwrite(args.out, grid)
    print("Saved:", args.out)

    if args.debug:
        print("Frame idx:", frame_idx)
        print("Seg file:", seg_json)


if __name__ == "__main__":
    main()