import argparse
import os
import json
import math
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


# ---------- Hue helpers ----------
def hue_delta_deg(a: float, b: float) -> float:
    return ((b - a + 540.0) % 360.0) - 180.0

def hue_cos_window(h: float, center: float, halfwidth: float) -> float:
    d = abs(hue_delta_deg(center, h))
    if d >= halfwidth:
        return 0.0
    x = d / halfwidth
    return 0.5 * (1.0 + math.cos(math.pi * x))

def hue_lerp_shortest(h0: float, h1: float, u: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = ((b - a + 540.0) % 360.0) - 180.0
    return (a + d * u) % 360.0

def quadratic_interp(t: float, y0: float, y_mid: float, y1: float) -> float:
    """Quadratic interpolation through (0,y0) → (0.5,y_mid) → (1,y1).
    Perfectly smooth (C¹ continuous) at the midpoint."""
    # Equivalent to your original but more common/compact form
    return (2*t*t - 3*t + 1)*y0 + (-4*t*t + 4*t)*y_mid + (2*t*t - t)*y1


def quadratic_hue(t: float, h0: float, hm: float, h1: float) -> float:
    """Quadratic hue interpolation through mid, using shortest-path deltas
    (so it never takes the long way around the color wheel)."""
    d0m = hue_delta_deg(h0, hm)
    dm1 = hue_delta_deg(hm, h1)
    total_delta = d0m + dm1
    delta = quadratic_interp(t, 0.0, d0m, total_delta)
    return (h0 + delta) % 360.0
# ---------- Deterministic per-class hue rules ----------
def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    """
    k_class(H): hue-dependent chroma gain.
    """
    h = h_deg % 360.0
    if cls == "people":
        return 1.22 if (330 <= h or h <= 35) else 1.10
    if cls == "vehicles":
        return 0.88
    if cls == "traffic_signs":
        return 0.76
    return 1.0

def get_lightness_bias(cls: str, h_deg: float) -> float:
    """
    b_class(H): hue-dependent lightness offset.
    """
    h = h_deg % 360.0
    if cls == "traffic_signs":
        return -0.03 * hue_cos_window(h, center=95.0, halfwidth=40.0)
    if cls == "vehicles":
        return +0.02 * hue_cos_window(h, center=250.0, halfwidth=60.0)
    if cls == "people":
        return -0.01 * hue_cos_window(h, center=0.0, halfwidth=45.0)
    return 0.0


# ---------- OKLab / OKLCH conversion ----------
M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float64,
)
M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float64,
)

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


# ---------- Misc ----------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x

def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t

def bump_mid(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)


# ---------- Anchors ----------
def anchors_rgb_default() -> Dict[str, Tuple[RGB255, RGB255]]:
    return {
        "vehicles":      ((110, 130, 230), (108, 0, 204)),
        "people":        ((224, 80, 150),  (204, 68, 0)),
        "traffic_signs": ((214, 173, 91),  (190, 190, 0)),
    }

# REQUIRED: explicit mid anchors for ALL classes (3-anchor path only).
MID_ANCHORS_OKLCH: Dict[str, Tuple[float, float, float]] = {
    "people":        (0.62795536, 0.25768331, 29.233885),
    "vehicles":      (0.55,       0.20,       260.0),
    "traffic_signs": (0.80,       0.16,        95.0),
}

# Optional per-class endpoint widening around the SAME midpoint anchor.
# This keeps the midpoint (and the 6-parameter model) unchanged, but makes low/high more extreme.
# Format: (low_scale, high_scale) per channel.
# RANGE_EXPANSION: Dict[str, Dict[str, Tuple[float, float]]] = {
#     "vehicles": {"L": (1.10, 1.10), "C": (1.20, 1.20), "H": (1.00, 1.00)},
#     "people": {"L": (1.08, 1.10), "C": (1.08, 1.10), "H": (1.00, 1.00)},
#     "traffic_signs": {"L": (1.10, 1.12), "C": (1.06, 1.08), "H": (1.00, 1.00)},
# }

# RANGE_EXPANSION: Dict[str, Dict[str, Tuple[float, float]]] = {
#     "vehicles":      {"L": (1.40, 1.40), "C": (1.50, 1.50), "H": (1.00, 1.00)},
#     "people":        {"L": (1.35, 1.40), "C": (1.40, 1.45), "H": (1.00, 1.00)},
#     "traffic_signs": {"L": (1.35, 1.40), "C": (1.30, 1.35), "H": (1.00, 1.00)},
# }

RANGE_EXPANSION: Dict[str, Dict[str, Tuple[float, float]]] = {
    "vehicles":      {"L": (1.35, 1.35), "C": (1.50, 1.50), "H": (1.15, 1.15)},
    "people":        {"L": (1.30, 1.35), "C": (1.35, 1.40), "H": (1.10, 1.10)},
    "traffic_signs": {"L": (1.30, 1.35), "C": (1.25, 1.30), "H": (1.10, 1.10)},
}


def expand_around_mid(low: float, mid: float, high: float, s_low: float = 1.0, s_high: float = 1.0) -> Tuple[float, float]:
    """Expand low/high around the same midpoint for linear channels (L, C)."""
    low_new = mid + s_low * (low - mid)
    high_new = mid + s_high * (high - mid)
    return low_new, high_new

def expand_hue_around_mid(h_low: float, h_mid: float, h_high: float, s_low: float = 1.0, s_high: float = 1.0) -> Tuple[float, float]:
    """Expand endpoint hues around the midpoint hue using shortest-arc deltas."""
    d_low = hue_delta_deg(h_mid, h_low)
    d_high = hue_delta_deg(h_mid, h_high)
    h_low_new = (h_mid + s_low * d_low) % 360.0
    h_high_new = (h_mid + s_high * d_high) % 360.0
    return h_low_new, h_high_new


@dataclass(frozen=True)
class ClassRules:
    L_min: float = 0.0
    L_max: float = 1.0
    C_min: float = 0.0
    C_max: float = 0.55
    kC_mid_boost: float = 0.0
    L_mid_boost: float = 0.0

DEFAULT_RULES: Dict[str, ClassRules] = {
    "vehicles":      ClassRules(C_max=0.50, kC_mid_boost=0.04),
    "people":        ClassRules(C_max=0.55, kC_mid_boost=0.18),
    "traffic_signs": ClassRules(C_max=0.45, kC_mid_boost=0.06),
}


@dataclass(frozen=True)
class OKLCHAnchors3:
    L: Tuple[float, float, float]  # (low, mid, high)
    C: Tuple[float, float, float]  # (low, mid, high)
    H: Tuple[float, float, float]  # (low, mid, high)


def build_oklch_anchors_from_rgb_3anchors(
    anchors_rgb: Dict[str, Tuple[RGB255, RGB255]],
    mid_oklch: Dict[str, Tuple[float, float, float]],
    rules: Dict[str, ClassRules],
    range_expansion: Optional[Dict[str, Dict[str, Tuple[float, float]]]] = None,
) -> Dict[str, OKLCHAnchors3]:
    out: Dict[str, OKLCHAnchors3] = {}
    if range_expansion is None:
        range_expansion = RANGE_EXPANSION

    for cls, (low, high) in anchors_rgb.items():
        if cls not in mid_oklch:
            raise ValueError(f"Missing required mid anchor for '{cls}' in MID_ANCHORS_OKLCH")

        # low/high OKLCH from RGB anchors (display-space endpoints)
        L0_disp, C0_disp, H0_disp = srgb_to_oklch(low[0] / 255.0, low[1] / 255.0, low[2] / 255.0)
        L1_disp, C1_disp, H1_disp = srgb_to_oklch(high[0] / 255.0, high[1] / 255.0, high[2] / 255.0)

        # mid anchor (explicit target)
        Lm_tgt, Cm_tgt, Hm = mid_oklch[cls]
        r = rules.get(cls, ClassRules())

        # Widen low/high endpoints around the SAME midpoint (class-specific)
        exp = range_expansion.get(cls, {})
        sL_low, sL_high = exp.get("L", (1.0, 1.0))
        sC_low, sC_high = exp.get("C", (1.0, 1.0))
        sH_low, sH_high = exp.get("H", (1.0, 1.0))

        L0_tgt, L1_tgt = expand_around_mid(L0_disp, Lm_tgt, L1_disp, sL_low, sL_high)
        C0_tgt, C1_tgt = expand_around_mid(C0_disp, Cm_tgt, C1_disp, sC_low, sC_high)
        H0_tgt, H1_tgt = expand_hue_around_mid(H0_disp, Hm, H1_disp, sH_low, sH_high)

        # Clamp widened targets to class bounds before inverse shaping
        eps = 1e-6
        L0_tgt = max(r.L_min + eps, min(r.L_max - eps, L0_tgt))
        L1_tgt = max(r.L_min + eps, min(r.L_max - eps, L1_tgt))
        C0_tgt = max(r.C_min + eps, min(r.C_max - eps, C0_tgt))
        C1_tgt = max(r.C_min + eps, min(r.C_max - eps, C1_tgt))

        # endpoint compensation (undo k_class and b_class at widened endpoints)
        k0 = get_chroma_multiplier(cls, H0_tgt)
        b0 = get_lightness_bias(cls, H0_tgt)
        k1 = get_chroma_multiplier(cls, H1_tgt)
        b1 = get_lightness_bias(cls, H1_tgt)

        L0_raw = L0_tgt - b0
        C0_raw = C0_tgt / max(1e-12, k0)
        L1_raw = L1_tgt - b1
        C1_raw = C1_tgt / max(1e-12, k1)

        bm = bump_mid(0.5)  # == 1
        k = get_chroma_multiplier(cls, Hm)
        b = get_lightness_bias(cls, Hm)

        # Undo the same shaping applied later in color_from_curves_3anchors()
        Lm_raw = Lm_tgt - b - (r.L_mid_boost * bm)
        Cm_raw = Cm_tgt / max(1e-12, (k * (1.0 + r.kC_mid_boost * bm)))

        out[cls] = OKLCHAnchors3(
            L=(L0_raw, Lm_raw, L1_raw),
            C=(C0_raw, Cm_raw, C1_raw),
            H=(H0_tgt, Hm, H1_tgt),
        )

    return out


def color_from_curves_3anchors(
    cls: str,
    t: float,
    anchors_oklch: Dict[str, OKLCHAnchors3],
    rules: Optional[Dict[str, ClassRules]] = None,
    gamma: float = 1.0,
) -> Tuple[RGB255, bool]:
    if rules is None:
        rules = DEFAULT_RULES
    
    # gamma applied globally (as before)
    t = clamp01(t ** gamma if gamma != 1.0 else t)
    
    anc = anchors_oklch[cls]

    # === SMOOTH QUADRATIC (C¹ continuous at t=0.5) ===
    L = quadratic_interp(t, *anc.L)
    C = quadratic_interp(t, *anc.C)
    H = quadratic_hue(t, *anc.H)

    r = rules.get(cls, ClassRules())
    bm = bump_mid(t)

    # hue-dependent shaping + mid boost (unchanged, perfect as-is)
    k = get_chroma_multiplier(cls, H)
    b = get_lightness_bias(cls, H)

    C2 = C * k * (1.0 + r.kC_mid_boost * bm)
    L2 = L + b + r.L_mid_boost * bm

    L2 = max(r.L_min, min(r.L_max, L2))
    C2 = max(r.C_min, min(r.C_max, C2))

    return oklch_to_rgb255(L2, C2, H)


# ---------- overlay & labeling ----------
def overlay_one_frame(
    frame_bgr: np.ndarray,
    seg_frame: Any,
    category_colors_map: Dict[Tuple[int, int, int], str],
    colors_rgba_by_cat: Dict[str, Tuple[int, int, int, int]],
) -> np.ndarray:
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
            rr, gg, bb, aa = colors_rgba_by_cat[cat]
            m = (mask == cls_id)
            overlay[m] = (bb, gg, rr)
            alpha[m] = int(aa)

    if not alpha.any():
        return frame_bgr

    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return (overlay.astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)

def add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", default="matrix_OKLCH_hybrid_3anchors.png")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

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

    anchors_oklch = build_oklch_anchors_from_rgb_3anchors(
        anchors_rgb=anchors_rgb_default(),
        mid_oklch=MID_ANCHORS_OKLCH,
        rules=DEFAULT_RULES,
        range_expansion=RANGE_EXPANSION,
    )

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
    for _r in range(rows):
        tiles = []
        for _c in range(cols):
            t = t_values[idx]
            idx += 1

            colors_rgba: Dict[str, Tuple[int, int, int, int]] = {}
            mapped_any = False
            for cls in ["vehicles", "people", "traffic_signs"]:
                rgb, mapped = color_from_curves_3anchors(cls, t, anchors_oklch, gamma=args.gamma)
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

        print("\n--- Range expansion (configured) ---")
        for cls in ["vehicles", "people", "traffic_signs"]:
            print(f"  {cls}: {RANGE_EXPANSION.get(cls, {})}")

        print("\n--- Anchor sanity check (curve output) ---")
        for cls in ["vehicles", "people", "traffic_signs"]:
            print(f"\n[{cls}]")
            for t_test in [0.0, 0.5, 1.0]:
                rgb, mapped = color_from_curves_3anchors(cls, t_test, anchors_oklch, gamma=args.gamma)
                Lc, Cc, Hc = srgb_to_oklch(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
                mm = " (gamutMapped)" if mapped else ""
                print(f"  t={t_test:.1f}: RGB255={rgb}{mm}  ->  OKLCH≈({Lc:.4f}, {Cc:.4f}, {Hc:.1f})")


if __name__ == "__main__":
    main()