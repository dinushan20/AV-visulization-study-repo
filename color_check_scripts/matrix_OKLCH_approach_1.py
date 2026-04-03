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


# ---------- Approach 1 note ----------
# This script implements Approach 1: deterministic per-class curves gC_class(t) and gL_class(t)
# that depend ONLY on t (and class), not on hue. Hue is still interpolated by shortest arc.

# ---------- OKLab / OKLCH ----------
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)

M2 = np.array([[ 0.2104542553, 0.7936177850, -0.0040720468],
               [ 1.9779984951, -2.4285922050, 0.4505937099],
               [ 0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)

M2_INV = np.array([[ 1.0000000000, 0.3963377774, 0.2158037573],
                   [ 1.0000000000, -0.1055613458, -0.0638541728],
                   [ 1.0000000000, -0.0894841775, -1.2914855480]], dtype=np.float64)

M1_INV = np.array([[ 4.0767416621, -3.3077115913, 0.2309699292],
                   [-1.2684380046, 2.6097574011, -0.3413193965],
                   [-0.0041960863, -0.7034186147, 1.7076147010]], dtype=np.float64)

def cbrt(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** (1.0 / 3.0)

def linear_srgb_to_oklab(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rgb = np.array([r, g, b], dtype=np.float64)
    lms = M1 @ rgb
    lms_c = cbrt(lms)
    Lab = M2 @ lms_c
    return float(Lab[0]), float(Lab[1]), float(Lab[2])

def oklab_to_linear_srgb(L: float, a: float, b: float) -> Tuple[float, float, float]:
    Lab = np.array([L, a, b], dtype=np.float64)
    lms_c = M2_INV @ Lab
    lms = lms_c ** 3
    rgb = M1_INV @ lms
    return float(rgb[0]), float(rgb[1]), float(rgb[2])

def srgb_to_oklch(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rl, gl, bl = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    L, a, bb = linear_srgb_to_oklab(rl, gl, bl)
    C = math.sqrt(a * a + bb * bb)
    h = math.degrees(math.atan2(bb, a)) % 360.0
    return L, C, h

def oklch_to_linear_srgb(L: float, C: float, h_deg: float) -> Tuple[float, float, float]:
    h = math.radians(h_deg)
    a = C * math.cos(h)
    b = C * math.sin(h)
    return oklab_to_linear_srgb(L, a, b)

def in_gamut_linear(rgb: Tuple[float, float, float]) -> bool:
    r, g, b = rgb
    return (0.0 <= r <= 1.0) and (0.0 <= g <= 1.0) and (0.0 <= b <= 1.0)

def gamut_map_chroma(L: float, C: float, h_deg: float, iters: int = 16) -> Tuple[float, bool]:
    """Binary search chroma down until in-gamut (keeps hue/lightness)."""
    if C <= 0.0:
        return 0.0, False
    rgb = oklch_to_linear_srgb(L, C, h_deg)
    if in_gamut_linear(rgb):
        return C, False

    lo, hi = 0.0, C
    mapped = True
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rgb_mid = oklch_to_linear_srgb(L, mid, h_deg)
        if in_gamut_linear(rgb_mid):
            lo = mid
        else:
            hi = mid
    return lo, mapped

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

def hue_lerp_shortest(h0: float, h1: float, u: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = ((b - a + 540.0) % 360.0) - 180.0
    return (a + d * u) % 360.0


# ---------- 2 anchors + per-class time curves (Approach 1) ----------
def anchors_rgb_default() -> Dict[str, Tuple[RGB255, RGB255]]:
    return {
        "vehicles":      ((110, 130, 230), (108, 0, 204)),
        "people":        ((224, 80, 150),  (204, 68, 0)),
        "traffic_signs": ((214, 173, 91),  (190, 190, 0)),
    }

@dataclass(frozen=True)
class OKLCHAnchors:
    L: Tuple[float, float]   # (L_low, L_high)
    C: Tuple[float, float]   # (C_low, C_high)
    H: Tuple[float, float]   # (H_low, H_high)

def build_oklch_anchors_from_rgb(
    anchors_rgb: Dict[str, Tuple[RGB255, RGB255]]
) -> Dict[str, OKLCHAnchors]:
    """Convert low/high RGB anchors into OKLCH anchors.

    Approach 1: anchors are used directly (no hue-conditioned compensation).
    """
    out: Dict[str, OKLCHAnchors] = {}
    for cls, (low, high) in anchors_rgb.items():
        L0, C0, H0 = srgb_to_oklch(low[0] / 255.0, low[1] / 255.0, low[2] / 255.0)
        L1, C1, H1 = srgb_to_oklch(high[0] / 255.0, high[1] / 255.0, high[2] / 255.0)
        out[cls] = OKLCHAnchors(L=(L0, L1), C=(C0, C1), H=(H0, H1))
    return out


@dataclass(frozen=True)
class ClassRules:
    L_min: float = 0.0
    L_max: float = 1.0
    C_min: float = 0.0
    C_max: float = 0.55
    kC_mid_boost: float = 0.0     # controls gC_class(t) strength
    L_mid_boost: float = 0.0      # controls gL_class(t) strength

DEFAULT_RULES: Dict[str, ClassRules] = {
    "vehicles":      ClassRules(C_max=0.50, kC_mid_boost=0.04),
    "people":        ClassRules(C_max=0.55, kC_mid_boost=0.18),
    "traffic_signs": ClassRules(C_max=0.45, kC_mid_boost=0.06),
}

def bump_mid(t: float) -> float:
    """A smooth mid bump in [0,1] peaking at t=0.5, zero at endpoints."""
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)

def color_from_curves(
    cls: str,
    t: float,
    anchors_oklch: Dict[str, OKLCHAnchors],
    rules: Optional[Dict[str, ClassRules]] = None,
    gamma: float = 1.0,
) -> Tuple[RGB255, bool]:
    """Approach 1 color curve:
    H(t) = hue_lerp_shortest(H0, H1, t)
    C(t) = lerp(C0, C1, t) * gC_class(t)
    L(t) = lerp(L0, L1, t) + gL_class(t)
    """
    if rules is None:
        rules = DEFAULT_RULES
    t = clamp01(t ** gamma if gamma != 1.0 else t)

    anc = anchors_oklch[cls]
    L = lerp(anc.L[0], anc.L[1], t)
    C = lerp(anc.C[0], anc.C[1], t)
    H = hue_lerp_shortest(anc.H[0], anc.H[1], t)

    r = rules.get(cls, ClassRules())
    bm = bump_mid(t)

    # Apply time-only per-class curves (Approach 1)
    # gC_class(t): multiplicative chroma gain (keeps endpoints unchanged)
    # gL_class(t): additive lightness bias
    gC = 1.0 + r.kC_mid_boost * bm
    gL = r.L_mid_boost * bm

    C2 = C * gC
    L2 = L + gL

    # Class bounds + gamut map
    L2 = max(r.L_min, min(r.L_max, L2))
    C2 = max(r.C_min, min(r.C_max, C2))

    return oklch_to_rgb255(L2, C2, H)


# ---------- overlay & labeling (unchanged) ----------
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

# ---------- Stats printing (Low/Mid/High) ----------
def rgb255_to_hex(rgb: RGB255) -> str:
    r, g, b = rgb
    return f"#{r:02X}{g:02X}{b:02X}"

def rgb255_to_srgb01(rgb: RGB255) -> Tuple[float, float, float]:
    r, g, b = rgb
    return (r / 255.0, g / 255.0, b / 255.0)

def print_color_stats(
    anchors_oklch,
    gamma: float,
    t_values=(0.0, 0.5, 1.0),
    classes=("vehicles", "people", "traffic_signs"),
) -> None:
    print("\n================ COLOR STATS (t = 0, 0.5, 1) ================\n")
    print(f"gamma = {gamma:.3f}")
    print("Fields: RGB255, sRGB01, HEX, OKLCH (L,C,H), plus mapped flag\n")

    for cls in classes:
        print(f"[{cls}]")
        for t in t_values:
            rgb255, mapped = color_from_curves(cls, t, anchors_oklch, gamma=gamma)

            sr, sg, sb = rgb255_to_srgb01(rgb255)
            L, C, H_deg = srgb_to_oklch(sr, sg, sb)
            H_turn = H_deg / 360.0

            print(f"  t = {t:0.2f}   mapped = {mapped}")
            print(f"    RGB255 : {rgb255}")
            print(f"    sRGB01 : ({sr:.6f}, {sg:.6f}, {sb:.6f})")
            print(f"    HEX   : {rgb255_to_hex(rgb255)}")
            print(f"    OKLCH : (L={L:.6f}, C={C:.6f}, H_deg={H_deg:.2f}, H_turn={H_turn:.6f})")
            print(f"    Lightness(L)={L:.6f}  Chroma(C)={C:.6f}  Hue={H_deg:.2f}° ({H_turn:.6f} turn)")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", default="static/video_segmentation")
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", default="matrix_OKLCH_approach1_5x5.png")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--print_stats", action="store_true", help="Print Low/Mid/High (t=0,0.5,1) color stats")
    ap.add_argument("--stats_only", action="store_true", help="Only print stats, then exit (no image rendering)")
    args = ap.parse_args()

    # Build OKLCH anchors (2 per class)
    anchors_oklch = build_oklch_anchors_from_rgb(anchors_rgb_default())

    if args.print_stats:
        print_color_stats(anchors_oklch, gamma=args.gamma)
        if args.stats_only:
            return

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

    # Build OKLCH anchors (2 per class)
    #anchors_oklch = build_oklch_anchors_from_rgb(anchors_rgb_default())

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