
import argparse
import os
import json
import math
import inspect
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


# -------------------- basics --------------------
def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


# -------------------- sRGB <-> linear --------------------
def srgb_to_linear(u: float) -> float:
    return u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4


def linear_to_srgb(u: float) -> float:
    return 12.92 * u if u <= 0.0031308 else 1.055 * (u ** (1 / 2.4)) - 0.055


# -------------------- hue helpers --------------------
def hue_delta_deg(a: float, b: float) -> float:
    """Shortest signed distance from hue a to hue b in degrees, in [-180, 180)."""
    return ((b - a + 540.0) % 360.0) - 180.0


def hue_cos_window(h: float, center: float, halfwidth: float) -> float:
    """Smooth window in [0,1] around center hue with cosine falloff."""
    d = abs(hue_delta_deg(center, h))
    if d >= halfwidth:
        return 0.0
    x = d / halfwidth
    return 0.5 * (1.0 + math.cos(math.pi * x))


# -------------------- predetermined hue-dependent rules --------------------
def get_chroma_multiplier(cls: str, h_deg: float) -> float:
    """k_class(H): predetermined multiplier based on class + hue."""
    h = h_deg % 360.0
    if cls == "people":
        return 1.22 if (330 <= h or h <= 35) else 1.10
    if cls == "vehicles":
        return 0.88
    if cls == "traffic_signs":
        return 0.76
    return 1.0


def get_lightness_bias(cls: str, h_deg: float) -> float:
    """b_class(H): predetermined additive bias based on class + hue."""
    h = h_deg % 360.0
    if cls == "traffic_signs":
        w = hue_cos_window(h, center=95.0, halfwidth=45.0)
        return -0.05 * w
    if cls == "vehicles":
        w = hue_cos_window(h, center=255.0, halfwidth=50.0)
        return +0.02 * w
    if cls == "people":
        w = hue_cos_window(h, center=0.0, halfwidth=45.0)
        return +0.01 * w
    return 0.0


def _map_label_to_group(label: Optional[str]) -> Optional[str]:
    """Map repo-specific labels to our 3 groups."""
    if not label:
        return None
    s = str(label).strip().lower()

    # people-like
    if any(k in s for k in ["person", "pedestrian", "rider", "cyclist", "bicycl", "motorcycl", "human"]):
        return "people"

    # vehicles-like
    if any(k in s for k in ["car", "truck", "bus", "vehicle", "van", "tram", "suv", "pickup"]):
        return "vehicles"

    # traffic signs
    if any(k in s for k in ["traffic sign", "trafficsign", "sign", "stop", "yield", "speed", "limit"]):
        return "traffic_signs"

    return None


# -------------------- OKLab/OKLCH (Ottosson matrices) --------------------
M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
               [0.2119034982, 0.6806995451, 0.1073969566],
               [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
               [1.9779984951, -2.4285922050, 0.4505937099],
               [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)

M2_INV = np.array([[1.0000000, 0.3963377774, 0.2158037573],
                   [1.0000000, -0.1055613458, -0.0638541728],
                   [1.0000000, -0.0894841775, -1.2914855480]], dtype=np.float64)
M1_INV = np.array([[4.0767416621, -3.3077115913, 0.2309699292],
                   [-1.2684380046, 2.6097574011, -0.3413193965],
                   [-0.0041960863, -0.7034186147, 1.7076147010]], dtype=np.float64)


def linear_srgb_to_oklab(r: float, g: float, b: float) -> Tuple[float, float, float]:
    rgb = np.array([r, g, b], dtype=np.float64)
    lms = M1 @ rgb
    lms_ = np.cbrt(lms)
    lab = M2 @ lms_
    return float(lab[0]), float(lab[1]), float(lab[2])


def oklab_to_linear_srgb(L: float, a: float, b: float) -> Tuple[float, float, float]:
    lab = np.array([L, a, b], dtype=np.float64)
    lms_ = M2_INV @ lab
    lms = lms_ ** 3
    rgb = M1_INV @ lms
    return float(rgb[0]), float(rgb[1]), float(rgb[2])


def srgb_to_oklch(r: float, g: float, b: float) -> Tuple[float, float, float]:
    r_lin, g_lin, b_lin = srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)
    L, a, bb = linear_srgb_to_oklab(r_lin, g_lin, b_lin)
    C = math.hypot(a, bb)
    h = (math.degrees(math.atan2(bb, a)) + 360.0) % 360.0
    return L, C, h


def oklch_to_linear_srgb(L: float, C: float, h_deg: float) -> Tuple[float, float, float]:
    h = math.radians(h_deg)
    a = C * math.cos(h)
    bb = C * math.sin(h)
    return oklab_to_linear_srgb(L, a, bb)


def is_in_gamut(r: float, g: float, b: float) -> bool:
    return (0.0 <= r <= 1.0) and (0.0 <= g <= 1.0) and (0.0 <= b <= 1.0)


def gamut_map_chroma(L: float, C: float, h: float, iters: int = 24) -> Tuple[float, bool]:
    r, g, b = oklch_to_linear_srgb(L, C, h)
    if is_in_gamut(r, g, b):
        return C, False
    lo, hi = 0.0, C
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r, g, b = oklch_to_linear_srgb(L, mid, h)
        if is_in_gamut(r, g, b):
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


# -------------------- deterministic curved curves (no linear interpolation) --------------------
def bump_mid(t: float) -> float:
    t = clamp01(t)
    return 4.0 * t * (1.0 - t)


def quad_eval(y0: float, ym: float, y1: float, t: float) -> float:
    """
    Quadratic curve through anchors:
      t=0   -> y0
      t=0.5 -> ym
      t=1   -> y1
    """
    t = clamp01(t)
    a = 2.0 * (y1 + y0 - 2.0 * ym)
    b = 4.0 * ym - 3.0 * y0 - y1
    c = y0
    return (a * t + b) * t + c


def hue_delta_shortest(h0: float, h1: float) -> float:
    a = h0 % 360.0
    b = h1 % 360.0
    d = ((b - a + 540.0) % 360.0) - 180.0
    return 180.0 if d == -180.0 else d


def hue_quad(h0: float, hm: float, h1: float, t: float) -> float:
    """Hue curve with shortest-arc unwrapping then quadratic then wrap."""
    h0u = h0 % 360.0
    hmu = h0u + hue_delta_shortest(h0u, hm)
    h1u = hmu + hue_delta_shortest(hmu, h1)
    hu = quad_eval(h0u, hmu, h1u, t)
    return hu % 360.0


# -------------------- anchors + rules --------------------
def anchors_rgb_default() -> Dict[str, Tuple[RGB255, RGB255, RGB255]]:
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
        L0, C0, H0 = srgb_to_oklch(low[0] / 255.0, low[1] / 255.0, low[2] / 255.0)
        Lm, Cm, Hm = srgb_to_oklch(mid[0] / 255.0, mid[1] / 255.0, mid[2] / 255.0)
        L1, C1, H1 = srgb_to_oklch(high[0] / 255.0, high[1] / 255.0, high[2] / 255.0)
        out[cls] = OKLCHAnchors(L=(L0, Lm, L1), C=(C0, Cm, C1), H=(H0, Hm, H1))
    return out


@dataclass(frozen=True)
class ClassRules:
    kC_base: float = 1.0
    kC_mid_bump: float = 0.0
    L_bias: float = 0.0
    L_mid_bump: float = 0.0
    C_min: float = 0.0
    C_max: float = 0.4
    L_min: float = 0.25
    L_max: float = 0.95


DEFAULT_RULES: Dict[str, ClassRules] = {
    "people": ClassRules(kC_base=1.06, kC_mid_bump=0.30, L_bias=0.00, L_mid_bump=0.00, C_min=0.02, C_max=0.42),
    "vehicles": ClassRules(kC_base=0.92, kC_mid_bump=0.10, L_bias=0.00, L_mid_bump=0.00, C_min=0.02, C_max=0.35),
    "traffic_signs": ClassRules(kC_base=0.85, kC_mid_bump=0.06, L_bias=-0.01, L_mid_bump=0.00, C_min=0.02, C_max=0.30),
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
        t = t ** gamma  # keep gamma fixed if you want "only t"

    anc = anchors_oklch[cls]
    L = quad_eval(anc.L[0], anc.L[1], anc.L[2], t)
    C = quad_eval(anc.C[0], anc.C[1], anc.C[2], t)
    H = hue_quad(anc.H[0], anc.H[1], anc.H[2], t)

    r = rules.get(cls, ClassRules())
    bm = bump_mid(t)

    # deterministic gC(t)
    C2 = C * (r.kC_base * (1.0 + r.kC_mid_bump * bm))
    # deterministic gL(t) + hue bias b_class(H)
    L2 = L + r.L_bias + r.L_mid_bump * bm + get_lightness_bias(cls, H)

    # k_class(H)
    C2 = C2 * get_chroma_multiplier(cls, H)

    # clamp
    L2 = max(r.L_min, min(r.L_max, L2))
    C2 = max(r.C_min, min(r.C_max, C2))

    return oklch_to_rgb255(L2, C2, H)


# -------------------- category color normalization (best-effort; never hard-fails) --------------------
def _normalize_category_colors(cat_colors: Any) -> Dict[Tuple[int, int, int], str]:
    """
    Normalize get_category_colors() to {(r,g,b) -> name}.
    Best-effort: if unknown format, returns {} and we fall back to labels / masks.
    """
    out: Dict[Tuple[int, int, int], str] = {}

    def add(rgb_like: Any, name_like: Any):
        if name_like is None:
            return
        name = str(name_like)
        if isinstance(rgb_like, (list, tuple)) and len(rgb_like) >= 3:
            out[(int(rgb_like[0]), int(rgb_like[1]), int(rgb_like[2]))] = name
            return
        if isinstance(rgb_like, dict):
            if "rgb" in rgb_like and isinstance(rgb_like["rgb"], (list, tuple)) and len(rgb_like["rgb"]) >= 3:
                v = rgb_like["rgb"]
                out[(int(v[0]), int(v[1]), int(v[2]))] = name
                return
            if all(k in rgb_like for k in ("r", "g", "b")):
                out[(int(rgb_like["r"]), int(rgb_like["g"]), int(rgb_like["b"]))] = name
                return
            if "pen" in rgb_like and isinstance(rgb_like["pen"], dict) and all(k in rgb_like["pen"] for k in ("r","g","b")):
                p = rgb_like["pen"]
                out[(int(p["r"]), int(p["g"]), int(p["b"]))] = name
                return
        if isinstance(rgb_like, str):
            s = rgb_like.replace("(", "").replace(")", "").replace("[", "").replace("]", "")
            parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
            if len(parts) >= 3 and all(p.lstrip("-").isdigit() for p in parts[:3]):
                out[(int(parts[0]), int(parts[1]), int(parts[2]))] = name

    try:
        if isinstance(cat_colors, dict):
            for k, v in cat_colors.items():
                # {name: [r,g,b]} or {name: {r,g,b}}
                if isinstance(k, str):
                    add(v, k)
                # {(r,g,b): name}
                elif isinstance(k, (list, tuple)) and len(k) >= 3:
                    add(k, v)
            return out

        if isinstance(cat_colors, (list, tuple)):
            for item in cat_colors:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("category") or item.get("label") or item.get("class")
                    rgb = item.get("rgb") or item.get("color") or item.get("pen")
                    add(rgb, name)
                elif isinstance(item, (list, tuple)):
                    if len(item) == 2:
                        if isinstance(item[0], str):
                            add(item[1], item[0])
                        elif isinstance(item[1], str):
                            add(item[0], item[1])
                    elif len(item) >= 4:
                        if all(isinstance(item[i], (int, np.integer)) for i in range(3)):
                            add((int(item[0]), int(item[1]), int(item[2])), item[3])
            return out
    except Exception:
        return {}

    return out


# -------------------- overlay helpers --------------------
def overlay_one_frame(
    frame_bgr: np.ndarray,
    seg_frame: Any,
    category_colors_map: Dict[Tuple[int, int, int], str],
    colors_rgba_by_cat: Dict[str, Tuple[int, int, int, float]],
    debug: bool = False,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    overlay = np.zeros_like(frame_bgr, dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.uint8)

    if isinstance(seg_frame, str):
        try:
            seg_frame = json.loads(seg_frame)
        except Exception:
            pass

    # Polygon JSON format
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        skipped = 0
        used = 0
        for poly in seg_frame.get("polygons", []):
            props = poly.get("properties", {}) if isinstance(poly, dict) else {}
            pen = props.get("pen", {}) if isinstance(props, dict) else {}
            rgb = (pen.get("r"), pen.get("g"), pen.get("b"))

            label = (
                (props.get("label") if isinstance(props, dict) else None)
                or (props.get("category") if isinstance(props, dict) else None)
                or (props.get("class") if isinstance(props, dict) else None)
                or (props.get("name") if isinstance(props, dict) else None)
                or poly.get("label")
                or poly.get("category")
                or poly.get("class")
                or poly.get("name")
            )

            cat = _map_label_to_group(label)

            if cat is None and rgb[0] is not None and rgb[1] is not None and rgb[2] is not None:
                key = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                if key in category_colors_map:
                    raw = category_colors_map[key]
                    cat = _map_label_to_group(raw) or raw

            if cat is None:
                skipped += 1
                continue

            rgba = colors_rgba_by_cat.get(cat)
            if rgba is None:
                skipped += 1
                continue

            r, g, b, a = rgba
            if a <= 0:
                skipped += 1
                continue

            pts = poly.get("polygon")
            if pts:
                _fill_overlay_and_alpha(overlay, alpha, pts, (r, g, b, a))
                used += 1
            outer = poly.get("outer")
            if outer:
                _fill_overlay_and_alpha(overlay, alpha, outer, (r, g, b, a))
                used += 1

        if debug:
            print(f"[debug] polygon mode: used={used}, skipped={skipped}, category_map_entries={len(category_colors_map)}")

    else:
        # Mask format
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
            overlay[m] = (b, g, r)  # BGR
            alpha[m] = int(round(float(a) * 255))

        if debug:
            print(f"[debug] mask mode: unique_ids={len(np.unique(mask))}, visible_groups={sorted(list(visible))}")

    out = frame_bgr.copy()
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    out = (out.astype(np.float32) * (1.0 - a) + overlay.astype(np.float32) * a).astype(np.uint8)
    return out


def make_grid(images, rows: int, cols: int) -> np.ndarray:
    assert len(images) == rows * cols
    ih, iw = images[0].shape[:2]
    grid = np.zeros((rows * ih, cols * iw, 3), dtype=np.uint8)
    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        grid[r * ih:(r + 1) * ih, c * iw:(c + 1) * iw] = img
    return grid


# -------------------- segmentation loading (robust to both signatures) --------------------
def _unwrap_loader_return(ret: Any) -> Tuple[Any, Optional[str]]:
    """Loader may return frames, (frames, json_path), or other tuples."""
    if isinstance(ret, tuple) and len(ret) >= 1:
        frames = ret[0]
        seg_json = ret[1] if len(ret) >= 2 and isinstance(ret[1], str) else None
        return frames, seg_json
    return ret, None


def _select_frames_for_video(frames: Any, video_base: str) -> Any:
    """If frames is dict, pick by video_base, else return as-is."""
    if isinstance(frames, dict):
        if video_base in frames:
            return frames[video_base]
        for k in frames.keys():
            if str(k).startswith(video_base):
                return frames[k]
        return next(iter(frames.values()))
    return frames


def load_seg_frame_for_video(seg_root: str, model: str, video_path: str, frame_idx: int) -> Tuple[Any, str]:
    """
    Works with both:
      load_segmentation_frames_fast(path_or_dir)    # 1 arg
      load_segmentation_frames_fast(seg_root, model) # 2 args
    """
    video_base = os.path.splitext(os.path.basename(video_path))[0]

    sig = inspect.signature(load_segmentation_frames_fast)
    params = [p for p in sig.parameters.values()
              if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    npos = len(params)

    seg_dir_model = os.path.join(seg_root, model)
    seg_input_primary = seg_dir_model if os.path.isdir(seg_dir_model) else seg_root

    if npos >= 2:
        ret = load_segmentation_frames_fast(seg_root, model)
        frames, seg_json = _unwrap_loader_return(ret)
        frames = _select_frames_for_video(frames, video_base)
        n = frames.shape[0] if hasattr(frames, "shape") else len(frames)
        seg_frame = frames[min(max(frame_idx, 0), n - 1)]
        return seg_frame, (seg_json or seg_input_primary)

    # 1-arg variant: pass directory or json file
    ret = load_segmentation_frames_fast(seg_input_primary)
    frames, seg_json = _unwrap_loader_return(ret)
    frames = _select_frames_for_video(frames, video_base)
    n = frames.shape[0] if hasattr(frames, "shape") else len(frames)
    seg_frame = frames[min(max(frame_idx, 0), n - 1)]
    return seg_frame, (seg_json or seg_input_primary)


# -------------------- CLI --------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seg_root", required=True)
    ap.add_argument("--model", default="A")
    ap.add_argument("--tsec", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    frame_idx = int(round(args.tsec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame at tsec={args.tsec} (frame_idx={frame_idx})")

    frame_bgr = frame

    # Segmentation frame
    seg_frame, seg_src = load_seg_frame_for_video(args.seg_root, args.model, args.video, frame_idx)

    # category colors map: best-effort only; may be empty; do NOT crash
    try:
        cat_colors = get_category_colors()
    except Exception as e:
        cat_colors = None
        if args.debug:
            print("[debug] get_category_colors() failed:", repr(e))

    category_colors_map = _normalize_category_colors(cat_colors)

    if args.debug:
        print("[debug] Seg source used:", seg_src)
        print("[debug] category_colors_map entries:", len(category_colors_map))
        if cat_colors is not None:
            try:
                preview = repr(cat_colors)
                print("[debug] get_category_colors() type:", type(cat_colors))
                print("[debug] get_category_colors() preview:", preview[:400])
            except Exception:
                pass
        print("[debug] seg_frame type:", type(seg_frame))
        if isinstance(seg_frame, dict):
            print("[debug] seg_frame keys:", list(seg_frame.keys())[:20])

    # anchors OKLCH
    anchors_oklch = build_oklch_anchors_from_rgb(anchors_rgb_default())

    rows = args.steps
    cols = args.cols
    ts = np.linspace(0.0, 1.0, rows * cols)

    images = []
    for t in ts:
        colors_rgba_by_cat: Dict[str, Tuple[int, int, int, float]] = {}
        mapped_flags: Dict[str, bool] = {}

        for cls in ["vehicles", "people", "traffic_signs"]:
            rgb, mapped = color_from_curves(cls, float(t), anchors_oklch, gamma=args.gamma)
            colors_rgba_by_cat[cls] = (rgb[0], rgb[1], rgb[2], float(args.alpha))
            mapped_flags[cls] = bool(mapped)

        out = overlay_one_frame(
            frame_bgr,
            seg_frame,
            category_colors_map,
            colors_rgba_by_cat,
            debug=args.debug,
        )

        mf = f"V={int(mapped_flags['vehicles'])} P={int(mapped_flags['people'])} T={int(mapped_flags['traffic_signs'])}"
        label = f"t={t:.3f} alpha={args.alpha:.2f} gamma={args.gamma:.2f} gamutMap[{mf}]"
        cv2.putText(out, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        images.append(out)

    grid = make_grid(images, rows=rows, cols=cols)
    cv2.imwrite(args.out, grid)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
