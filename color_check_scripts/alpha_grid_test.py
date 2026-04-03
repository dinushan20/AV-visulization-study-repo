import os
import argparse
import json
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import ijson

# Import from your project
from video_coloring import get_category_colors, MASK_ID_TO_CATEGORY, _fill_overlay_and_alpha


# Fixed RGB colors (match your static palette)
# main.py defines:
# people=(142,0,0), vehicles=(60,20,220), traffic_signs=(230,230,0)
FIXED_RGB = {
    "people": (142, 0, 0),
    "vehicles": (60, 20, 220),
    "traffic_signs": (230, 230, 0),
}


def _project_chdir() -> str:
    """Ensure relative paths like static/... work no matter where the script is launched from."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    return script_dir


def _read_video_frame(video_path: str, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 0 and frame_idx >= total:
        raise ValueError(f"--frame {frame_idx} is beyond video length ({total} frames).")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()

    # Fallback if random seek fails
    if not ok:
        cap.release()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not reopen video: {video_path}")
        i = 0
        while i <= frame_idx:
            ok, frame = cap.read()
            if not ok:
                cap.release()
                raise RuntimeError(f"Failed reading frame {frame_idx} from video.")
            i += 1

    cap.release()
    return frame


def _normalize_json_item(item: Any) -> Any:
    """Some JSON streams can yield strings that are JSON-encoded; normalize to Python objects."""
    if isinstance(item, str):
        try:
            return json.loads(item)
        except Exception:
            return item
    return item


def _load_mask_memmap_if_exists(seg_json_path: str) -> np.ndarray | None:
    """
    If preprocessing created:
      <seg>.json.mask_u8.npy
    then we can mmap it and read one frame instantly.
    """
    mask_npy = seg_json_path + ".mask_u8.npy"
    if os.path.exists(mask_npy):
        return np.load(mask_npy, mmap_mode="r")
    return None


def _read_segmentation_frame(seg_json_path: str, frame_idx: int) -> Any:
    """
    Load exactly ONE segmentation frame (index-based) without loading whole JSON.
    Works for both polygon-json arrays and mask-json arrays.
    """
    # Fast path: preprocessed mask memmap exists
    mm = _load_mask_memmap_if_exists(seg_json_path)
    if mm is not None:
        if frame_idx >= mm.shape[0]:
            raise ValueError(f"Seg mask has only {mm.shape[0]} frames, requested {frame_idx}.")
        return mm[frame_idx]

    # Streaming JSON path (doesn't load full file)
    with open(seg_json_path, "r", encoding="utf-8") as f:
        for i, item in enumerate(ijson.items(f, "item")):
            if i == frame_idx:
                return _normalize_json_item(item)

    raise ValueError(f"Seg JSON ended before frame {frame_idx}: {seg_json_path}")


def _make_colors(
    visible_categories: List[str],
    bounds: Dict[str, Any],
    alpha_float: float,
    honor_a_cut: bool,
) -> Dict[str, Tuple[float, float, float, float]]:
    """
    Create the 'colors' dict expected by video_coloring overlay code:
      colors[cat] = (R, G, B, A_u8)
    If honor_a_cut is True, apply the same cutoff logic as color_video.
    """
    alpha_float = float(alpha_float)
    alpha_float = max(0.0, min(1.0, alpha_float))
    a_u8 = int(round(alpha_float * 255))

    colors: Dict[str, Tuple[float, float, float, float]] = {}
    for cat in visible_categories:
        rgb = FIXED_RGB.get(cat, (128, 128, 128))
        a_eff = a_u8

        if honor_a_cut:
            a_cut = 0
            if isinstance(bounds, dict) and cat in bounds and isinstance(bounds[cat], dict):
                a_cut = int(bounds[cat].get("a_cut", 0))
            if a_eff < a_cut:
                a_eff = 0

        colors[cat] = (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a_eff))
    return colors


def _overlay_one_frame(
    base_bgr: np.ndarray,
    seg_frame: Any,
    category_colors: Dict[Tuple[int, int, int], str],
    colors: Dict[str, Tuple[float, float, float, float]],
) -> np.ndarray:
    """Apply overlay to one frame using the same blending logic as video_coloring.py."""
    frame = base_bgr.copy()
    h, w = frame.shape[:2]

    overlay_img = np.zeros_like(frame, dtype=np.uint8)
    alpha_u8 = np.zeros((h, w), dtype=np.uint8)

    # Polygon JSON format
    if isinstance(seg_frame, dict) and "polygons" in seg_frame:
        for polygon in seg_frame.get("polygons", []):
            pen_color = polygon.get("properties", {}).get("pen", {})
            category_rgb = (pen_color.get("r"), pen_color.get("g"), pen_color.get("b"))
            if category_rgb in category_colors:
                cat_name = category_colors[category_rgb]
                rgba = colors.get(cat_name)
                if rgba and rgba[3] > 0:
                    pts_main = polygon.get("polygon")
                    if pts_main:
                        _fill_overlay_and_alpha(overlay_img, alpha_u8, pts_main, rgba)
                    outer = polygon.get("outer")
                    if outer:
                        _fill_overlay_and_alpha(overlay_img, alpha_u8, outer, rgba)
                    for inner_polygon in polygon.get("inners", []):
                        _fill_overlay_and_alpha(overlay_img, alpha_u8, inner_polygon, rgba)

    # Mask JSON format (2D list or ndarray)
    else:
        mask = np.array(seg_frame, dtype=np.int32)
        if mask.ndim == 3:
            mask = np.squeeze(mask)
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

        visible_set = set(colors.keys())
        for cls_id in np.unique(mask):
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

            rgba = colors[cat_name]
            if rgba[3] <= 0:
                continue

            m = (mask == cls_id_int)
            overlay_img[m] = (rgba[2], rgba[1], rgba[0])  # BGR
            alpha_u8[m] = int(rgba[3])

    if alpha_u8.any():
        a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
        frame = (overlay_img.astype(np.float32) * a +
                 frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)

    return frame


def _annotate(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), (0, 0, 0), thickness=-1)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _grid(images_2d: List[List[np.ndarray]]) -> np.ndarray:
    # Ensure all are same size
    h, w = images_2d[0][0].shape[:2]
    norm = []
    for row in images_2d:
        r = []
        for img in row:
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            r.append(img)
        norm.append(r)

    rows = [cv2.hconcat(r) for r in norm]
    return cv2.vconcat(rows)


def main():
    _project_chdir()

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to the original video (e.g., static/orig_videos/morning_video_01.mp4)")
    ap.add_argument("--seg_root", default="static/video_segmentation", help="Root folder containing A/B/C segmentation folders")
    ap.add_argument("--models", nargs="+", default=["A", "B", "C"], help="Model folders under seg_root (default: A B C)")
    ap.add_argument("--alphas", nargs="+", type=float, default=[1.0, 0.5, 0.1, 0.0], help="Alpha levels in [0..1]")
    ap.add_argument("--frame", type=int, default=60, help="Frame index to snapshot (default: 60)")
    ap.add_argument("--out_dir", default="static/alpha_grid_test", help="Output directory")
    args = ap.parse_args()

    video_path = args.video
    base_name = os.path.splitext(os.path.basename(video_path))[0]

    # Load category mapping + bounds from your project helper
    category_colors, _, visible_categories, _, bounds = get_category_colors()

    # Read the original video frame once
    base_frame = _read_video_frame(video_path, args.frame)

    os.makedirs(args.out_dir, exist_ok=True)

    def render_grid(honor_a_cut: bool) -> Tuple[np.ndarray, str]:
        tiles: List[List[np.ndarray]] = []
        for model in args.models:
            seg_path = os.path.join(args.seg_root, model, base_name + ".json")
            if not os.path.exists(seg_path):
                raise FileNotFoundError(f"Seg file not found: {seg_path}")

            seg_frame = _read_segmentation_frame(seg_path, args.frame)

            row_imgs: List[np.ndarray] = []
            for a in args.alphas:
                colors = _make_colors(visible_categories, bounds, a, honor_a_cut=honor_a_cut)
                out = _overlay_one_frame(base_frame, seg_frame, category_colors, colors)
                out = _annotate(out, f"Model {model} | alpha={a:.2f} | a_cut={'ON' if honor_a_cut else 'OFF'}")
                row_imgs.append(out)

            tiles.append(row_imgs)

        grid_img = _grid(tiles)
        suffix = "aCut_ON" if honor_a_cut else "aCut_OFF"
        out_path = os.path.join(args.out_dir, f"alpha_grid_{suffix}.png")
        cv2.imwrite(out_path, grid_img)
        return grid_img, out_path

    _, p1 = render_grid(honor_a_cut=True)
    _, p2 = render_grid(honor_a_cut=False)

    print("Saved:")
    print(" -", p1)
    print(" -", p2)


if __name__ == "__main__":
    main()
