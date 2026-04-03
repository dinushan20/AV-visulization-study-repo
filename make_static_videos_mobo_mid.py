import argparse
import json
import os
from pathlib import Path
import math

import cv2
import numpy as np

try:
    import ijson
except Exception:
    ijson = None

# Cityscapes-style label ids -> (base_name, group_name)
MASK_ID_TO_CATEGORY = {
    5:  ("pole",          "traffic_signs"),
    6:  ("traffic light", "traffic_signs"),
    7:  ("traffic sign",  "traffic_signs"),
    11: ("person",        "people"),
    12: ("rider",         "people"),
    13: ("car",           "vehicles"),
    14: ("truck",         "vehicles"),
    15: ("bus",           "vehicles"),
    16: ("train",         "vehicles"),
    17: ("motorcycle",    "people"),
    18: ("bicycle",       "people"),
}

# --- Exact midpoint display colors from your current main.py MOBO logic at t=0.5 ---
# vehicles      -> (28, 105, 227)
# people        -> (255, 0, 0)
# traffic_signs -> (222, 187, 25)
MOBO_MID_RGB = {
    "vehicles": (28, 105, 227),
    "people": (255, 0, 0),
    "traffic_signs": (222, 187, 25),
}


def _u8_alpha_from_midpoint(alpha_mid: float = 0.55) -> int:
    # same midpoint logic as 0.1 + 0.9 * 0.5 = 0.55 in main.py, converted to 0..255
    return int(round(alpha_mid * 255))


def make_rgba_colors(alpha_mid: float = 0.55):
    a = _u8_alpha_from_midpoint(alpha_mid)
    return {k: (*rgb, a) for k, rgb in MOBO_MID_RGB.items()}


def load_category_color_map(segmentation_categories_json_path: str):
    with open(segmentation_categories_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    colors = {k: tuple(v) for k, v in data.get("colors", {}).items()}
    combined = data.get("combined_categories", {})

    rgb_to_group = {}
    for group_name, subcats in combined.items():
        for sub in subcats:
            if sub in colors:
                rgb_to_group[colors[sub]] = group_name
    return rgb_to_group


def _open_video_writer(output_path: str, fps: float, w: int, h: int):
    output_path = str(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        if out.isOpened():
            return out, fourcc_str
    raise RuntimeError(f"Could not open VideoWriter for {output_path}.")


def _fill_polygon(mask: np.ndarray, polygon_points):
    if polygon_points is None or not isinstance(polygon_points, list) or len(polygon_points) < 3:
        return
    pts = np.array([(p["x"], p["y"]) for p in polygon_points], dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)


def _apply_rgba_overlay(frame_bgr: np.ndarray, mask: np.ndarray, rgba):
    r, g, b, a = rgba
    alpha = max(0.0, min(1.0, float(a) / 255.0))
    color_bgr = np.array([b, g, r], dtype=np.float32)

    sel = mask > 0
    if not np.any(sel):
        return frame_bgr

    out = frame_bgr.astype(np.float32)
    out[sel] = (1.0 - alpha) * out[sel] + alpha * color_bgr
    return out.astype(np.uint8)


def _iter_polygon_frames(json_path: str):
    if ijson is None:
        with open(json_path, "r", encoding="utf-8") as f:
            frames = json.load(f)
        for item in frames:
            yield item
        return

    with open(json_path, "r", encoding="utf-8") as f:
        for item in ijson.items(f, "item"):
            yield item


def overlay_from_polygons(cap, json_path: str, out, rgb_to_group: dict, colors: dict):
    frame_iter = _iter_polygon_frames(json_path)

    for frame_idx in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**12):
        ok, frame = cap.read()
        if not ok:
            break

        try:
            polygon_data = next(frame_iter)
        except StopIteration:
            out.write(frame)
            continue

        if isinstance(polygon_data, str):
            try:
                polygon_frame = json.loads(polygon_data)
            except Exception:
                out.write(frame)
                continue
        else:
            polygon_frame = polygon_data

        polygons = polygon_frame.get("polygons", []) if isinstance(polygon_frame, dict) else []
        if not polygons:
            out.write(frame)
            continue

        composed = frame
        for poly in polygons:
            try:
                pen = poly.get("properties", {}).get("pen", {})
                pen_rgb = (int(pen.get("r")), int(pen.get("g")), int(pen.get("b")))
            except Exception:
                continue

            group = rgb_to_group.get(pen_rgb)
            if group not in colors:
                continue

            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            _fill_polygon(mask, poly.get("outer") or poly.get("polygon"))
            for inner in poly.get("inners", []) or []:
                if isinstance(inner, list):
                    _fill_polygon(mask, inner)
                    # remove hole if inners are true holes
                    pts = np.array([(p["x"], p["y"]) for p in inner], dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 0)
            composed = _apply_rgba_overlay(composed, mask, colors[group])

        out.write(composed)


def render_static_video(input_video_path: str, segmentation_json_path: str, output_video_path: str,
                        segmentation_categories_json_path: str, alpha_mid: float = 0.55):
    rgb_to_group = load_category_color_map(segmentation_categories_json_path)
    colors = make_rgba_colors(alpha_mid=alpha_mid)

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out, fourcc_used = _open_video_writer(str(output_video_path), fps, w, h)
    try:
        overlay_from_polygons(cap, str(segmentation_json_path), out, rgb_to_group, colors)
    finally:
        cap.release()
        out.release()

    return {
        "output": str(output_video_path),
        "fourcc": fourcc_used,
        "colors_rgba": colors,
        "alpha_mid": alpha_mid,
    }


def main():
    parser = argparse.ArgumentParser(description="Create two static videos using MOBO midpoint colors for model A and B.")
    parser.add_argument("--video", required=True, help="Path to original input .mp4")
    parser.add_argument("--seg_a", required=True, help="Segmentation JSON for model A / High")
    parser.add_argument("--seg_b", required=True, help="Segmentation JSON for model B / Competitor")
    parser.add_argument("--out_dir", required=True, help="Output folder for generated videos")
    parser.add_argument("--categories_json", default="static/segmentation_categories.json", help="Path to segmentation_categories.json")
    parser.add_argument("--alpha_mid", type=float, default=0.55, help="Midpoint alpha in 0..1. Default 0.55")
    args = parser.parse_args()

    video_path = Path(args.video)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    out_high = out_dir / f"{stem}_R_high.mp4"
    out_comp = out_dir / f"{stem}_R_competitor.mp4"

    info_high = render_static_video(
        input_video_path=str(video_path),
        segmentation_json_path=args.seg_a,
        output_video_path=str(out_high),
        segmentation_categories_json_path=args.categories_json,
        alpha_mid=args.alpha_mid,
    )
    info_comp = render_static_video(
        input_video_path=str(video_path),
        segmentation_json_path=args.seg_b,
        output_video_path=str(out_comp),
        segmentation_categories_json_path=args.categories_json,
        alpha_mid=args.alpha_mid,
    )

    meta = {
        "source_video": str(video_path),
        "segmentation_A": args.seg_a,
        "segmentation_B": args.seg_b,
        "notes": [
            "These colors are the displayed MOBO midpoint colors derived from your current main.py at t=0.5.",
            "Model A and B share the same midpoint colors in the current codebase; outputs differ because segmentation JSONs differ.",
        ],
        "midpoint_colors_rgb": MOBO_MID_RGB,
        "alpha_mid": args.alpha_mid,
        "alpha_u8": _u8_alpha_from_midpoint(args.alpha_mid),
        "outputs": {
            "R_high": info_high["output"],
            "R_competitor": info_comp["output"],
        },
    }
    meta_path = out_dir / f"{stem}_mobo_midpoint_colors.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Done.")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
