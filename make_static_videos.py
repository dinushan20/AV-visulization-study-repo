import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

try:
    import ijson  # streaming JSON (recommended)
except Exception:
    ijson = None


# Cityscapes-style label ids -> (base_name, group_name)
# (Same mapping idea as your current script)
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


STATIC_COLORS = {
    "vehicles": (60, 20, 220, 140.5),
    "people": (142, 0, 0, 140.5),
    "traffic_signs": (230, 230, 0, 140.5),
}


def load_category_color_map(segmentation_categories_json_path: str):
    """
    Builds mapping: (r,g,b) pen-color in polygon-json -> combined category name
    using your segmentation_categories.json structure.

    Expected fields:
      - colors: {category_name: [r,g,b], ...}
      - combined_categories: {combined_name: [subcat1, subcat2, ...], ...}
      - visible_categories: {combined_name: {...bounds...}, ...}   (optional, but commonly present)
    """
    with open(segmentation_categories_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    colors = {k: tuple(v) for k, v in data.get("colors", {}).items()}
    combined = data.get("combined_categories", {})

    # Map each sub-category's RGB to its combined group name (vehicles/people/traffic_signs)
    rgb_to_group = {}
    for group_name, subcats in combined.items():
        for sub in subcats:
            if sub in colors:
                rgb_to_group[colors[sub]] = group_name

    return rgb_to_group


def _open_video_writer(output_path: str, fps: float, w: int, h: int):
    """
    Try avc1 first (H.264-ish on many systems), else fall back to mp4v.
    """
    output_path = str(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for fourcc_str in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        if out.isOpened():
            return out, fourcc_str

    raise RuntimeError(
        f"Could not open VideoWriter for {output_path}. "
        f"Try installing codecs or use a different OpenCV build."
    )


def _draw_polygon_bgr(target_bgr_img: np.ndarray, polygon_points, rgba):
    if polygon_points is None or not isinstance(polygon_points, list) or len(polygon_points) < 3:
        return
    pts = np.array([(p["x"], p["y"]) for p in polygon_points], dtype=np.int32)
    # cv2 wants BGR fill color
    bgr = (rgba[2], rgba[1], rgba[0])
    cv2.fillPoly(target_bgr_img, [pts], bgr)


def overlay_from_polygons(
    cap: cv2.VideoCapture,
    json_path: str,
    out: cv2.VideoWriter,
    rgb_to_group: dict,
    colors: dict,
):
    """
    Polygon JSON format:
      frame_item = {"polygons": [ {properties:{pen:{r,g,b}}, polygon:[{x,y}...], outer, inners}, ... ] }
    Stream items with ijson if available.
    """
    if ijson is None:
        # fallback (not recommended for huge JSON files)
        with open(json_path, "r", encoding="utf-8") as f:
            frames = json.load(f)
        frame_iter = iter(frames)
    else:
        json_file = open(json_path, "r", encoding="utf-8")
        frame_iter = ijson.items(json_file, "item")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            try:
                polygon_data = next(frame_iter)
            except StopIteration:
                out.write(frame)
                break

            if isinstance(polygon_data, str):
                try:
                    polygon_frame = json.loads(polygon_data)
                except Exception:
                    out.write(frame)
                    frame_idx += 1
                    continue
            else:
                polygon_frame = polygon_data

            h, w = frame.shape[:2]
            overlay_img = np.zeros((h, w, 3), dtype=np.uint8)
            alpha_map = np.zeros((h, w), dtype=np.float32)

            for poly in polygon_frame.get("polygons", []):
                pen = poly.get("properties", {}).get("pen", {})
                category_rgb = (pen.get("r"), pen.get("g"), pen.get("b"))

                group = rgb_to_group.get(category_rgb, None)
                if group not in colors:
                    continue

                rgba = colors[group]
                a = float(rgba[3]) / 255.0
                if a <= 0:
                    continue

                tmp = np.zeros_like(overlay_img, dtype=np.uint8)
                _draw_polygon_bgr(tmp, poly.get("polygon"), rgba)

                outer = poly.get("outer")
                if outer:
                    _draw_polygon_bgr(tmp, outer, rgba)

                for inner in poly.get("inners", []) or []:
                    _draw_polygon_bgr(tmp, inner, rgba)

                mask = cv2.cvtColor(tmp, cv2.COLOR_BGR2GRAY) > 0
                if mask.any():
                    overlay_img[mask] = tmp[mask]
                    alpha_map[mask] = a

            if alpha_map.any():
                a = alpha_map[..., None]
                frame = (overlay_img.astype(np.float32) * a +
                         frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)

            out.write(frame)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"[polygon] frame {frame_idx}", flush=True)

    finally:
        if ijson is not None:
            json_file.close()


def overlay_from_mask(
    cap: cv2.VideoCapture,
    json_path: str,
    out: cv2.VideoWriter,
    colors: dict,
):
    """
    Mask JSON format:
      frame_item = 2D list (H x W) of class ids (ints)
    Stream items with ijson if available.
    """
    if ijson is None:
        with open(json_path, "r", encoding="utf-8") as f:
            frames = json.load(f)
        frame_iter = iter(frames)
    else:
        json_file = open(json_path, "r", encoding="utf-8")
        frame_iter = ijson.items(json_file, "item")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            try:
                item = next(frame_iter)
            except StopIteration:
                out.write(frame)
                break

            if isinstance(item, str):
                try:
                    mask = np.array(json.loads(item), dtype=np.int32)
                except Exception:
                    out.write(frame)
                    frame_idx += 1
                    continue
            else:
                mask = np.array(item, dtype=np.int32)

            if mask.ndim == 3:
                mask = np.squeeze(mask)

            h, w = frame.shape[:2]
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

            overlay_img = np.zeros_like(frame, dtype=np.uint8)
            alpha_map = np.zeros((h, w), dtype=np.float32)

            for cls_id in np.unique(mask):
                cls_id_int = int(cls_id)
                if cls_id_int == 0:
                    continue

                base, group = MASK_ID_TO_CATEGORY.get(cls_id_int, (None, None))
                cat = group if group in colors else (base if base in colors else None)
                if cat is None:
                    continue

                rgba = colors[cat]
                a = float(rgba[3]) / 255.0
                if a <= 0:
                    continue

                m = (mask == cls_id_int)
                overlay_img[m] = (rgba[2], rgba[1], rgba[0])  # BGR
                alpha_map[m] = a

            if alpha_map.any():
                a = alpha_map[..., None]
                frame = (overlay_img.astype(np.float32) * a +
                         frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)

            out.write(frame)
            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"[mask] frame {frame_idx}", flush=True)

    finally:
        if ijson is not None:
            json_file.close()


def detect_json_format(json_path: str) -> str:
    """
    Returns "polygons" or "mask" by peeking the first item.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        # minimal peek without loading entire file:
        if ijson is not None:
            it = ijson.items(f, "item")
            first = next(it, None)
        else:
            data = json.load(f)
            first = data[0] if isinstance(data, list) and len(data) else None

    if isinstance(first, dict) and "polygons" in first:
        return "polygons"
    return "mask"


def render_three_static_versions(
    video_path: str,
    seg_json_path: str,
    out_dir: str,
    suffixes: list[str],
    segmentation_categories_json: str | None,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    json_format = detect_json_format(seg_json_path)
    rgb_to_group = {}
    if json_format == "polygons":
        if not segmentation_categories_json:
            raise ValueError(
                "Polygon JSON detected, but --categories_json not provided. "
                "Needed to map pen RGB -> combined group."
            )
        rgb_to_group = load_category_color_map(segmentation_categories_json)

    base = Path(video_path).stem

    for suf in suffixes:
        # Reset video reading to frame 0 each time
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        out_path = os.path.join(out_dir, f"{base}_{suf}.mp4")
        out, fourcc_used = _open_video_writer(out_path, fps, w, h)
        print(f"Rendering: {out_path} (codec={fourcc_used}, json={json_format})")

        if json_format == "polygons":
            overlay_from_polygons(cap, seg_json_path, out, rgb_to_group, STATIC_COLORS)
        else:
            overlay_from_mask(cap, seg_json_path, out, STATIC_COLORS)

        out.release()

    cap.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--orig_dir", required=True, help="Folder with original .mp4 videos")
    p.add_argument("--seg_dir", required=True, help="Folder with segmentation .json files (same basename)")
    p.add_argument("--out_dir", required=True, help="Output folder for pre-rendered static videos")
    p.add_argument("--categories_json", default=None, help="Path to static/segmentation_categories.json (needed for polygon JSON)")
    p.add_argument("--suffixes", nargs="+", default=["static_S1", "static_S2", "static_S3"],
                   help="3 suffixes to generate (default: static_S1 static_S2 static_S3)")
    args = p.parse_args()

    orig_dir = Path(args.orig_dir)
    seg_dir = Path(args.seg_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(orig_dir.glob("*.mp4"))
    if not videos:
        raise RuntimeError(f"No .mp4 found in {orig_dir}")

    for vp in videos:
        segp = seg_dir / f"{vp.stem}.json"
        if not segp.exists():
            print(f"SKIP (missing segmentation): {segp}")
            continue

        render_three_static_versions(
            video_path=str(vp),
            seg_json_path=str(segp),
            out_dir=str(out_dir),
            suffixes=args.suffixes,
            segmentation_categories_json=args.categories_json,
        )

    print("Done.")


if __name__ == "__main__":
    main()
