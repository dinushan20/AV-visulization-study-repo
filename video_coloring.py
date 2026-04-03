import cv2
import json
import numpy as np
import ijson
import os
import subprocess
import shutil
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

# Optional CUDA path (PyTorch). We keep this optional so the app still runs CPU-only.
try:
    import torch
    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    _TORCH_AVAILABLE = False


# Map numeric mask labels (Cityscapes-style) to our category names.
# Adjust IDs if your model uses different indices.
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

# In-memory cache for segmentation JSON (loaded once, reused across MOBO iterations).
# Keyed by absolute json path.
_SEG_JSON_CACHE: Dict[str, List[Any]] = {}


def preload_segmentation_json(json_path: str) -> List[Any]:
    """
    Load the full segmentation JSON into memory ONCE and return it.
    Subsequent calls reuse the cached list.

    Important:
    - This does NOT change overlay logic.
    - Memory usage depends on video length + JSON format.
    """
    abs_path = os.path.abspath(json_path)
    if abs_path in _SEG_JSON_CACHE:
        return _SEG_JSON_CACHE[abs_path]

    frames: List[Any] = []
    with open(abs_path, "r", encoding="utf-8") as f:
        for item in ijson.items(f, "item"):
            # Some generators produce JSON strings; normalize to python objects once.
            if isinstance(item, str):
                try:
                    frames.append(json.loads(item))
                except Exception:
                    # Keep raw if it's malformed; CPU path will just skip those frames.
                    frames.append(item)
            else:
                frames.append(item)

    _SEG_JSON_CACHE[abs_path] = frames
    return frames


def load_segmentation_frames_fast(json_path: str) -> Any:
    """
    Fast loader for very large segmentation JSON files.

    If a preprocessed binary mask exists next to the JSON, load it via numpy memory-mapping
    (no 7GB JSON parsing at runtime). Otherwise, fall back to the existing JSON preload.

    Expected preprocessing outputs (next to <name>.json):
      - <name>.mask_u8.npy   (frames x H x W, dtype=uint8)

    Returns:
      - numpy.memmap / ndarray (preferred), OR
      - list of python objects from preload_segmentation_json (fallback).
    """
    abs_json = os.path.abspath(json_path)
    bin_path = abs_json.replace(".json", ".mask_u8.npy")
    if os.path.exists(bin_path):
        # mmap_mode="r" avoids loading the whole array into RAM
        return np.load(bin_path, mmap_mode="r")
    return preload_segmentation_json(abs_json)


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _torch_cuda_available() -> bool:
    return _TORCH_AVAILABLE and torch is not None and torch.cuda.is_available()


# Diese methode wird einmal am Anfgang eines User Prozesses aufgerufen.
# Sie lädt die Farbinformationen der unterschiedlichen erkannten Kategorien aus der json.
# Welche Kategorien angezeigt werden sollen, kann über das Admin Panel eingestellt werden
def get_category_colors():
    with open('static/segmentation_categories.json', 'r') as f:
        data = json.load(f)

    # Extrahieren der Farben, kombinierten Kategorien und sichtbaren Kategorien
    colors = data['colors']
    colors = {k: tuple(v) for k, v in colors.items()}
    combined_categories = data['combined_categories']
    visible_categories = data['visible_categories']
    bounds = data['visible_categories']

    # Manuell die Farben für die sichtbaren Kategorien zuweisen
    category_colors = {}
    for category in visible_categories:
        if category in combined_categories:
            for sub_category in combined_categories[category]:
                if sub_category in colors:
                    category_colors[colors[sub_category]] = category
        elif category in colors:
            category_colors[colors[category]] = category

    # Wert zurückgeben
    return category_colors, combined_categories, list(visible_categories.keys()), list(colors.keys()), bounds


# Diese Methode nimmt das originale Video ohne Overlay und die json mit der segmentation information.
# Dann wird das Overlay in den Farben aus dem Optimizer auf das Originalvideo gezeichnet und unter neuem Name abgespeichert.
def color_video(
    file_name,
    output_file_name,
    ORIG_VIDEOS_DIRECTORY,
    VIDEO_DIRECTORY,
    SEGMENTATION_DIRECTORY,
    category_colors,
    visible_categories,
    overlay_colors,
    bounds,
    *,
    segmentation_frames: Optional[List[Any]] = None,
    use_cuda: bool = False,
    batch_size: int = 32,
    use_nvenc: bool = True
):
    """
    Render a colored overlay video.

    New (backwards compatible):
    - segmentation_frames: pass preloaded JSON frames (kept in memory across iterations)
    - use_cuda: if True, and segmentation is mask-based, we blend on GPU (PyTorch) + optionally encode via NVENC.
    """
    # Convert the given colors to the format needed for the video overlay. The format is: {category_name: (r,g,b,a)}
    # The alpha value will be cut off at 0, if it is lower than the alpha cut-off given in the bounds parameter
    colors = {
        cat: tuple((*overlay_colors[i * 4:i * 4 + 3],
                    a if (a := overlay_colors[i * 4 + 3]) >= bounds[cat]['a_cut'] else 0))
        for i, cat in enumerate(visible_categories)
    }

    video_path = ORIG_VIDEOS_DIRECTORY + file_name
    json_path = SEGMENTATION_DIRECTORY + file_name.replace(".mp4", ".json")
    output_path = VIDEO_DIRECTORY + output_file_name

    print(f"drawing overlay for video {output_file_name}")

    # If caller didn't pass frames, we can still stream (old behavior) OR preload once.
    # We preload only if requested to keep in memory.
    if segmentation_frames is None:
        # If we've already cached it, reuse; otherwise stream.
        abs_json = os.path.abspath(json_path)
        if abs_json in _SEG_JSON_CACHE:
            segmentation_frames = _SEG_JSON_CACHE[abs_json]

    # CUDA path only works for mask-based segmentation (list-of-list / 2D array per frame).
    if use_cuda and segmentation_frames is not None and _torch_cuda_available():
        # check format quickly
        first = segmentation_frames[0] if len(segmentation_frames) else None
        if not (isinstance(first, dict) and "polygons" in first):
            return overlay_mask_video_cuda(
                video_path=video_path,
                segmentation_frames=segmentation_frames,
                output_path=output_path,
                colors=colors,
                batch_size=batch_size,
                use_nvenc=(use_nvenc and _ffmpeg_available()),
            )

    # Fallback: CPU overlay (works for both polygon JSON and mask JSON)
    overlay_polygon_data(
        category_colors,
        video_path,
        json_path,
        output_path,
        colors,
        segmentation_frames=segmentation_frames
    )


# Draw polygons on video
# arguments are the image to draw on, the pixel points list for the polygons corners and the (r,g,b,a) color
def draw_polygon(image, polygon_points, rgb_values):
    if polygon_points is not None and isinstance(polygon_points, list) and len(polygon_points) >= 3:
        points = np.array([(point["x"], point["y"]) for point in polygon_points], dtype=np.int32)
        cv2.fillPoly(image, [points], (rgb_values[2], rgb_values[1], rgb_values[0]))  # (r,g,b,a) -> BGR


def overlay_polygon_data(
    category_colors,
    video_path: str,
    json_path: str,
    output_path: str,
    colors: Dict[str, Tuple[float, float, float, float]],
    *,
    segmentation_frames: Optional[List[Any]] = None
):
    """
    Draw segmentation overlay on top of the original video and write to output_path.

    - If segmentation_frames is provided (preloaded once), we iterate it directly (no disk I/O / parsing per iteration).
    - Otherwise we stream JSON via ijson (old behavior).

    NOTE: OpenCV's pip wheels are CPU-only by default, so polygon rasterization stays CPU in this function.
    """

    # Open the video
    cap = cv2.VideoCapture(video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Get an iterator over frames
    frame_iter: Optional[Iterable[Any]] = None
    json_file = None
    if segmentation_frames is not None:
        frame_iter = iter(segmentation_frames)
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
                polygon_data = next(frame_iter)  # type: ignore[arg-type]
            except StopIteration:
                break

            # Normalize possible string payloads
            if isinstance(polygon_data, str):
                try:
                    polygon_frame = json.loads(polygon_data)
                except Exception as e:
                    print(f"Faulty JSON item (frame {frame_idx}): {e}")
                    out.write(frame)
                    frame_idx += 1
                    continue
            else:
                polygon_frame = polygon_data

            h, w = frame.shape[:2]

            # Fast composite style (single overlay + alpha map)
            overlay_img = np.zeros_like(frame, dtype=np.uint8)
            alpha_u8 = np.zeros((h, w), dtype=np.uint8)

            # --- handle two JSON formats ---
            # 1) polygon JSON: dict with "polygons"
            # 2) mask JSON: list (2D) of class indices per pixel
            if isinstance(polygon_frame, dict) and "polygons" in polygon_frame:
                # ======= polygon path =======
                for polygon in polygon_frame.get("polygons", []):
                    pen_color = polygon.get("properties", {}).get("pen", {})
                    category_rgb = (pen_color.get("r"), pen_color.get("g"), pen_color.get("b"))
                    if category_rgb in category_colors:
                        cat_name = category_colors[category_rgb]
                        rgba = colors.get(cat_name)
                        if rgba and rgba[3] > 0:
                            # Fill overlay color and alpha for each polygon/part
                            pts_main = polygon.get("polygon")
                            if pts_main:
                                _fill_overlay_and_alpha(overlay_img, alpha_u8, pts_main, rgba)
                            outer = polygon.get("outer")
                            if outer:
                                _fill_overlay_and_alpha(overlay_img, alpha_u8, outer, rgba)
                            for inner_polygon in polygon.get("inners", []):
                                _fill_overlay_and_alpha(overlay_img, alpha_u8, inner_polygon, rgba)

                # Blend once
                if alpha_u8.any():
                    a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
                    frame = (overlay_img.astype(np.float32) * a +
                             frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)

            else:
                # ======= mask path (list-of-list) =======
                try:
                    mask = np.array(polygon_frame, dtype=np.int32)
                except Exception:
                    mask = np.array(json.loads(polygon_frame), dtype=np.int32)

                if mask.ndim == 3:
                    mask = np.squeeze(mask)

                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)

                visible_set = set(colors.keys())

                # Vectorized overlay creation (still CPU, but cheap compared to polygons)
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
                    overlay_img[m] = (rgba[2], rgba[1], rgba[0])
                    alpha_u8[m] = int(rgba[3])

                if alpha_u8.any():
                    a = (alpha_u8.astype(np.float32) / 255.0)[..., None]
                    frame = (overlay_img.astype(np.float32) * a +
                             frame.astype(np.float32) * (1.0 - a)).astype(np.uint8)

            out.write(frame)

            frame_idx += 1
            if frame_idx % 50 == 0:
                print(f"drawing overlay for {os.path.basename(output_path)} at frame {frame_idx}", flush=True)

    finally:
        if json_file is not None:
            json_file.close()
        cap.release()
        out.release()


def _fill_overlay_and_alpha(overlay_img: np.ndarray, alpha_u8: np.ndarray, polygon_points: Any, rgba: Tuple[float, float, float, float]) -> None:
    """
    Fill BGR into overlay_img and alpha into alpha_u8 for one polygon.
    Keeps the exact same rasterization as cv2.fillPoly (CPU).
    """
    if polygon_points is None or not isinstance(polygon_points, list) or len(polygon_points) < 3:
        return
    points = np.array([(p["x"], p["y"]) for p in polygon_points], dtype=np.int32)
    bgr = (int(rgba[2]), int(rgba[1]), int(rgba[0]))
    a = int(rgba[3])
    cv2.fillPoly(overlay_img, [points], bgr)
    cv2.fillPoly(alpha_u8, [points], a)


def overlay_mask_video_cuda(
    *,
    video_path: str,
    segmentation_frames: List[Any],
    output_path: str,
    colors: Dict[str, Tuple[float, float, float, float]],
    batch_size: int = 32,
    use_nvenc: bool = True
) -> None:
    """
    CUDA fast path (PyTorch):
    - segmentation_frames must be mask-based (2D list/array per frame).
    - We batch frames -> GPU blend in parallel -> write frames out.
    - If ffmpeg is available, we encode with h264_nvenc to remove CPU encoding bottleneck.

    This does NOT change overlay colors/alphas; it just changes where the per-pixel math happens.
    """
    if not _torch_cuda_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")

    # Open video to get geometry/fps and read frames
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    # Prepare LUT for class-id -> (BGR, alpha)
    lut_bgr_np = np.zeros((256, 3), dtype=np.uint8)
    lut_a_np = np.zeros((256,), dtype=np.float32)

    visible_set = set(colors.keys())
    for cls_id in range(256):
        if cls_id == 0:
            continue
        base, group = MASK_ID_TO_CATEGORY.get(cls_id, (None, None))
        if group in visible_set:
            cat_name = group
        elif base in visible_set:
            cat_name = base
        else:
            continue
        rgba = colors.get(cat_name)
        if not rgba or rgba[3] <= 0:
            continue
        lut_bgr_np[cls_id] = (int(rgba[2]), int(rgba[1]), int(rgba[0]))
        lut_a_np[cls_id] = float(rgba[3]) / 255.0

    device = torch.device("cuda")
    lut_bgr = torch.from_numpy(lut_bgr_np).to(device=device, non_blocking=True)          # (256,3) uint8
    lut_a = torch.from_numpy(lut_a_np).to(device=device, non_blocking=True)              # (256,) float32

    # Output writer: ffmpeg NVENC via pipe, else OpenCV VideoWriter
    ffmpeg_proc = None
    out_cv = None

    if use_nvenc:
        # Feed raw BGR frames to ffmpeg; encode with NVENC
        # NOTE: -preset p4 is a good speed/quality default; adjust if needed.
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps),
            "-i", "-",
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-pix_fmt", "yuv420p",
            output_path
        ]
        ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        if ffmpeg_proc.stdin is None:
            raise RuntimeError("Failed to open ffmpeg stdin pipe.")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out_cv = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # Iterate masks in lockstep with frames
    idx = 0
    total = len(segmentation_frames)

    try:
        while True:
            # Read batch
            frames: List[np.ndarray] = []
            masks: List[np.ndarray] = []
            for _ in range(batch_size):
                ok, frame = cap.read()
                if not ok:
                    break
                if idx >= total:
                    break

                seg = segmentation_frames[idx]
                idx += 1

                                # Convert seg to a uint8 mask without unnecessary copies.
                # - If seg is already a numpy uint8 array (e.g., memmap from preprocessing), we reuse it.
                # - Otherwise we parse/convert and clip into uint8.
                if isinstance(seg, np.ndarray):
                    mask_u8 = seg
                    if mask_u8.ndim == 3:
                        mask_u8 = np.squeeze(mask_u8)
                    if mask_u8.dtype != np.uint8:
                        mask_u8 = np.clip(mask_u8, 0, 255).astype(np.uint8, copy=False)
                else:
                    if isinstance(seg, str):
                        seg = json.loads(seg)
                    mask_u8 = np.asarray(seg)
                    if mask_u8.ndim == 3:
                        mask_u8 = np.squeeze(mask_u8)
                    if mask_u8.dtype != np.uint8:
                        mask_u8 = np.clip(mask_u8, 0, 255).astype(np.uint8)

                if mask_u8.shape != (h, w):
                    mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

                frames.append(frame)
                masks.append(mask_u8)

            if not frames:
                break

            # Stack + move to GPU
            frames_np = np.stack(frames, axis=0)          # (B,H,W,3) uint8 BGR
            masks_np = np.stack(masks, axis=0)            # (B,H,W) uint8

            frames_t = torch.from_numpy(frames_np).to(device=device, non_blocking=True)
            # IMPORTANT: for LUT indexing, indices must be int64 (torch.long).
            # If masks are uint8, PyTorch interprets them as boolean masks and can raise
            # "IndexError: too many indices for tensor of dimension 2".
            masks_t = torch.from_numpy(masks_np).to(device=device, dtype=torch.long, non_blocking=True)

            # LUT lookup
            overlay_bgr = lut_bgr[masks_t]                # (B,H,W,3) uint8
            alpha = lut_a[masks_t].unsqueeze(-1)          # (B,H,W,1) float32

            # Blend (float math) then back to uint8
            out_t = overlay_bgr.float() * alpha + frames_t.float() * (1.0 - alpha)
            out_np = out_t.byte().cpu().numpy()           # (B,H,W,3) uint8

            # Write frames
            if ffmpeg_proc is not None:
                assert ffmpeg_proc.stdin is not None
                ffmpeg_proc.stdin.write(out_np.tobytes())
            else:
                assert out_cv is not None
                for f in out_np:
                    out_cv.write(f)

    finally:
        cap.release()
        if out_cv is not None:
            out_cv.release()
        if ffmpeg_proc is not None:
            assert ffmpeg_proc.stdin is not None
            ffmpeg_proc.stdin.close()
            ffmpeg_proc.wait()
