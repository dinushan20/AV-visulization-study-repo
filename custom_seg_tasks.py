import os
import sys
import importlib
import numpy as np
import torch
import cv2

from mmseg.apis import init_model, inference_model

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(THIS_DIR, "models")
VLTSEG_DIR = os.path.join(THIS_DIR, "VLTSeg")

CFG = {
    "high": (
        os.path.join(VLTSEG_DIR, "configs", "mask2former_evaclip_2xb4_1k_frozen_mapillary2cityscapes.py"),
        os.path.join(ROOT, "high", "vltseg_checkpoint_mapillary+cityscapes_2.pth")    ),

    "competitor": (
        os.path.join(ROOT, "mid", "ocrnet_hr48_4xb2-160k_cityscapes-512x1024.py"),
        os.path.join(ROOT, "mid", "ocrnet_hr48_512x1024_160k_cityscapes_20200602_191037-dfbf1b0c.pth"),
    ),
}

TIER_SIZE = {
    "high": (1024, 1024),
    "competitor": (1024, 512),
}

_MODELS = {}
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _register_vltseg_custom_modules():
    if VLTSEG_DIR not in sys.path:
        sys.path.insert(0, VLTSEG_DIR)

    candidates = [
        "vltseg",
        "vltseg.models",
        "vltseg.models.backbones",
        "vltseg.models.backbones.eva02",
        "mmseg_custom",
        "mmseg_custom.models",
        "mmseg_custom.models.backbones",
        "mmseg_custom.models.backbones.eva02",
    ]

    imported_any = False
    for m in candidates:
        try:
            importlib.import_module(m)
            imported_any = True
        except Exception:
            pass

    if not imported_any:
        raise ImportError(
            "Could not import VLTSeg custom modules. "
            "Search inside .\\VLTSeg\\ for the module that defines EVA02 and add it to candidates."
        )


def _get_model(tier: str):
    if tier not in _MODELS:
        cfg, ckpt = CFG[tier]

        if not os.path.exists(cfg):
            raise FileNotFoundError(f"[{tier}] Config not found: {cfg}")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"[{tier}] Checkpoint not found: {ckpt}")

        if tier == "high":
            _register_vltseg_custom_modules()

        model = init_model(cfg, ckpt, device=_DEVICE)
        model.eval()
        _MODELS[tier] = model

    return _MODELS[tier]


def _infer_to_mask(model, frame_bgr, tier: str):
    oh, ow = frame_bgr.shape[:2]
    tw, th = TIER_SIZE[tier]

    resized = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
    data = inference_model(model, resized)

    if hasattr(data, "pred_sem_seg"):
        seg = data.pred_sem_seg.data
        seg = seg[0] if seg.dim() == 3 else seg
        mask = seg.cpu().numpy().astype(np.uint8)
    elif isinstance(data, np.ndarray):
        mask = data.astype(np.uint8)
    else:
        item = data[0] if isinstance(data, (list, tuple)) else data
        seg = getattr(item, "pred_sem_seg", None)
        seg = seg.data if seg is not None else item
        mask = seg.cpu().numpy().astype(np.uint8) if hasattr(seg, "cpu") else np.asarray(seg, dtype=np.uint8)
        if mask.ndim == 3:
            mask = mask[0]

    if (mask.shape[1], mask.shape[0]) != (ow, oh):
        mask = cv2.resize(mask, (ow, oh), interpolation=cv2.INTER_NEAREST)

    return mask


def run_high(frame_bgr):
    return _infer_to_mask(_get_model("high"), frame_bgr, "high")


def run_competitor(frame_bgr):
    return _infer_to_mask(_get_model("competitor"), frame_bgr, "competitor")