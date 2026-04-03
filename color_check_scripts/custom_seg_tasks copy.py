# custom_seg_tasks.py
import os
import numpy as np
import torch
import cv2
from mmseg.apis import init_model, inference_model

ROOT = os.path.join(os.path.dirname(__file__), "models")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

VLTSEG_DIR = os.path.join(THIS_DIR, "VLTSeg")  # if VLTSeg is inside optimization_of_AV_visualization
# If VLTSeg is one folder ABOVE instead, use:
# VLTSEG_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", "VLTSeg"))



CFG = {
    # "high": (
    #     os.path.join(ROOT, "high", "deeplabv3plus_r101-d8_4xb2-80k_cityscapes-512x1024.py"),
    #     os.path.join(ROOT, "high", "deeplabv3plus_r101-d8_512x1024_80k_cityscapes_20200606_114143-068fcfe9.pth"),
    # ),
    # "high": (
    #     os.path.join(ROOT, "high", "mask2former_swin-l-in22k-384x384-pre_8xb2-90k_cityscapes-512x1024.py"),
    #     os.path.join(ROOT, "high", "mask2former_swin-l_cityscapes_20221202_141901-dc2c2ddd.pth"),
    # ),
    "high": (
        os.path.join(os.path.dirname(__file__), "..", "VLTSeg", "configs", "mask2former_evaclip_2xb4_1k_frozen_mapillary2cityscapes.py"),
        "checkpoints/vltseg_checkpoint_mapillary+cityscapes_2.pth",
    ),
    "mid": (
        os.path.join(ROOT, "mid", "ddrnet_23-slim_in1k-pre_2xb6-120k_cityscapes-1024x1024.py"),
        os.path.join(ROOT, "mid", "ddrnet_23-slim_in1k-pre_2xb6-120k_cityscapes-1024x1024_20230426_145312-6a5e5174.pth"),
    ),
    "low": (
        os.path.join(ROOT, "low", "fcn_r50-d8_4xb2-40k_cityscapes-512x1024.py"),
        os.path.join(ROOT, "low", "fcn_r50-d8_512x1024_40k_cityscapes_20200604_192608-efe53f0d.pth"),
    ),
}

# target (width, height) to avoid off-by-one inside backbones/heads
TIER_SIZE = {
    "high": (1024, 1024),
    "mid":  (1024, 1024),
    "low":  (832, 832),
}

_MODELS = {}
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def _get_model(tier: str):
    if tier not in _MODELS:
        cfg, ckpt = CFG[tier]
        model = init_model(cfg, ckpt, device=_DEVICE)
        model.eval()
        _MODELS[tier] = model
    return _MODELS[tier]

def _infer_to_mask(model, frame_bgr, tier: str):
    oh, ow = frame_bgr.shape[:2]
    tw, th = TIER_SIZE[tier]  # cv2 wants (w, h)

    # 1) deterministically resize to model's train size
    resized = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_LINEAR)

    # 2) inference
    data = inference_model(model, resized)

    # 3) extract mask (mmseg 1.x DataSample)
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

    # 4) map mask back to original frame size
    if (mask.shape[1], mask.shape[0]) != (ow, oh):
        mask = cv2.resize(mask, (ow, oh), interpolation=cv2.INTER_NEAREST)
    return mask

def run_deeplab(frame_bgr):
    return _infer_to_mask(_get_model("high"), frame_bgr, "high")

def run_fcn_mid(frame_bgr):
    return _infer_to_mask(_get_model("mid"), frame_bgr, "mid")

def run_fcn_low(frame_bgr):
    return _infer_to_mask(_get_model("low"), frame_bgr, "low")
