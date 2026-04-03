import cv2
import torch
import numpy as np
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

# Load model once (at import time – efficient for video processing)
processor = AutoImageProcessor.from_pretrained("facebook/mask2former-swin-large-cityscapes-semantic")
model = Mask2FormerForUniversalSegmentation.from_pretrained("facebook/mask2former-swin-large-cityscapes-semantic")
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def run_high_hf(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Input: frame_bgr (OpenCV BGR uint8 image)
    Output: semantic mask (H x W, uint8 class IDs 0-18, Cityscapes labels)
    """
    original_h, original_w = frame_bgr.shape[:2]

    # Convert BGR → RGB
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    # Resize to model's expected size (1024x512 matches many Cityscapes trainings; adjust if needed)
    resized_rgb = cv2.resize(frame_rgb, (1024, 512), interpolation=cv2.INTER_LINEAR)

    # Prepare input
    inputs = processor(images=resized_rgb, return_tensors="pt").to(device)

    # Inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Get semantic segmentation mask on resized image
    seg_resized = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[(512, 1024)]  # height, width
    )[0]  # Shape: (512, 1024)

    # Resize mask back to original frame size (nearest neighbor to keep integer class IDs)
    mask = cv2.resize(
        seg_resized.cpu().numpy().astype(np.uint8),
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )

    return mask