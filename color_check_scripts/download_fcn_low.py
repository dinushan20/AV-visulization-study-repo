import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
LOW_DIR = os.path.join(ROOT, "models", "low")
os.makedirs(LOW_DIR, exist_ok=True)

files = {
    # Config file
    "fcn_r50-d8_4xb2-40k_cityscapes-512x1024.py":
        "https://github.com/open-mmlab/mmsegmentation/raw/main/configs/fcn/fcn_r50-d8_4xb2-40k_cityscapes-512x1024.py",
    # Checkpoint file (note the 20200604_192608 hash)
    "fcn_r50-d8_512x1024_40k_cityscapes_20200604_192608-efe53f0d.pth":
        "https://download.openmmlab.com/mmsegmentation/v0.5/fcn/"
        "fcn_r50-d8_512x1024_40k_cityscapes/"
        "fcn_r50-d8_512x1024_40k_cityscapes_20200604_192608-efe53f0d.pth",
}

for fname, url in files.items():
    dst = os.path.join(LOW_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"Already exists, skipping: {dst}")
        continue
    print(f"Downloading {fname} ...")
    urllib.request.urlretrieve(url, dst)
    print(f"Saved to {dst}")

print("Done.")
