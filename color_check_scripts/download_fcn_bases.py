import os
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))

BASE_ROOT = os.path.join(ROOT, "models", "_base_")
MODELS_DIR = os.path.join(BASE_ROOT, "models")
DATASETS_DIR = os.path.join(BASE_ROOT, "datasets")
SCHEDULES_DIR = os.path.join(BASE_ROOT, "schedules")

for d in [MODELS_DIR, DATASETS_DIR, SCHEDULES_DIR]:
    os.makedirs(d, exist_ok=True)

files = {
    # model definition
    os.path.join(MODELS_DIR, "fcn_r50-d8.py"):
        "https://github.com/open-mmlab/mmsegmentation/raw/main/configs/_base_/models/fcn_r50-d8.py",
    # cityscapes dataset
    os.path.join(DATASETS_DIR, "cityscapes.py"):
        "https://github.com/open-mmlab/mmsegmentation/raw/main/configs/_base_/datasets/cityscapes.py",
    # training schedule
    os.path.join(SCHEDULES_DIR, "schedule_40k.py"):
        "https://github.com/open-mmlab/mmsegmentation/raw/main/configs/_base_/schedules/schedule_40k.py",
    # default runtime config
    os.path.join(BASE_ROOT, "default_runtime.py"):
        "https://github.com/open-mmlab/mmsegmentation/raw/main/configs/_base_/default_runtime.py",
}

for dst, url in files.items():
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"Already exists, skipping: {dst}")
        continue
    print(f"Downloading {os.path.basename(dst)} ...")
    urllib.request.urlretrieve(url, dst)
    print(f"Saved to {dst}")

print("All base configs downloaded.")
