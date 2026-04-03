import json

input_path = "static/video_segmentation/A/morning_video_01.json"
output_path = "partial_frame.json"

print("[INFO] Reading partial JSON…")
with open(input_path, "r") as f:
    data = json.load(f)

print(f"[INFO] Total frames available: {len(data)}")
print("[INFO] Writing frame 0 to partial_frame.json")
with open(output_path, "w") as out:
    json.dump(data[0], out, indent=2)

print("[✅] Done! Upload 'partial_frame.json' here.")
