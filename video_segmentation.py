import cv2
import json
import os
import argparse
import sys
import numpy as np

from custom_seg_tasks import run_high, run_competitor

# Map model tier to output folder letter
TIER_TO_LETTER = {
    "high": "A",
    "competitor": "B",
}


def process_video(
    file_name,
    VIDEO_PROCESSING_DIRECTORY,
    ORIG_VIDEOS_DIRECTORY,
    VIDEO_SELECTION_FILE,
    SEGMENTATION_DIRECTORY,
    tier,
):
    """
    Process one video and save semantic segmentation masks as JSON.
    """

    print(f"Processing of {file_name} started")

    video_input = os.path.join(VIDEO_PROCESSING_DIRECTORY, file_name)

    # Choose output subfolder based on tier
    letter = TIER_TO_LETTER[tier]
    out_dir = os.path.join(SEGMENTATION_DIRECTORY, letter)
    os.makedirs(out_dir, exist_ok=True)

    output_path_json = os.path.join(out_dir, file_name.replace(".mp4", ".json"))

    # Choose segmentation function
    if tier == "high":
        segment_fn = run_high
    else:
        segment_fn = run_competitor

    # Open the video file
    stream = cv2.VideoCapture(video_input)
    if not stream.isOpened():
        print(f"Error: Could not open video: {video_input}")
        return

    jsonArray = []
    current_frame = 0
    total_frames = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))

    # Loop over frames
    while True:
        ret, frame = stream.read()
        if not ret:
            break

        # Run segmentation
        mask = segment_fn(frame)

        # Ensure mask is uint8 numpy array
        mask = np.asarray(mask, dtype=np.uint8)

        # Save raw mask into JSON
        jsonArray.append(mask.tolist())

        current_frame += 1
        if current_frame % 50 == 0:
            print(
                f"{file_name} currently at frame {current_frame}/{total_frames}",
                flush=True,
            )

    # Save JSON result
    print("Saving JSON...", flush=True)
    with open(output_path_json, "w", encoding="utf-8") as save_file:
        json.dump(jsonArray, save_file, indent=0)
        save_file.flush()
        os.fsync(save_file.fileno())

    print(f"JSON saved: {output_path_json}", flush=True)

    # Close streams
    stream.release()
    cv2.destroyAllWindows()

    print(f"Processing of {file_name} finished")

    # Move processed video into final folder
    os.rename(video_input, os.path.join(ORIG_VIDEOS_DIRECTORY, file_name))

    # Mark video as available
    with open(VIDEO_SELECTION_FILE, "a", encoding="utf-8") as file:
        file.write(f"{file_name}:nicht enthalten\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process a video file for segmentation.")
    parser.add_argument("file_name", help="Name of the video file to process.")
    parser.add_argument("VIDEO_PROCESSING_DIRECTORY", help="Directory where the video is temporarily processed.")
    parser.add_argument("ORIG_VIDEOS_DIRECTORY", help="Directory where the processed video will be moved.")
    parser.add_argument("VIDEO_SELECTION_FILE", help="File where the availability of the video will be recorded.")
    parser.add_argument("SEGMENTATION_DIRECTORY", help="Directory where the segmentation results will be stored.")

    # Only keep the two actual modes you now use
    parser.add_argument("--tier", choices=["high", "competitor"], default="competitor")

    args = parser.parse_args()

    process_video(
        args.file_name,
        args.VIDEO_PROCESSING_DIRECTORY,
        args.ORIG_VIDEOS_DIRECTORY,
        args.VIDEO_SELECTION_FILE,
        args.SEGMENTATION_DIRECTORY,
        args.tier,
    )