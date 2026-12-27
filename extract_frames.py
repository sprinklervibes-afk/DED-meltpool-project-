
from pathlib import Path
import cv2
import csv
import re
import numpy as np

VIDEO_DIR = Path("data/videos")
IMAGE_DIR = Path("data/unet_dataset/raw_images")
OUT_DIR = Path("outputs")

FRAMES_PER_VIDEO = 20

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

videos = sorted(VIDEO_DIR.glob("*.mp4"))

if not videos:
    raise FileNotFoundError("No MP4 videos found in data/videos")

# Prevent accidental overwriting of previously extracted images.
if any(IMAGE_DIR.glob("*.png")):
    raise FileExistsError(
        "Images already exist in raw_images. "
        "Use a new output folder before extracting again."
    )

manifest = []

for video_number, video in enumerate(videos, start=1):

    print(f"\nProcessing: {video.name}")

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        print("Could not open video. Skipping.")
        continue

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print("Invalid frame count. Skipping.")
        cap.release()
        continue

    sample_count = min(FRAMES_PER_VIDEO, total_frames)

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        sample_count,
        dtype=int
    )

    safe_name = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        video.stem
    )

    saved = 0

    for frame_index in frame_indices:

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))

        success, frame = cap.read()

        if not success:
            print(f"Could not read frame {frame_index}")
            continue

        filename = (
            f"video_{video_number:02d}_"
            f"{safe_name}_frame_{frame_index:06d}.png"
        )

        image_path = IMAGE_DIR / filename

        if cv2.imwrite(str(image_path), frame):

            manifest.append({
                "video_filename": video.name,
                "frame_index": int(frame_index),
                "image_filename": filename,
                "width": frame.shape[1],
                "height": frame.shape[0]
            })

            saved += 1

    cap.release()

    print(f"Extracted {saved}/{sample_count} frames")

manifest_path = OUT_DIR / "frame_extraction_manifest.csv"

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "video_filename",
            "frame_index",
            "image_filename",
            "width",
            "height"
        ]
    )

    writer.writeheader()
    writer.writerows(manifest)

print("\nFRAME EXTRACTION COMPLETED")
print("Videos:", len(videos))
print("Images saved:", len(manifest))
print("Image folder:", IMAGE_DIR)
print("Manifest:", manifest_path)
