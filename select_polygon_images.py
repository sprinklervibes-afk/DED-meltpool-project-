
from pathlib import Path
import pandas as pd
import shutil
import numpy as np

MANIFEST = Path("outputs/frame_extraction_manifest.csv")
IMAGE_DIR = Path("data/unet_dataset/raw_images")
OUTPUT_DIR = Path("data/polygon_batches")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MANIFEST)

selected = []

for video_number, (video, group) in enumerate(
    df.groupby("video_filename", sort=True), start=1
):
    group = group.sort_values("frame_index").reset_index(drop=True)

    # Select 5 evenly spaced images
    positions = np.linspace(
        0, len(group) - 1, 5, dtype=int
    )

    batch_dir = OUTPUT_DIR / f"video_{video_number:02d}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing: {video}")

    for position in positions:
        row = group.iloc[position]
        filename = str(row["image_filename"])

        # Find original image recursively
        matches = list(IMAGE_DIR.rglob(filename))

        if not matches:
            print("MISSING:", filename)
            continue

        source = matches[0]
        destination = batch_dir / filename

        shutil.copy2(source, destination)

        selected.append({
            "video_filename": video,
            "image_filename": filename,
            "frame_index": row["frame_index"],
            "batch_folder": str(batch_dir)
        })

        print("Selected:", filename)

# Save selection report
report = pd.DataFrame(selected)
report.to_csv(
    OUTPUT_DIR / "polygon_selection_report.csv",
    index=False
)

print("\n========== SELECTION COMPLETE ==========")
print("Videos:", df["video_filename"].nunique())
print("Images selected:", len(selected))
print("Output:", OUTPUT_DIR)
