
from pathlib import Path
import csv
from collections import defaultdict

BASE = Path("data/unet_dataset")
IMAGE_DIR = BASE / "raw_images"
MASK_DIR = BASE / "masks"

image_map = {
    p.name: p for p in IMAGE_DIR.rglob("*.png")
}

mask_map = {
    p.name: p for p in MASK_DIR.rglob("*.png")
}

pairs = []

for name, mask_path in mask_map.items():
    image_path = image_map.get(name)

    if image_path is None:
        print("Missing image:", name)
        continue

    video_id = mask_path.parent.name

    pairs.append({
        "video_id": video_id,
        "image_path": str(image_path),
        "mask_path": str(mask_path)
    })

# Group by video
videos = sorted(set(p["video_id"] for p in pairs))

train_videos = set(videos[:12])
val_videos = set(videos[12:14])
test_videos = set(videos[14:])

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

for split, selected in [
    ("train", train_videos),
    ("validation", val_videos),
    ("test", test_videos)
]:
    rows = [p for p in pairs if p["video_id"] in selected]

    with open(OUT / f"{split}_manifest.csv",
              "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["video_id", "image_path", "mask_path"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(split, ":", len(rows), "pairs")

print("\nDataset preparation completed.")
print("Total pairs:", len(pairs))
print("Videos:", len(videos))
