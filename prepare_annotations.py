
from pathlib import Path
import cv2
import csv

SOURCE = Path("data/unet_dataset/raw_images")
OUTPUT = Path("data/unet_dataset/annotation_images")

OUTPUT.mkdir(parents=True, exist_ok=True)

extensions = ["*.png", "*.jpg", "*.jpeg"]

images = []
for ext in extensions:
    images.extend(SOURCE.glob(ext))

manifest = []

for index, path in enumerate(sorted(images)):

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    # Preserve original image information.
    # Do not use enhanced images as training originals.
    output_path = OUTPUT / f"image_{index:04d}.png"

    cv2.imwrite(str(output_path), img)

    manifest.append({
        "image": output_path.name,
        "original": str(path),
        "status": "pending_annotation"
    })

with open(
    "outputs/annotation_manifest.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["image", "original", "status"]
    )

    writer.writeheader()
    writer.writerows(manifest)

print("Annotation images prepared:", len(manifest))
print("Folder:", OUTPUT)
