
from pathlib import Path

BASE = Path("data/unet_dataset")
IMAGE_DIR = BASE / "raw_images"
MASK_DIR = BASE / "masks"

images = {
    p.name
    for p in IMAGE_DIR.rglob("*.png")
}

masks = {
    p.name
    for p in MASK_DIR.rglob("*.png")
}

print("Original images:", len(images))
print("Masks:", len(masks))
print("Matching filenames:", len(images & masks))
print("Images without masks:", len(images - masks))
print("Masks without images:", len(masks - images))

if images == masks:
    print("\nSUCCESS: All filenames match!")
else:
    print("\nWARNING: Some filenames do not match.")
    print("Missing masks:", list(images - masks)[:10])
    print("Missing images:", list(masks - images)[:10])
