
from pathlib import Path
import cv2

IMAGE_DIR = Path("data/unet_dataset/raw_images")
OUTPUT_DIR = Path("outputs/meltpool_inspection")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

images = sorted([
    *IMAGE_DIR.glob("*.png"),
    *IMAGE_DIR.glob("*.jpg"),
    *IMAGE_DIR.glob("*.jpeg")
])

if not images:
    raise FileNotFoundError("No images found!")

for i, path in enumerate(images[:12]):

    img = cv2.imread(str(path))

    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Improve local contrast for inspection
    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(gray)

    # Enlarge for visual inspection
    enlarged = cv2.resize(
        enhanced,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )

    output = OUTPUT_DIR / f"sample_{i+1:02d}.png"
    cv2.imwrite(str(output), enlarged)

print("Inspection images generated:", min(12, len(images)))
print("Location:", OUTPUT_DIR)
