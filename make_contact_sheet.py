
from pathlib import Path
import cv2
import math

IMAGE_DIR = Path("data/unet_dataset/raw_images")
OUTPUT = Path("outputs/frame_contact_sheet.jpg")

files = sorted(IMAGE_DIR.glob("*.png"))

if not files:
    raise FileNotFoundError("No extracted images found")

cols = 4
thumb_w = 320
thumb_h = 270

rows = math.ceil(len(files) / cols)

sheet = 255 * __import__("numpy").ones(
    (rows * thumb_h, cols * thumb_w, 3),
    dtype="uint8"
)

for i, path in enumerate(files):

    image = cv2.imread(str(path))

    if image is None:
        continue

    image = cv2.resize(image, (300, 230))

    x = (i % cols) * thumb_w
    y = (i // cols) * thumb_h

    sheet[y:y+230, x:x+300] = image

    cv2.putText(
        sheet,
        path.name[:38],
        (x, y+250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (0, 0, 0),
        1
    )

OUTPUT.parent.mkdir(exist_ok=True)

cv2.imwrite(str(OUTPUT), sheet)

print("Contact sheet created:", OUTPUT)
print("Total images:", len(files))
