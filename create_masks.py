
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

SOURCE = Path("data/polygon_batches")
OUTPUT = Path("data/unet_dataset/masks")

OUTPUT.mkdir(parents=True, exist_ok=True)

total = 0
failed = []

for video_folder in sorted(SOURCE.glob("video_*")):

    mask_folder = OUTPUT / video_folder.name
    mask_folder.mkdir(parents=True, exist_ok=True)

    for json_file in video_folder.glob("*.json"):

        try:
            data = json.loads(
                json_file.read_text(encoding="utf-8")
            )

            width = data["imageWidth"]
            height = data["imageHeight"]

            mask = Image.new(
                "L", (width, height), 0
            )

            draw = ImageDraw.Draw(mask)

            for shape in data.get("shapes", []):

                if shape["label"] != "melt_pool":
                    continue

                if shape["shape_type"] != "polygon":
                    continue

                points = [
                    tuple(map(float, point))
                    for point in shape["points"]
                ]

                if len(points) >= 3:
                    draw.polygon(
                        points,
                        fill=255,
                        outline=255
                    )

            output_file = (
                mask_folder / f"{json_file.stem}.png"
            )

            mask.save(output_file)
            total += 1

        except Exception as e:
            failed.append((json_file.name, str(e)))

print("\n========== MASK GENERATION ==========")
print("Masks created:", total)
print("Errors:", len(failed))
print("Output:", OUTPUT)

for item in failed:
    print(item)
