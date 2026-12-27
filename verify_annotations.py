
from pathlib import Path
import json

ROOT = Path("data/polygon_batches")

total_json = 0
valid = 0
invalid = []

for folder in sorted(ROOT.glob("video_*")):
    print(f"\n{folder.name}")

    for image in folder.glob("*.png"):
        json_file = image.with_suffix(".json")

        if not json_file.exists():
            invalid.append(f"Missing JSON: {image.name}")
            continue

        total_json += 1

        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            shapes = data.get("shapes", [])

            polygons = [
                s for s in shapes
                if s.get("label") == "melt_pool"
                and s.get("shape_type") == "polygon"
                and len(s.get("points", [])) >= 3
            ]

            if polygons:
                valid += 1
            else:
                invalid.append(f"Invalid polygon: {image.name}")

        except Exception as e:
            invalid.append(f"Error: {image.name}: {e}")

print("\n========== VERIFICATION ==========")
print("JSON files:", total_json)
print("Valid polygon annotations:", valid)
print("Problems:", len(invalid))

for item in invalid:
    print(item)
