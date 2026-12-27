"""Check that each manually annotated mask has a matching extracted frame."""
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parent
mask_root = ROOT / "data" / "masks"
frame_root = ROOT / "data" / "frames"
pairs=[]; missing=[]; empty=[]; by_video={}
for mask in sorted(mask_root.rglob("*.png")):
    rel = mask.relative_to(mask_root)
    image = frame_root / rel
    if not image.exists():
        missing.append(str(rel)); continue
    m = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
    if m is None:
        missing.append(str(rel)); continue
    if cv2.countNonZero(m) == 0:
        empty.append(str(rel))
    pairs.append((image,mask)); by_video[rel.parts[0]] = by_video.get(rel.parts[0],0)+1
print(f"Matched image/mask pairs: {len(pairs)}")
print(f"Videos represented: {len(by_video)}")
for video,count in sorted(by_video.items()): print(f"  {count:3d} masks | {video}")
if missing: print("\nMissing matching images:", *missing[:20], sep="\n  ")
if empty: print("\nWARNING: empty masks (confirm these are truly no-melt-pool frames):", *empty[:20], sep="\n  ")
if len(pairs) < 30: print("\nRecommendation: annotate more examples; target 100-200 reviewed masks across multiple videos.")
if len(by_video) < 3: print("WARNING: annotate at least 3 different videos so the model can be evaluated on unseen videos.")
