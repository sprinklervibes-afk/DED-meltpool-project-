"""Beginner-friendly polygon annotation tool for DED melt-pool frames.

Controls: left-click polygon points; ENTER=save; N=skip; R=reset; ESC=quit.
Masks are saved to data/masks/<video_stem>/<same_frame_filename>.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Manually annotate melt-pool masks frame by frame.")
    ap.add_argument("--per-video", type=int, default=10,
                    help="Number of evenly spaced frames to offer from each video (default: 10).")
    ap.add_argument("--all", action="store_true", help="Offer every extracted frame (not recommended initially).")
    args = ap.parse_args()
    frames_root = ROOT / "data" / "frames"
    masks_root = ROOT / "data" / "masks"
    folders = sorted(p for p in frames_root.iterdir() if p.is_dir())
    if not folders:
        raise SystemExit("No extracted frames found. First run: python run_pipeline.py --step extract --sample-fps 1")

    queue = []
    for folder in folders:
        images = sorted(folder.glob("*.png"))
        if not images:
            continue
        if args.all or len(images) <= args.per_video:
            chosen = images
        else:
            ids = np.linspace(0, len(images)-1, args.per_video, dtype=int)
            chosen = [images[i] for i in sorted(set(ids))]
        for image in chosen:
            out = masks_root / folder.name / image.name
            if not out.exists():
                queue.append((image, out))
    if not queue:
        print("All selected frames already have masks. Increase --per-video or use --all if needed.")
        return

    print(f"Annotation queue: {len(queue)} frames across {len(folders)} video folders.")
    print("Draw a polygon around ONLY the visible melt-pool region.")
    print("ENTER=save | N=skip | R=reset points | ESC=quit")
    win = "DED melt pool annotation"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    for number, (image_path, output_path) in enumerate(queue, 1):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print("Could not read:", image_path)
            continue
        points = []
        scale = min(1.0, 1100 / image.shape[1], 800 / image.shape[0])
        shown = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image.copy()

        def redraw():
            canvas = shown.copy()
            if points:
                scaled = [(int(x*scale), int(y*scale)) for x, y in points]
                if len(scaled) > 1:
                    cv2.polylines(canvas, [np.array(scaled, np.int32)], False, (0, 255, 0), 2)
                for x, y in scaled:
                    cv2.circle(canvas, (x, y), 4, (0, 0, 255), -1)
            text = f"{number}/{len(queue)}  {image_path.parent.name}  {image_path.name}"
            cv2.putText(canvas, text[:110], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,255,255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Left click points | ENTER save | N skip | R reset | ESC quit", (10, canvas.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)

        def click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((int(round(x/scale)), int(round(y/scale))))
                redraw()

        cv2.setMouseCallback(win, click)
        redraw()
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (10, 13):
                if len(points) < 3:
                    print("Please click at least 3 points to make a polygon.")
                    continue
                mask = np.zeros(image.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output_path), mask)
                print("SAVED", output_path.relative_to(ROOT))
                break
            elif key in (ord('n'), ord('N')):
                print("SKIPPED", image_path.name)
                break
            elif key in (ord('r'), ord('R')):
                points.clear(); redraw()
            elif key == 27:
                cv2.destroyAllWindows()
                print("Stopped. Saved masks are kept; run the command again to continue.")
                return
    cv2.destroyAllWindows()
    print("Annotation session finished. Next: python check_unet_dataset.py")

if __name__ == "__main__":
    main()
