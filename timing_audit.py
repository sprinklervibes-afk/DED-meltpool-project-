
from pathlib import Path
import subprocess
import json
import csv
import statistics
from fractions import Fraction

VIDEO_DIR = Path("data/videos")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

summary = []
all_frames = []


def safe_float(value):
    if value in (None, "N/A", ""):
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def parse_rate(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError, TypeError):
        return None


for video in sorted(VIDEO_DIR.glob("*.mp4")):

    print(f"\nChecking: {video.name}")

    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_streams",
        "-show_frames",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,"
        "nb_frames,duration,time_base:"
        "frame=best_effort_timestamp_time,pkt_pts_time,"
        "pkt_duration_time",
        "-of", "json",
        str(video)
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )

        data = json.loads(result.stdout)
        streams = data.get("streams", [])
        frames = data.get("frames", [])

        if not streams:
            print("No video stream found.")
            continue

        stream = streams[0]

        timestamps = []
        valid_count = 0
        missing_count = 0

        for index, frame in enumerate(frames):

            timestamp = safe_float(
                frame.get("best_effort_timestamp_time")
            )

            source = "best_effort_timestamp_time"

            if timestamp is None:
                timestamp = safe_float(
                    frame.get("pkt_pts_time")
                )
                source = "pkt_pts_time"

            if timestamp is None:
                missing_count += 1
            else:
                valid_count += 1
                timestamps.append((index, timestamp))

            all_frames.append({
                "video_filename": video.name,
                "frame_index": index,
                "timestamp_seconds": timestamp,
                "timestamp_source": (
                    source if timestamp is not None else "missing"
                ),
                "packet_duration_seconds": safe_float(
                    frame.get("pkt_duration_time")
                )
            })

        # Compare timestamps in decoded-frame order.
        intervals = []
        duplicate_count = 0
        negative_count = 0

        for i in range(1, len(timestamps)):

            previous_index, previous_time = timestamps[i - 1]
            current_index, current_time = timestamps[i]

            delta = current_time - previous_time
            frame_difference = current_index - previous_index

            if delta == 0:
                duplicate_count += 1

            elif delta < 0:
                negative_count += 1

            elif frame_difference == 1:
                intervals.append(delta)

        median_interval = (
            statistics.median(intervals)
            if intervals else None
        )

        interval_fps = (
            1.0 / median_interval
            if median_interval and median_interval > 0
            else None
        )

        large_gaps = (
            sum(
                1 for x in intervals
                if median_interval and x > 2 * median_interval
            )
            if median_interval else 0
        )

        # Endpoint-based rate, not proof of original camera FPS.
        endpoint_fps = None
        timestamp_span = None

        if len(timestamps) >= 2:
            first_index, first_time = timestamps[0]
            last_index, last_time = timestamps[-1]

            timestamp_span = last_time - first_time

            if (
                timestamp_span > 0
                and last_index > first_index
            ):
                endpoint_fps = (
                    last_index - first_index
                ) / timestamp_span

        r_rate = stream.get("r_frame_rate")
        avg_rate = stream.get("avg_frame_rate")

        record = {
            "video_filename": video.name,
            "width": stream.get("width"),
            "height": stream.get("height"),
            "nominal_fps": r_rate,
            "nominal_fps_numeric": parse_rate(r_rate),
            "ffprobe_avg_frame_rate": avg_rate,
            "ffprobe_avg_fps_numeric": parse_rate(avg_rate),
            "stream_duration_seconds": safe_float(
                stream.get("duration")
            ),
            "decoded_frames": len(frames),
            "timestamp_count": valid_count,
            "missing_timestamps": missing_count,
            "duplicate_timestamps": duplicate_count,
            "negative_intervals": negative_count,
            "timestamp_span_seconds": timestamp_span,
            "median_interval_seconds": median_interval,
            "interval_derived_fps": interval_fps,
            "endpoint_derived_fps": endpoint_fps,
            "large_gaps": large_gaps
        }

        summary.append(record)

        print("Decoded frames:", len(frames))
        print("Valid timestamps:", valid_count)
        print("Missing timestamps:", missing_count)
        print("Duplicate timestamps:", duplicate_count)
        print("Negative intervals:", negative_count)
        print("Nominal FPS:", r_rate)
        print("FFprobe average FPS:", avg_rate)
        print("Median interval:", median_interval)
        print("Interval-derived FPS:", interval_fps)
        print("Endpoint-derived FPS:", endpoint_fps)
        print("Large gaps:", large_gaps)

    except Exception as e:
        print("ERROR:", video.name, e)


def save_csv(filename, rows):
    if not rows:
        print("No records to save:", filename)
        return

    with open(
        OUT_DIR / filename,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)


save_csv("video_timing_audit.csv", summary)
save_csv("frame_timestamps.csv", all_frames)

print("\n========== AUDIT COMPLETE ==========")
print("Videos audited:", len(summary))
print("Frames recorded:", len(all_frames))
print("Check outputs/video_timing_audit.csv")
print("Check outputs/frame_timestamps.csv")
