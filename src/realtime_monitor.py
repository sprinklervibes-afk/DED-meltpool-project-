"""Recorded-video real-time monitoring simulation for DED melt-pool videos.

Uses a trained U-Net only when models/unet.pth exists. Otherwise it explicitly
falls back to Otsu baseline segmentation; the UI and CSV record which method ran.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import math
import time
import re

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OUT = ROOT / "outputs"

ANOMALY_COLUMNS = [
    "area_px", "aspect_ratio", "circularity", "mean_intensity",
    "intensity_std", "area_change", "intensity_change",
    "centroid_displacement", "MSI_0.5s"
]


def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    den = cv2.medianBlur(cv2.GaussianBlur(gray, (5, 5), 0), 3)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(den)
    return gray, enhanced


def otsu_baseline(enhanced):
    if enhanced.size == 0 or float(enhanced.std()) < 3 or int(enhanced.max()) - int(enhanced.min()) < 8:
        return np.zeros_like(enhanced), "Otsu baseline (blank-frame rejection)"
    _, mask = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    fraction = np.count_nonzero(mask) / mask.size
    if fraction > 0.80 or fraction < 0.00005:
        mask = np.zeros_like(enhanced)
    return mask, "Otsu baseline"


class Segmenter:
    def __init__(self):
        self.net = None
        self.device = "cpu"
        self.status = "Otsu baseline — trained U-Net weights not found"
        weight_path = MODELS / "unet.pth"
        if weight_path.exists():
            try:
                import torch
                from .unet_model import UNet
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.net = UNet().to(self.device)
                state = torch.load(weight_path, map_location=self.device)
                self.net.load_state_dict(state)
                self.net.eval()
                self.status = f"Trained U-Net loaded ({self.device})"
            except Exception as exc:
                self.net = None
                self.status = f"U-Net load failed; Otsu fallback ({type(exc).__name__}: {exc})"

    def predict(self, enhanced):
        if self.net is None:
            return otsu_baseline(enhanced)
        import torch
        h, w = enhanced.shape
        x = cv2.resize(enhanced, (256, 256)).astype(np.float32) / 255.0
        with torch.no_grad():
            tensor = torch.from_numpy(x[None, None]).float().to(self.device)
            pred = (torch.sigmoid(self.net(tensor))[0, 0].cpu().numpy() >= 0.5).astype(np.uint8) * 255
        mask = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask, "Trained U-Net"


def extract_frame_features(gray, mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        length, width = max(rw, rh), min(rw, rh)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else np.nan
        solidity = area / hull_area if hull_area else np.nan
        moments = cv2.moments(contour)
        cx = moments["m10"] / moments["m00"] if moments["m00"] else np.nan
        cy = moments["m01"] / moments["m00"] if moments["m00"] else np.nan
        eccentricity = np.nan
        if len(contour) >= 5:
            (_, _), (a, b), _ = cv2.fitEllipse(contour)
            major, minor = max(a, b), min(a, b)
            eccentricity = math.sqrt(max(0.0, 1.0 - (minor / major) ** 2)) if major else np.nan
    else:
        area = perimeter = length = width = circularity = solidity = cx = cy = eccentricity = np.nan
    pixels = gray[mask > 0]
    if pixels.size == 0:
        pixels = gray.reshape(-1)
    hist = np.bincount(pixels, minlength=256).astype(float)
    prob = hist[hist > 0] / hist.sum()
    entropy = float(-(prob * np.log2(prob)).sum())
    return {
        "area_px": area, "perimeter_px": perimeter, "length_px": length,
        "width_px": width, "aspect_ratio": length / width if width and np.isfinite(width) else np.nan,
        "circularity": circularity, "solidity": solidity,
        "centroid_x": cx, "centroid_y": cy, "eccentricity": eccentricity,
        "mean_intensity": float(pixels.mean()), "max_intensity": int(pixels.max()),
        "min_intensity": int(pixels.min()), "intensity_std": float(pixels.std()),
        "integrated_intensity": float(pixels.sum()), "intensity_entropy": entropy,
        "mask_valid": bool(np.count_nonzero(mask))
    }


def calculate_msi(history, fps):
    """Relative MSI for the last 0.1/0.5/1.0 reported-source-second windows."""
    result = {}
    for window in (0.1, 0.5, 1.0):
        n = max(2, int(round(max(fps, 1.0) * window)))
        sample = list(history)[-n:]
        if len(sample) < 2:
            result[f"MSI_{window:.1f}s"] = np.nan
            continue
        frame = pd.DataFrame(sample)
        signals = [frame[c].astype(float).to_numpy() for c in
                   ("area_px", "mean_intensity", "circularity", "centroid_displacement")]
        normalized = []
        for values in signals:
            values = values[np.isfinite(values)]
            if len(values) < 2:
                normalized.append(np.nan)
                continue
            scale = np.nanpercentile(values, 95)
            normalized.append(float(np.clip(np.nanstd(values) / scale, 0, 1)) if scale > 0 else 0.0)
        J = float(np.nanmean(normalized)) if np.isfinite(normalized).any() else np.nan
        result[f"MSI_{window:.1f}s"] = float(np.exp(-J)) if np.isfinite(J) else np.nan
    return result


def load_anomaly_detector():
    path = MODELS / "anomaly_models.joblib"
    if not path.exists():
        return None, "Anomaly model file not found"
    try:
        bundle = joblib.load(path)
        model = bundle.get("models", {}).get("IsolationForest")
        if model is None:
            return None, "Isolation Forest not present in saved model bundle"
        return bundle, "Saved Isolation Forest loaded"
    except Exception as exc:
        return None, f"Could not load anomaly model: {exc}"


def score_anomaly(features, msi, previous, bundle):
    if bundle is None:
        return np.nan, False, "Unavailable"
    row = dict(features)
    row["area_change"] = abs(features["area_px"] - previous["area_px"]) if previous and np.isfinite(features["area_px"]) and np.isfinite(previous["area_px"]) else np.nan
    row["intensity_change"] = abs(features["mean_intensity"] - previous["mean_intensity"]) if previous else np.nan
    row["centroid_displacement"] = features.get("centroid_displacement", np.nan)
    row["MSI_0.5s"] = msi.get("MSI_0.5s", np.nan)
    cols = bundle.get("feature_columns", ANOMALY_COLUMNS)
    X = pd.DataFrame([{c: row.get(c, np.nan) for c in cols}])
    prep = bundle["preprocessor"]
    Z = prep.transform(X)
    model = bundle["models"]["IsolationForest"]
    score = float(-model.decision_function(Z).ravel()[0])
    flag = bool(model.predict(Z)[0] == -1)
    return score, flag, "Isolation Forest"


def run_recorded_video(video_path, max_frames=600, playback_speed=1.0, display_fps_cap=15.0,
                       progress_callback=None):
    """Sequential, timestamped recorded-video replay; yields status and final records.

    The UI refresh is throttled to display_fps_cap for usability. Source timestamps
    always use frame_index / source-reported FPS and are not fabricated wall time.
    """
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    if fps <= 0:
        cap.release()
        raise RuntimeError("Video has invalid reported FPS; cannot assign source timestamps")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    segmenter = Segmenter()
    anomaly_bundle, anomaly_status = load_anomaly_detector()
    history = deque(maxlen=max(10, int(round(fps * 1.0)) + 2))
    records = []
    prev = None
    consecutive = 0
    frame_index = 0
    last_ui = time.perf_counter()
    delay = 1.0 / max(1.0, min(fps * max(playback_speed, 0.05), display_fps_cap))
    try:
        while frame_index < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            started = time.perf_counter()
            gray, enhanced = preprocess_frame(frame)
            mask, segmentation_method = segmenter.predict(gray)
            feat = extract_frame_features(gray, mask)
            if prev is not None and np.isfinite(feat.get("centroid_x", np.nan)) and np.isfinite(prev.get("centroid_x", np.nan)):
                feat["centroid_displacement"] = float(math.hypot(feat["centroid_x"]-prev["centroid_x"], feat["centroid_y"]-prev["centroid_y"]))
            else:
                feat["centroid_displacement"] = np.nan
            feat["area_change"] = abs(feat["area_px"]-prev["area_px"]) if prev and np.isfinite(feat["area_px"]) and np.isfinite(prev.get("area_px", np.nan)) else np.nan
            feat["intensity_change"] = abs(feat["mean_intensity"]-prev["mean_intensity"]) if prev else np.nan
            history.append(feat.copy())
            msi = calculate_msi(history, fps)
            score, is_anomaly, anomaly_method = score_anomaly(feat, msi, prev, anomaly_bundle)
            consecutive = consecutive + 1 if is_anomaly else 0
            sustained = consecutive >= 5
            latency_ms = (time.perf_counter() - started) * 1000.0
            effective_fps = 1000.0 / latency_ms if latency_ms > 0 else np.nan
            source_ts = frame_index / fps
            warning = "CRITICAL — sustained anomaly" if sustained else ("Warning — isolated anomaly flag" if is_anomaly else "Normal")
            record = {"video_filename": video_path.name, "frame_index": frame_index,
                      "timestamp_seconds_reported": source_ts, **feat, **msi,
                      "anomaly_score": score, "is_anomaly": is_anomaly,
                      "consecutive_anomalous_frames": consecutive,
                      "sustained_abnormal": sustained, "warning_status": warning,
                      "segmentation_method": segmentation_method,
                      "anomaly_method": anomaly_method, "processing_latency_ms": latency_ms,
                      "effective_processing_fps": effective_fps}
            records.append(record)
            overlay = frame.copy()
            overlay[mask > 0] = (0, 220, 90) if not is_anomaly else (0, 0, 255)
            overlay = cv2.addWeighted(frame, 0.65, overlay, 0.35, 0)
            prev = feat
            frame_index += 1
            if progress_callback is not None:
                progress_callback({"frame": frame_index, "total": min(total, max_frames),
                                   "frame_rgb": cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                   "mask": mask, "overlay_rgb": cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
                                   "record": record, "segmentation_status": segmenter.status,
                                   "anomaly_status": anomaly_status, "fps": fps})
            # Display pacing only; preserve source timestamps separately in the log.
            elapsed = time.perf_counter() - last_ui
            if elapsed < delay:
                time.sleep(delay - elapsed)
            last_ui = time.perf_counter()
    finally:
        cap.release()
    df = pd.DataFrame(records)
    return df, {"source_fps": fps, "total_source_frames": total,
                "processed_frames": len(df), "segmentation_status": segmenter.status,
                "anomaly_status": anomaly_status}


def save_monitoring_results(df, video_path):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(video_path).stem)[:60]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = OUT / f"realtime_monitor_{stem}_{stamp}.csv"
    df.to_csv(path, index=False)
    return path
