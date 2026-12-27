from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.realtime_monitor import (
    Segmenter,
    run_recorded_video,
    save_monitoring_results
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
VIDEO_DIR = ROOT / "data" / "videos"
MAPPING_PATH = ROOT / "data" / "metadata" / "video_experiment_mapping.csv"

st.set_page_config(page_title="DED Melt Pool Monitor", page_icon="🔬", layout="wide")
st.title("🔬 DED Melt Pool Monitoring")
st.caption("Recorded-video monitoring simulation • IN718 DED experimental dataset")
st.info(
    "Research prototype using recorded experimental videos. Otsu is the baseline "
    "segmentation method; unsupervised anomaly indicators are not confirmed defects."
)


@st.cache_data(show_spinner=False)
def load_csv(name):
    path = OUT / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {name}: {exc}")
        return pd.DataFrame()


def numeric(value, digits=2, suffix=""):
    try:
        if pd.isna(value):
            return "Not available"
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "Not available"
    
@st.cache_resource
def load_segmenter():
    return Segmenter()


segmenter = load_segmenter()

st.sidebar.subheader("U-Net Model Status")

if segmenter.net is not None:
    st.sidebar.success(segmenter.status)
else:
    st.sidebar.warning(segmenter.status)

videos = sorted(VIDEO_DIR.glob("*.mp4"))
if not videos:
    st.error(f"No MP4 videos found in {VIDEO_DIR}")
    st.stop()

video_labels = {}
if MAPPING_PATH.exists():
    try:
        mapping_df = pd.read_csv(MAPPING_PATH)
        for _, map_row in mapping_df.iterrows():
            filename = map_row.get("video_filename")
            exp_id = map_row.get("experiment_id")
            if pd.notna(filename) and pd.notna(exp_id):
                original = Path(str(map_row.get("excel_original_video_name", ""))).name
                video_labels[str(filename)] = f"Experiment {int(exp_id):02d} | {original or filename}"
    except Exception as exc:
        st.warning(f"Experiment labels could not be loaded: {exc}")

features = load_csv("frame_features_with_msi.csv")
metadata = load_csv("video_metadata.csv")
params = load_csv("features_with_process_parameters.csv")
anomalies = load_csv("anomaly_results.csv")

# -----------------------------------------------------------------------------
# Task 8: recorded-video real-time monitoring simulation
# -----------------------------------------------------------------------------
with st.expander("🔬 Integrated Melt Pool Monitoring & Anomaly Detection System", expanded=False):
    st.write(
        "Sequential replay of a recorded experiment video. Frames are segmented using "
        "the Otsu baseline, measured, and logged with source timestamps and processing latency."
    )
    t8_video = st.selectbox(
        "Task 8 input video", videos,
        format_func=lambda p: video_labels.get(p.name, p.name),
        key="task8_video",
    )
    col_a, col_b, col_c = st.columns(3)
    t8_max_frames = col_a.number_input(
        "Maximum frames to process", min_value=10, max_value=20000, value=300, step=50
    )
    t8_speed = col_b.selectbox("Replay speed", [0.25, 0.5, 1.0, 2.0], index=2)
    t8_display_fps = col_c.selectbox("Display refresh cap (FPS)", [2, 5, 10, 15, 20], index=2)
    if not (ROOT / "models" / "unet.pth").exists():
        st.warning("No trained U-Net checkpoint found. This replay uses Otsu baseline segmentation.")
    if not (ROOT / "models" / "anomaly_models.joblib").exists():
        st.caption("Saved anomaly model not found. The replay reports a rolling-variation indicator, not a trained-model prediction.")

    if st.button("▶ Start Integrated Melt Pool Monitoring", type="primary", key="run_task8"):
        progress = st.progress(0.0)
        status = st.empty()
        image_cols = st.columns(3)
        frame_view, mask_view, overlay_view = [col.empty() for col in image_cols]
        live_status = st.empty()

        def update_task8(payload):
            total = max(1, int(payload.get("total") or t8_max_frames))
            current = int(payload["frame"])
            progress.progress(min(current / total, 1.0))
            frame_view.image(payload["frame_rgb"], caption=f"Original frame {current - 1}", width="stretch")
            mask_view.image(
    payload["mask"],
    caption=f"{payload['record'].get('segmentation_method', 'Segmentation')} mask",
    width="stretch"
)
            overlay_view.image(payload["overlay_rgb"], caption="Segmentation overlay", width="stretch")
            live_status.metric("Current monitoring status", payload["record"].get("warning_status", "Monitoring"))
            status.info(
                f"Processed {current:,}/{total:,} frames • "
                f"source time {payload['record']['timestamp_seconds_reported']:.4f} s • "
                f"segmentation: {payload['segmentation_status']}"
            )

        try:
            with st.spinner("Processing video sequentially. Keep this page open..."):
                monitor_df, monitor_info = run_recorded_video(
                    t8_video,
                    max_frames=int(t8_max_frames),
                    playback_speed=float(t8_speed),
                    display_fps_cap=float(t8_display_fps),
                    progress_callback=update_task8,
                )
            result_path = save_monitoring_results(monitor_df, t8_video)
            st.success(f"Replay completed: {len(monitor_df):,} frames. Results saved to {result_path.relative_to(ROOT)}")
            st.write(f"**Segmentation:** {monitor_info['segmentation_status']}")
            st.write(f"**Anomaly indicator:** {monitor_info['anomaly_status']}")
            if not monitor_df.empty:
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Frames processed", f"{len(monitor_df):,}")
                k2.metric("Source-reported FPS", numeric(monitor_info["source_fps"]))
                k3.metric("Mean processing latency", numeric(monitor_df["processing_latency_ms"].mean(), suffix=" ms"))
                k4.metric("Mean effective processing FPS", numeric(monitor_df["effective_processing_fps"].mean()))
                warning_count = int(monitor_df["sustained_abnormal"].fillna(False).sum())
                st.metric("Frames flagged for review", warning_count)
                st.dataframe(monitor_df.tail(100), width="stretch", hide_index=True)
                st.download_button(
                    "Download Task 8 monitoring CSV",
                    monitor_df.to_csv(index=False).encode("utf-8"),
                    file_name="task8_realtime_monitoring_results.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Task 8 simulation failed: {type(exc).__name__}: {exc}")

# -----------------------------------------------------------------------------
# Main dashboard controls and video frame inspection
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("Video controls")
    selected = st.selectbox(
        "Experimental video", videos,
        format_func=lambda p: video_labels.get(p.name, p.name),
        key="main_video",
    )
    cap_info = cv2.VideoCapture(str(selected))
    fps = float(cap_info.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap_info.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width_px = int(cap_info.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height_px = int(cap_info.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap_info.release()
    st.metric("Reported FPS", numeric(fps))
    st.metric("Video resolution", f"{width_px} × {height_px}")
    st.metric("Total frames", f"{total_frames:,}")
    if fps > 100:
        st.warning("The file reports unusually high FPS (>100). Confirm original camera/export timing before treating timestamps as physical time.")
    frame_no = st.slider("Video frame", 0, max(0, total_frames - 1), 0, key="main_frame")

cap = cv2.VideoCapture(str(selected))
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
ok, frame = cap.read()
cap.release()

if ok:

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Use trained U-Net for segmentation
    mask, segmentation_method = segmenter.predict(gray)

    # Create overlay
    overlay = frame.copy()

    overlay[mask > 0] = (0, 220, 90)

    overlay = cv2.addWeighted(
        frame, 0.65,
        overlay, 0.35,
        0
    )

    st.subheader("Frame inspection")

    st.caption(
        f"Segmentation method: {segmentation_method}"
    )

    c1, c2, c3 = st.columns(3)

    c1.image(
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        caption="Original experimental frame",
        width="stretch"
    )

    c2.image(
        mask,
        caption=f"{segmentation_method} mask",
        width="stretch"
    )

    c3.image(
        cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
        caption="Melt pool segmentation overlay",
        width="stretch"
    )

else:
    st.error(
        f"Could not decode frame {frame_no} from {selected.name}."
    )

# -----------------------------------------------------------------------------
# Sampled feature measurements and trends
# -----------------------------------------------------------------------------
rows = pd.DataFrame()
if not features.empty and "video_filename" in features.columns:
    rows = features.loc[features["video_filename"].astype(str) == selected.name].copy()

if not rows.empty:
    if "frame_index" in rows.columns:
        rows["frame_index"] = pd.to_numeric(rows["frame_index"], errors="coerce")
        rows = rows.sort_values("frame_index").reset_index(drop=True)
    if "frame_index" in rows.columns and rows["frame_index"].notna().any():
        nearest_idx = (rows["frame_index"] - frame_no).abs().idxmin()
        last = rows.loc[nearest_idx]
    else:
        last = rows.iloc[0]

    st.divider()
    st.subheader("Melt pool measurements — nearest sampled frame")
    timestamp = last.get("timestamp_seconds_reported", np.nan)
    caption = f"Video frame {frame_no:,} • sampled feature frame {int(last['frame_index']):,}" if pd.notna(last.get("frame_index", np.nan)) else f"Video frame {frame_no:,}"
    if pd.notna(timestamp):
        caption += f" • source time {float(timestamp):.4f} s"
    st.caption(caption)

    metric_specs = [
        ("Area", "area_px", 1, " px²"),
        ("Length", "length_px", 2, " px"),
        ("Width", "width_px", 2, " px"),
        ("Aspect ratio", "aspect_ratio", 3, ""),
        ("Mean intensity", "mean_intensity", 1, ""),
        ("Circularity", "circularity", 3, ""),
        ("Eccentricity", "eccentricity", 3, ""),
    ]
    metric_cols = st.columns(4)
    for i, (label, col, digits, suffix) in enumerate(metric_specs):
        metric_cols[i % 4].metric(label, numeric(last.get(col, np.nan), digits, suffix))
    valid_value = last.get("mask_valid", False)
    valid_text = "Yes" if str(valid_value).lower() in {"true", "1"} else "No / inspect frame"
    metric_cols[3].metric("Valid mask", valid_text)

    st.subheader("Melt Pool Stability Index")
    msi_cols = ["MSI_0.1s", "MSI_0.5s", "MSI_1.0s"]
    msi_boxes = st.columns(3)
    for col, box in zip(msi_cols, msi_boxes):
        value = last.get(col, np.nan)
        box.metric(col, "Window warming up" if pd.isna(value) else numeric(value, 3))
    st.caption("MSI is a relative index calculated from temporal fluctuations. Early windows may be unavailable.")

    st.subheader("Temporal trends")
    if "timestamp_seconds_reported" in rows.columns:
        rows["timestamp_seconds_reported"] = pd.to_numeric(rows["timestamp_seconds_reported"], errors="coerce")
        trend_cols = [c for c in ["area_px", "width_px", "length_px", "mean_intensity"] if c in rows.columns]
        msi_present = [c for c in msi_cols if c in rows.columns]
        chart_rows = rows.dropna(subset=["timestamp_seconds_reported"])
        if not chart_rows.empty and trend_cols:
            chart_data = chart_rows.set_index("timestamp_seconds_reported")[trend_cols].apply(pd.to_numeric, errors="coerce")
            st.line_chart(chart_data)
            if msi_present:
                msi_data = chart_rows.set_index("timestamp_seconds_reported")[msi_present].apply(pd.to_numeric, errors="coerce")
                st.line_chart(msi_data)
        else:
            st.warning("No timestamped feature rows are available for this video. Rebuild the feature step if required.")
    else:
        st.warning("The feature CSV has no timestamp_seconds_reported column.")

    with st.expander("View sampled measurements"):
        st.dataframe(rows, width="stretch", hide_index=True)
    st.download_button(
        "Download this video's measurements",
        rows.to_csv(index=False).encode("utf-8"),
        file_name="selected_video_features.csv",
        mime="text/csv",
    )
else:
    st.warning("No feature rows found for this video. Run `python run_pipeline.py --step features`.")

# -----------------------------------------------------------------------------
# Verified process parameters
# -----------------------------------------------------------------------------
if not params.empty and "video_filename" in params.columns:
    exp = params.loc[params["video_filename"].astype(str) == selected.name]
    if not exp.empty:
        st.divider()
        st.subheader("Verified experiment conditions")
        record = exp.iloc[0]
        boxes = st.columns(4)
        for box, label, key, suffix in [
            (boxes[0], "Experiment", "experiment_id", ""),
            (boxes[1], "Laser power", "laser_power_W", " W"),
            (boxes[2], "Scanning speed", "scanning_speed_mm_s", " mm/s"),
            (boxes[3], "Fluence", "fluence", ""),
        ]:
            value = record.get(key, np.nan)
            box.metric(label, "Not mapped" if pd.isna(value) else f"{float(value):g}{suffix}")

# -----------------------------------------------------------------------------
# Anomaly results (precomputed pipeline output)
# -----------------------------------------------------------------------------
if not anomalies.empty and "video_filename" in anomalies.columns:
    ar = anomalies.loc[anomalies["video_filename"].astype(str) == selected.name].copy()
    st.divider()
    st.subheader("Anomaly detection")
    flag_cols = [c for c in ar.columns if c.endswith("_is_anomaly")]
    if not ar.empty and flag_cols:
        counts = {c.replace("_is_anomaly", ""): int(ar[c].fillna(False).astype(bool).sum()) for c in flag_cols}
        st.write("Flagged sampled frames by model:", counts)
        display_cols = [c for c in ["frame_index", "timestamp_seconds_reported"] + flag_cols if c in ar.columns]
        st.dataframe(ar[display_cols], width="stretch", hide_index=True)
        st.caption("Unsupervised outlier flags only; they are not confirmed defect labels.")
        st.download_button(
            "Download anomaly results", ar.to_csv(index=False).encode("utf-8"),
            file_name="selected_video_anomalies.csv", mime="text/csv",
        )
    else:
        st.info("No anomaly rows or model flag columns exist for this selected video.")
else:
    st.warning("Anomaly results are missing. Run `python run_pipeline.py --step anomaly`.")

# -----------------------------------------------------------------------------
# Correlation heatmap and matrix. Explicit if block avoids displaying help objects.
# -----------------------------------------------------------------------------
corr_path = OUT / "correlation_matrix.csv"
if corr_path.exists():
    st.divider()
    st.subheader("Process parameter correlation")
    heatmap_path = OUT / "correlation_heatmap.png"
    if heatmap_path.exists():
        st.image(str(heatmap_path), caption="Process parameter correlation heatmap", width="stretch")
    corr = pd.read_csv(corr_path, index_col=0)
    st.dataframe(corr.style.format("{:.3f}"), width="stretch")
else:
    st.info("Correlation matrix not found yet. Run `python run_pipeline.py --step correlation`.")
from pathlib import Path
import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.realtime_monitor import (
    Segmenter,
    run_recorded_video,
    save_monitoring_results
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
VIDEO_DIR = ROOT / "data" / "videos"
MAPPING_PATH = ROOT / "data" / "metadata" / "video_experiment_mapping.csv"

st.set_page_config(page_title="DED Melt Pool Monitor", page_icon="🔬", layout="wide")
st.title("🔬 DED Melt Pool Monitoring")
st.caption("Recorded-video monitoring simulation • IN718 DED experimental dataset")
st.info(
    "Research prototype using recorded experimental videos. Otsu is the baseline "
    "segmentation method; unsupervised anomaly indicators are not confirmed defects."
)


@st.cache_data(show_spinner=False)
def load_csv(name):
    path = OUT / name
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {name}: {exc}")
        return pd.DataFrame()


def numeric(value, digits=2, suffix=""):
    try:
        if pd.isna(value):
            return "Not available"
        return f"{float(value):,.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "Not available"