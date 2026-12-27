# Task 8 — Recorded-video real-time melt-pool monitoring

This module integrates sequential video reading, per-frame preprocessing, segmentation, geometric/optical features, a rolling temporal buffer, MSI, anomaly scoring, sustained-warning logic, latency/FPS measurement and timestamped CSV export.

## Run it

1. Open this project folder in VS Code.
2. Activate your virtual environment.
3. Install the normal project dependencies if not already installed:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. Start the dashboard:

   ```powershell
   streamlit run app.py
   ```

5. Expand **Task 8 — Real-Time Melt Pool Monitoring**.
6. Choose an experiment, set the maximum number of frames (start with 300), choose replay speed, and press **Start Task 8 monitoring simulation**.
7. The dashboard shows the current frame, segmentation mask, warning overlay, status, latency and effective processing FPS.
8. Download the timestamped CSV from the results section. It is also saved automatically in `outputs/` with a unique run name.

## What each step does

| Assignment operation | Implementation |
|---|---|
| 1. Read video sequentially | `cv2.VideoCapture.read()` processes frames from the beginning in order. |
| 2. Preprocess current frame | Grayscale, Gaussian + median filtering and CLAHE contrast enhancement. |
| 3. Deep-learning segmentation | Loads `models/unet.pth` when a trained checkpoint exists. Otherwise it explicitly uses Otsu baseline segmentation. |
| 4. Extract features | Area, perimeter, length, width, aspect ratio, circularity, solidity, centroid, eccentricity and optical intensity features. |
| 5. Temporal feature buffer | A rolling one-second deque stores recent frame features. |
| 6. Calculate MSI | Relative MSI for 0.1 s, 0.5 s and 1.0 s windows, using the source-reported FPS. |
| 7. Generate anomaly score | Uses the saved Isolation Forest in `models/anomaly_models.joblib`. |
| 8. Detect sustained abnormal conditions | Requires five consecutive Isolation Forest anomaly flags before the status becomes sustained/critical. |
| 9. Visual warning | Overlay uses green for non-flagged frames and red for flagged frames; status text distinguishes normal, isolated warning and sustained warning. |
| 10. Measure latency and effective FPS | Measures per-frame processing latency and its reciprocal. |
| 11. Save timestamped results | Source timestamp is frame index / reported FPS; every processed frame is written to a run-specific CSV. |

## Important scientific limitations — do not hide these in a presentation

- **No trained U-Net checkpoint is currently included.** The `data/masks/` directory has no human-annotated ground-truth masks. Therefore the current run uses the Otsu baseline and labels it as such. Do not describe this run as deep-learning segmentation.
- To complete the deep-learning part, annotate diverse frames and save matching binary masks in `data/masks/<video_stem>/`, then run `python train_unet.py --epochs 25`. The existing training script requires at least 10 matched image/mask pairs; the assignment recommends approximately 100–200 diverse annotated frames. Evaluate on held-out videos before reporting segmentation accuracy.
- The saved Isolation Forest was trained on the existing extracted feature dataset. Its unsupervised flags are not confirmed defects and are not an independently validated defect classifier. The five-frame rule is an operational persistence rule, not a physically validated defect threshold.
- Video files report unusually high FPS (approximately 800 in some files). The CSV preserves source-reported timestamps. Verify original camera/export settings before treating these as physical timestamps or comparing real process time.
- Display refresh is throttled for usability. Every frame up to the selected limit is processed sequentially; source timestamps remain separately recorded in the output CSV.
- Effective processing FPS is the reciprocal of measured processing latency. It is not the same as the source video's reported FPS.

## Output

Files named `outputs/realtime_monitor_<video>_<run-time>.csv` contain one row per processed frame, including source timestamp, extracted features, MSI values, anomaly score/flag, sustained-warning state, segmentation method, processing latency and effective processing FPS.
