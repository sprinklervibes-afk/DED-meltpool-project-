DED MELT POOL PROJECT — BEGINNER START GUIDE
============================================

WHAT IS INCLUDED
- 16 unique experimental MP4 videos (exact duplicate uploads removed)
- Your original Excel experiment table and mini-project assignment PDF
- Python scripts for video metadata, frame extraction, preprocessing,
  baseline segmentation, feature extraction, stability analysis,
  parameter correlation, anomaly detection, and Streamlit monitoring
- An optional U-Net training workflow and a simple mask annotation helper
- A video-to-experiment mapping template

IMPORTANT SCIENTIFIC LIMITATIONS
1. The user has confirmed all 16 video-to-experiment matches. The canonical
   mapping is data/metadata/video_experiment_mapping.csv. The original video
   filenames are retained on disk; the dashboard displays friendly experiment
   labels without renaming source files.
2. Exact duplicate video uploads were removed. The package contains 16
   unique videos, not 23 unique recordings.
3. Video metadata reports unusual frame rates (roughly 222–813 fps). These
   values must be verified against the original camera/export settings.
   The scripts preserve reported metadata and use it for timestamps. Do not
   claim physical timing is correct until verified.
4. U-Net requires manually annotated masks. The package does not invent
   ground-truth masks. Otsu thresholding is provided as a baseline. Create
   masks before training U-Net.
5. LOF and Roughness remarks are the only explicit defect-related labels in
   the supplied spreadsheet. Blank remarks are not proof of defect-free data.
6. The anomaly models are unsupervised. Their output is an anomaly score,
   not a confirmed manufacturing defect diagnosis.

RECOMMENDED SETUP (Windows)
1. Install Python 3.10 or 3.11 from https://www.python.org/downloads/
   During installation tick "Add Python to PATH".
2. Extract this ZIP to a folder such as C:\DED_MeltPool_Project
3. Open that folder in VS Code, or open Command Prompt in that folder.
4. Create an environment:
      py -3.11 -m venv .venv
      .venv\Scripts\activate
5. Install packages:
      python -m pip install --upgrade pip
      pip install -r requirements.txt
6. Start with:
      python run_pipeline.py

RUN THE PROJECT
A. Check videos and generate metadata:
      python run_pipeline.py --step metadata
B. Extract 10 frames per second (recommended starting point for 0.1 s windows):
      python run_pipeline.py --step extract --sample-fps 10
C. Preprocess and run Otsu baseline:
      python run_pipeline.py --step process
D. Extract features and calculate MSI:
      python run_pipeline.py --step features
E. Correlation plots (only mapped experiments are joined to parameters):
      python run_pipeline.py --step correlation
F. Train anomaly models:
      python run_pipeline.py --step anomaly
G. Launch dashboard:
      streamlit run app.py

OR RUN ALL STEPS:
      python run_pipeline.py --step all --sample-fps 100

VIDEO / EXPERIMENT MAPPING
Open data/metadata/video_experiment_mapping.csv.
For each experiment row, set video_filename to the correct WhatsApp video
filename only after confirming the mapping. The supplied filenames from
Excel are preserved in excel_original_video_name. Do not map by upload order.
Then rerun:
      python run_pipeline.py --step correlation

ANNOTATING MASKS FOR U-NET
1. Run extraction and preprocessing first.
2. Open a frame in data/frames/<video_stem>/.
3. Use the helper:
      python annotate_mask.py --image "PATH_TO_FRAME.png"
4. Draw a polygon around the melt pool with left-clicks; press ENTER to save,
   ESC to cancel. Save the mask under data/masks/<video_stem>/ with the same
   image filename.
5. Annotate diverse frames from different videos and conditions. The assignment
   suggests around 100–200 images. Make sure masks are checked by a human.
6. Train:
      python train_unet.py --epochs 25
   This requires PyTorch. GPU is recommended but not essential for a small test.
7. The project pipeline will use a trained model only if models/unet.pth exists.

BEGINNER NOTE
Run one step at a time and inspect outputs before moving on. The first run can
take time because videos are processed. Do not present example/placeholder
results as experimental findings.


UPGRADED VERSION NOTES
- Default sampling is now 10 frames/second, so 0.1 s, 0.5 s and 1 s
  temporal windows can be estimated after the required history is collected.
- MSI is intentionally blank during the first frames of each window (warming up);
  it should no longer remain blank throughout the clip when enough samples exist.
- Blank/near-uniform frames are rejected by the Otsu baseline instead of being
  classified as an almost-full-frame melt pool.
- The Excel mapping template now uses the correct EXP. column. Video mapping
  remains blank until you confirm each correspondence.
- Dashboard includes a frame viewer, segmentation comparison, metrics, time
  series and downloadable feature/anomaly tables.

HOW TO USE THE UPGRADED DASHBOARD
1. Start the app using RUN_DASHBOARD.bat (or `streamlit run app.py`).
2. Select a video from the sidebar.
3. Move the frame slider to inspect the original frame, Otsu mask and overlay.
4. Scroll to measurements, MSI values and temporal trend charts.
5. "Warming up" means the selected time window does not yet contain enough
   sampled frames; it is not a software error.
6. Run RUN_ANALYSIS.bat after changing the sample rate or if you want to
   regenerate the analysis outputs.

SAFE UPGRADE
Extract this upgraded ZIP into a NEW folder. Keep your previous project folder
until you confirm the upgraded one works. Your original videos and spreadsheet
are included again in this ZIP.


MAPPING STATUS — CONFIRMED
The user has confirmed the 16 matches in
data/metadata/VERIFIED_MAPPING_WORKSHEET.xlsx. The canonical mapping has been
written to data/metadata/video_experiment_mapping.csv and correlation outputs
have been regenerated. You do not need to fill the mapping template again.


TASK 8 — RECORDED-VIDEO REAL-TIME MONITORING
- Open the dashboard with `streamlit run app.py`.
- Expand “Task 8 — Real-Time Melt Pool Monitoring”.
- Select a verified experiment, choose a frame limit and replay speed, then
  press “Start Task 8 monitoring simulation”.
- The app reads frames sequentially, preprocesses, segments, extracts features,
  updates a rolling buffer, calculates MSI, scores anomalies, detects five
  consecutive anomaly flags, displays a warning overlay, measures latency/FPS,
  and saves a timestamped CSV under outputs/.
- Read TASK8_GUIDE.md for operation-by-operation details and limitations.

TASK 8 VALIDATION STATUS
- Sequential replay, preprocessing, feature extraction, temporal buffer, MSI,
  saved-model anomaly scoring, persistence warning, visual overlay, latency/FPS
  measurement and timestamped CSV logging are implemented.
- The trained U-Net checkpoint is NOT present because no human-annotated masks
  are supplied in data/masks/. The app transparently uses Otsu baseline until
  masks are annotated and `python train_unet.py --epochs 25` is run.
- Reported source FPS is unusually high and must be checked against the original
  camera/export settings before interpreting timestamps as physical time.
