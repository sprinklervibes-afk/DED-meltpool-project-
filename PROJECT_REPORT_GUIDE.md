# Project report guide

Use this as a structure, not as a source of fabricated results.

1. Abstract — summarize the implemented pipeline and actual findings after running it.
2. Introduction — DED process, melt pool monitoring motivation.
3. Dataset — IN718; 16 experimental rows; laser power, scanning speed, fluence, bead height; describe mapping and video metadata verification.
4. Methodology — frame extraction, preprocessing, Otsu baseline, manually annotated masks, U-Net, feature extraction, MSI, correlation, anomaly detection.
5. Results — include only plots/tables produced from actual data. Report limitations.
6. Discussion — compare conditions and interpret associations cautiously.
7. Conclusion and future work — camera calibration, verified frame rate, more labelled defects, held-out video validation, physical camera integration.

Do not report segmentation accuracy without ground-truth masks. Do not call anomaly flags confirmed defects without independent validation.


## Current package run notes
- Frame sampling was executed at 10 frames/second.
- Temporal MSI values become available after enough samples accumulate in
  each rolling window. The initial frames are a normal warm-up period.
- Blank/near-uniform frames are excluded from the Otsu foreground mask.
- The correlation stage is deliberately skipped until the video-to-experiment
  mapping CSV has been confirmed.
