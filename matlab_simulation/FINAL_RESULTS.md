# Human Motion Recognition Using IMUs — Final Results

**Status: pipeline implemented and statically verified; NOT YET EXECUTED.**
I have no MATLAB or Octave available in my environment (see PROJECT_STATUS.md),
so every number in the "Results" table below is a placeholder, not a
measurement. Per your instruction not to fabricate results, run `main.m`
yourself (instructions at the bottom) and send me the console output —
I will fill this file in with the real, measured numbers and regenerate
it, or you can copy the auto-populated `experiment_summary.txt` and
`results/metrics/model_comparison.csv` that `main.m` writes on every run.

## Dataset

UCI Human Activity Recognition Using Smartphones Dataset (Anguita et al.,
2012). Two representations are used, kept strictly separate:

- **ML branch**: precomputed 561-dimensional engineered feature vectors
  (`X_train.txt` / `X_test.txt`), one row per 2.56 s / 128-sample window.
- **DL branch**: the raw `Inertial Signals` — 9 channels (total_acc x/y/z,
  body_acc x/y/z, body_gyro x/y/z) × 128 timesteps per window, row-aligned
  with the same windows as the 561-d features.

Official split sizes (train ≈ 7352, test ≈ 2947 windows total across 30
subjects) come from the dataset itself; the exact counts after the
validation carve-out are written by `main.m` into `experiment_summary.txt`
and printed to the console on every run.

## Activities (6 classes)

WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING.
No additional classes were introduced.

## Preprocessing

- **Filtering**: 4th-order zero-phase Butterworth low-pass, 5 Hz cutoff,
  50 Hz sampling rate, applied to the raw IMU windows only.
- **Normalization**: z-score, fit on the TRAIN split only, applied to
  train/validation/test — separately for the 561-d ML features (`mu`,
  `sigma`) and the 9-channel raw signals (`rawMu`, `rawSigma` per channel).
- **Segmentation**: the UCI HAR dataset's native 128-sample / 50%-overlap
  windowing is used as-is; `prepareMATLABMobileData.m` reproduces the same
  configurable windowing for future MATLAB Mobile recordings.
- **Split**: validation is carved out of the official TRAIN set only
  (15% by default, `getConfig().ValSplit`); the official TEST set is never
  touched during training, tuning, or normalization-statistic fitting.

## Models

| Model | Branch | Algorithm |
|---|---|---|
| SVM | ML | RBF-kernel, one-vs-one (`fitcecoc`/`templateSVM`) |
| Random Forest | ML | Bagged trees (`TreeBagger`, 200 trees) |
| Multi-class Boosting Ensemble | ML | `fitcensemble` with `AdaBoostM2` (NOT literally XGBoost — MATLAB has no XGBoost; LogitBoost, the original choice, is binary-only and was replaced) |
| 1D CNN | DL | 3× (Conv1D–BatchNorm–ReLU–Pool–Dropout) → GlobalAveragePool → Dense head, trained on raw 9×128 windows |
| LSTM | DL | 2-layer stacked LSTM → Dense head, trained on raw 9×128 windows |
| CNN-LSTM | DL | 2× (Conv1D–BatchNorm–ReLU–Pool) front-end → 2-layer LSTM → Dense head, trained on raw 9×128 windows |

## Results

*(placeholder — replace with the contents of `results/metrics/model_comparison.csv` after you run `main.m`)*

| Model | Input | Accuracy | Precision | Recall | F1 | Training Time |
|---|---|---|---|---|---|---|
| svm | ML (561-d features) | PENDING | PENDING | PENDING | PENDING | PENDING |
| rf | ML (561-d features) | PENDING | PENDING | PENDING | PENDING | PENDING |
| boosting | ML (561-d features) | PENDING | PENDING | PENDING | PENDING | PENDING |
| cnn | DL (raw 128×9 IMU) | PENDING | PENDING | PENDING | PENDING | PENDING |
| lstm | DL (raw 128×9 IMU) | PENDING | PENDING | PENDING | PENDING | PENDING |
| cnn_lstm | DL (raw 128×9 IMU) | PENDING | PENDING | PENDING | PENDING | PENDING |

## Best Model

PENDING — `evaluateModels.m` prints "Best Model: <name> (<acc>% accuracy)"
to the console and it's also derivable from `results/metrics/model_comparison.csv`
after a real run.

## Error Analysis

PENDING — once you run the pipeline, `results/figures/<model>_confusion_matrix.png`
will show the actual confusions. For UCI HAR specifically, expect (based on
the well-documented behavior of this dataset in the literature, NOT a claim
about your measured run) the hardest pair to be SITTING vs STANDING (very
similar static IMU signatures) and, to a lesser extent, WALKING_UPSTAIRS vs
WALKING_DOWNSTAIRS. I will replace this section with what your confusion
matrices actually show once you send me the run output.

## Limitations of the UCI HAR Dataset

- Fixed 128-sample/50%-overlap windowing and a 50 Hz sampling rate — a
  MATLAB Mobile recording at a different rate/window must be resampled to
  match (handled by `prepareMATLABMobileData.m`/`getConfig.m`).
- Collected from 30 subjects with phones in a fixed waist-mounted position;
  a phone in a pocket, hand, or bag will look different to the model.
- The 561-d ML feature space is UCI-HAR-specific; it cannot be recomputed
  from arbitrary new IMU data without re-implementing the full official
  feature-extraction recipe (out of scope here — see `prepareMATLABMobileData.m`).
- Only 6 discrete activities; transitions between activities are not modeled.

## MATLAB Mobile Extension

`prepareMATLABMobileData.m` converts a MATLAB Mobile sensor-log export
(raw accelerometer + gyroscope) into the same raw 9-channel/128-step window
format the CNN/LSTM/CNN-LSTM models expect, by reconstructing `body_acc`
from `total_acc` via gravity separation (mirroring how the UCI HAR authors
derived it) and applying the identical filtering/normalization pipeline
(via the shared `utils/butterLowpassFilter.m`, `utils/zscoreApplyRawWindows.m`).
The ML branch (SVM/RF/Boosting) is NOT supported for MATLAB Mobile data —
see the scope note in `prepareMATLABMobileData.m` and `featureEngineering.m`.
Real-time inference ready / integration pending — this has been built and
statically reviewed but not tested against a live device (see PROJECT_STATUS.md).

## How to get the real numbers into this file

1. Open the project in MATLAB (R2021b or later recommended — see
   PROJECT_STATUS.md for the version rationale).
2. Run `main.m`.
3. Send me the full console output (or just the "MODEL PERFORMANCE
   COMPARISON" table + any error text), or attach the generated
   `results/metrics/model_comparison.csv` and `experiment_summary.txt`.
4. I will update this file, `PROJECT_STATUS.md`, and fix anything the run
   surfaces, then you rerun — repeating until the full pipeline completes
   cleanly with real, verified numbers.
