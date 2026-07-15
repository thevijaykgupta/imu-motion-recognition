# Project Status — Human Motion Recognition Using IMUs

## Implementation Status

Code-complete and statically reviewed; **not yet executed by me** — I have
no MATLAB or Octave available in this environment (cloud sandbox has
neither installed and package-manager access to install Octave was
blocked; your PC is reachable only for file read/write, not command
execution). Every `.m` file was manually re-derived from the original
project's logic, re-audited line-by-line, and checked with a custom
bracket/block (`if/for/while/function`…`end`) balance verifier across all
24 files plus a cross-file function-call/definition consistency check —
both passed with zero issues. Neither check can catch toolbox-specific
runtime errors (wrong argument types, unavailable functions on an older
release, etc.) — only real execution in MATLAB can. See "Remaining human
action" in my chat summary for the run/iterate loop this implies.

## Dataset Status

Not verified present — `data/UCI_HAR_Dataset/` did not exist in the
project folder I was given (only the source `.m` files were there,
inside a mis-scaffolded folder — see "Known Limitations"). `loadDataset.m`
will attempt to auto-download the official UCI HAR zip on first run if the
folder is missing; if your MATLAB machine has no internet access, download
manually from the UCI ML Repository and extract to
`data/UCI_HAR_Dataset/` (must contain `train/`, `test/`, and each with an
`Inertial Signals/` subfolder — the DL branch depends on this subfolder
existing, not just the `X_train.txt`/`X_test.txt` feature files).

## ML Status

Preserved with one fix. `trainSVM.m` and `trainRandomForest.m` were left
functionally unchanged (audit found no defects — you reported these
already trained successfully). `trainXGBoostEquivalent.m` was rewritten:
it used `fitcensemble(..., 'Method', 'LogitBoost', ...)`, which is a
**binary-classification-only** method in MATLAB and is invalid for this
6-class problem — the root cause of your reported boosting failure. It now
uses `'AdaBoostM2'` (MATLAB's dedicated multi-class boosting method) with
shallow weak learners (depth 4) to keep the boosting weight updates
stable; the model's field name changed from `models.xgb` to
`models.boosting` throughout, and it is labeled "Multi-class Boosting
Ensemble" everywhere in output/plots — never called XGBoost, since MATLAB
does not ship XGBoost.

## DL Status

Root cause fixed, not execution-verified. The original `main.m` fed the
DL models (`trainCNN`/`trainLSTM`/`trainCNNLSTM`) the 561-d engineered
feature vectors reshaped as single-channel length-561 "sequences" via a
local `toSeqCell` helper — exactly the anti-pattern you flagged, and the
root cause behind errors like the `MinLength`/pooling-dimension failures
you'd already hit. `loadDataset.m` already parsed the raw
`Inertial Signals/*.txt` files into `dataset.trainSignals`/`testSignals`
(9 channels × 128 samples per window) but nothing downstream ever used
them. Fixed by rewriting `preprocessData.m` to build a proper DL branch
(`pp.X_train_raw`/`X_val_raw`/`X_test_raw`, each an Nx1 cell array of
real `[9 channels × 128 timesteps]` windows, filtered and per-channel
normalized on TRAIN statistics only) and rewiring `main.m` to train the
three DL models on that branch. `trainCNNLSTM.m`'s cell-formatting helper
also had an independent bug — it flattened every sample to a single
channel via `reshape(x,1,[])`, which would have silently collapsed all 9
channels even if fed correct data; this has been fixed to match
`trainCNN.m`/`trainLSTM.m`'s (now-unified) `[numChannels x seqLen]`
contract. Layer architectures (Conv1D/BatchNorm/Pool/Dropout/LSTM/Dense
stacks) were kept as designed — they were never the problem; the input
data was. `'Plots'` in `trainingOptions` was changed from
`'training-progress'` to `'none'` (a live figure window is unreliable in
non-interactive/`-batch` MATLAB sessions); training/validation curves are
instead captured programmatically from `trainNetwork`'s `info` output
(release-version-tolerant via `utils/extractTrainingCurves.m`) and saved
as PNGs.

## Evaluation Status

Implemented, not execution-verified. `evaluateModels.m` now also measures
real per-model inference time and merges in training time (captured via
`tic`/`toc` around each `trainXxx` call in `main.m`); models that fail to
train are skipped rather than crashing the whole run, and are reported as
failed, never given a substitute or estimated score.

## Inference Status

Implemented, not execution-verified. `predictActivity.m` (low-level:
already-preprocessed sample → prediction) was kept API-compatible;
`preprocessAndPredict.m` is new — it's the full "new raw IMU data → same
filtering → same normalization → correctly-shaped input → model →
activity + confidence" pipeline, built on the exact same normalization/
filtering utility functions (`utils/zscoreApplyFeatures.m`,
`utils/zscoreApplyRawWindows.m`, `utils/butterLowpassFilter.m`) that
`preprocessData.m` uses during training, so inference-time preprocessing
cannot silently drift from training-time preprocessing. `main.m` Step 8
runs one real test-set sample through this full pipeline per available
model as a smoke test and logs it to `results/predictions/inference_demo.txt`.

## MATLAB Mobile Status

Adapter implemented (`prepareMATLABMobileData.m`), not tested against a
live device or a real exported file (I have neither). Its top-level input
format (`readMobileSensorData` → struct with `Acceleration`/
`AngularVelocity` timetables, units m/s²/rad/s) was verified against
MathWorks' own documentation (see Sources in my chat reply), not invented;
the exact inner per-axis column names were not published there, so the
adapter auto-detects common naming conventions and fails with a clear,
actionable error (listing the real column names it found) rather than
silently mis-mapping axes if detection fails — you can override via the
`AccelVars`/`GyroVars` options. It reconstructs the UCI-HAR-style 9-channel
representation (total_acc/body_acc/body_gyro) from a phone's raw 6-channel
stream via gravity separation, so it's compatible with the already-trained
DL models. **The ML branch (SVM/RF/Boosting) does not support MATLAB
Mobile data** — those models need the official 561-feature UCI HAR
recipe, which is not reimplemented here (deliberately, to avoid
overengineering a Bachelor's/Master's-level project); calling it will
raise a clear dimension-mismatch error rather than a wrong prediction.
Labeled "Real-time inference ready / integration pending" per your
instructions — do not treat it as validated against live streaming.

## Toolbox Requirements

- Statistics and Machine Learning Toolbox (`fitcecoc`, `TreeBagger`,
  `fitcensemble`)
- Deep Learning Toolbox (`trainNetwork`, `sequenceInputLayer`,
  `convolution1dLayer`, `maxPooling1dLayer`, `globalAveragePooling1dLayer`,
  `lstmLayer`)
- Signal Processing Toolbox (`butter`, `filtfilt`)
- `convolution1dLayer`/`maxPooling1dLayer`/`globalAveragePooling1dLayer`
  require **R2021b or later**. The original project already used these
  (the failures you hit were data-shape errors, not "function not found"
  errors), so I've assumed your MATLAB is R2021b+ rather than downgrading
  the architecture. `main.m` records the actual detected version (via
  `ver('MATLAB')`) into `experiment_summary.txt` on every run — if that
  turns out to be older than R2021b, tell me and I'll swap these layers
  for a 2-D-image-reshape equivalent that works on older releases.

## Known Limitations

- **I could not execute this pipeline.** No MATLAB/Octave in my cloud
  sandbox (Octave install was blocked by the sandbox's package-mirror
  policy), and the device bridge to your PC only reads/writes files, it
  cannot run programs. Every number in `FINAL_RESULTS.md` is a labeled
  placeholder, not a measurement — see that file for the run/iterate loop
  to get real results.
- The project folder you pointed me to
  (`HumanMotionRecognition_MATLAB_Stage1/HumanMotionRecognition_MATLAB/`)
  contains one leftover, incorrectly-named directory:
  `{data,models,results,plots,reports,utils,simulink}` (a single folder
  whose literal name is that whole brace expression — evidence a
  `mkdir {a,b,c}`-style command was run in a shell without brace
  expansion, e.g. cmd.exe). It's empty and harmless, but I could not
  delete it (my file-bridge tools can write and read but not delete on
  your machine) — feel free to delete it by hand. The correct
  `data/`, `models/`, `results/`, `plots/` directories are created fresh
  by the scripts themselves (`mkdir` calls in `main.m`) the first time you
  run the pipeline.
- `HumanMotionRecognition.prj` (a binary/XML MATLAB Project file) was
  **not created**. It isn't required for anything in this pipeline — you
  run `main.m` directly — and hand-authoring that binary format without
  MATLAB itself risks delivering a file that fails to open. Tell me if you
  specifically want one and I'll describe how to generate it from within
  MATLAB (File → New → Project → From Folder).
- `featureEngineering.m`/`utils/extractFeaturesFromDataset.m` compute a
  simplified 13-statistic feature set, NOT the official UCI HAR 561-feature
  recipe (which includes FFT/frequency-domain features, autocorrelation,
  signal-magnitude-area, etc.). They're kept as a documented fallback
  utility, not wired into the ML training path (which correctly uses the
  dataset's own precomputed 561-d features) — see the scope notes in both
  files.

## Files Modified

`preprocessData.m`, `trainXGBoostEquivalent.m`, `trainCNN.m`, `trainLSTM.m`,
`trainCNNLSTM.m`, `evaluateModels.m`, `generatePlots.m`, `saveModels.m`,
`loadModels.m`, `predictActivity.m`, `main.m`, `featureEngineering.m`
(scope-note only), `utils/extractFeaturesFromDataset.m` (scope-note +
config default only), `loadDataset.m` (comment-only, logic unchanged),
`trainSVM.m`/`trainRandomForest.m` (comment-only, logic unchanged).

## Files Created

`getConfig.m`, `preprocessAndPredict.m`, `prepareMATLABMobileData.m`,
`utils/butterLowpassFilter.m`, `utils/zscoreApplyFeatures.m`,
`utils/zscoreApplyRawWindows.m`, `utils/extractTrainingCurves.m`,
`utils/writeExperimentSummary.m`, `FINAL_RESULTS.md`, `PROJECT_STATUS.md`.
(`experiment_summary.txt` and the full `results/` tree are generated at
runtime by `main.m`, populated with real values from your actual run —
not pre-created here, to avoid anything that looks like a fabricated
result.)
