# Project Status — Human Motion Recognition Using IMUs (MATLAB)

Last updated: 2026-11-27. The earlier, pre-execution status report is preserved in
`docs_history/PROJECT_STATUS_pre_execution_2025-08-18.md`. `PROJECT_STATUS_1.md`
is an older duplicate, kept unchanged.

## Summary

| Area | Status | Evidence |
|---|---|---|
| Environment | MATLAB R2025b with the Statistics & ML, Deep Learning and Signal Processing toolboxes | `results/experiment_summary.txt` |
| Dataset | UCI HAR present at `data/UCI HAR Dataset` (repository root), including `Inertial Signals` | loaded in every run |
| Pipeline (`main.m`) | **Completes end-to-end** | `results/console.log` |
| SVM / RF / Boosting | Trained, saved, evaluated | `models/{svm,rf,boosting}_model.mat` |
| 1-D CNN / LSTM / CNN-LSTM | Trained, saved, evaluated | `models/{cnn,lstm,cnn_lstm}_model.mat` |
| Unit tests | **10 / 10 passed** | `results/logs/unit_tests_final.txt` |
| Inference from saved models | Validated on real test windows for all 6 models | `results/logs/validation_extras.txt` |
| Synthetic IMU simulation | Runs; results reported as measured | `results/simulation/synthetic_imu_results.csv` |
| MATLAB Mobile adapter | Validated on a synthetic stream only; **no real phone export tested** | `results/logs/validation_extras.txt` |
| Live/real-time streaming from a phone | **Not implemented / not tested** | — |

Measured accuracy and F1 for each model are in `FINAL_RESULTS.md`. The best
model is the SVM at 94.37 % accuracy and 0.9421 macro F1.

## Saved artifacts (`matlab_simulation/models/`)

| File | Content |
|---|---|
| `svm_model.mat`, `rf_model.mat`, `boosting_model.mat` | ML models (variable `model`) |
| `cnn_model.mat`, `lstm_model.mat`, `cnn_lstm_model.mat` | DL networks (variable `model`) |
| `preprocessing_params.mat` | `mu/sigma` (561-d), `rawMu/rawSigma` (9 channels), filter/window parameters, labels |
| `training_times.mat` | Measured training time per model |
| `cnn_training_info.mat` | CNN training history (used for the training-curve plot) |

The file names use underscores (`svm_model.mat` rather than `svmmodel.mat`)
because that is what `saveModels.m` and `loadModels.m` already use.

## Toolbox requirements

- Statistics and Machine Learning Toolbox: `fitcecoc`, `TreeBagger`, `fitcensemble`, `cvpartition`
- Deep Learning Toolbox: `trainNetwork`, `convolution1dLayer`, `lstmLayer`
- Signal Processing Toolbox: `butter`, `filtfilt`
- Optional: Navigation / Sensor Fusion Toolbox (`imuSensor`). It is not
  installed here, and `simulateAdvancedIMU.m` falls back to a parametric
  noise model.
- Optional: MATLAB Mobile support (`readMobileSensorData`, `mobiledev`), needed only to read real phone recordings.

## Fixes made during completion (2026-11-27)

The handover state was as follows. Run 1 had completed with 5/6 models; the
1-D CNN failed with "Out of memory. The likely cause is an infinite
recursion". The unit-test status was unknown.

1. **1-D CNN.** The recursion came from a local helper in `trainCNN.m` that
   called itself. Antigravity had already renamed it to `toSequenceFormatCNN`
   after run 1. That fix was verified here: the CNN trained in 333.6 s and
   reached 92.47 % test accuracy.
2. **Boosting confidence.** `predictActivity.m` returned raw AdaBoostM2 scores
   as "confidence" (for example 5.214). Those scores are now normalized to a
   [0, 1] vote share and flagged as uncalibrated.
3. **`main.m` resume mode.** `IMU_REUSE_MODELS=1` reuses saved models only if
   the saved normalization statistics match the current run. Without it, a
   full retrain is the default.
4. **Model status reporting.** Failed models are now listed as `FAILED` in
   `model_comparison.csv`, and every row has a `Status` column.
5. **New outputs.** `main.m` now also writes `model_comparison.xlsx`,
   `per_class_metrics.csv`, `results/experiment_summary.txt` and
   `results/console.log`.
6. **MATLAB Mobile units.** `prepareMATLABMobileData.m` passed m/s² straight
   to models trained on g, so inputs were about 9.8× too large. It now
   converts with an `AccelUnits` option (default `'m/s^2'`). It also documents
   that its windows are already filtered, so callers should use
   `'ApplyFilter', false`.
7. **`simulateAdvancedIMU.m`.** Rewritten to use UCI units and the UCI device
   frame (gravity on +x when upright, from the training-set class means). The
   old version used 9.81 m/s² on the z axis. It now evaluates all saved DL
   models over 20 windows per scenario, and its `imuSensor` path generates
   only the noise terms.
8. **`demoInference.m`.** It used random or wrong-unit synthetic input. It now
   uses real UCI test windows, `demoInference(model, k)`, and prints the true
   label.
9. **Tests.** Four tests were added: stratified split, raw-signal
   normalization fit on the training split only, bounded boosting confidence,
   and saved-model load plus inference. No existing test was weakened.

Backups of every file modified in this session are in `../backups_claude/`.

## Remaining items / reviewer notes

- **Real MATLAB Mobile recording.** Record a Sensor Log (accelerometer and
  angular velocity, at least 3 s, phone at the waist), then run:
  `s = readMobileSensorData('sensorlog_*.zip'); w = prepareMATLABMobileData(s, getConfig());`
  Feed each window to `preprocessAndPredict(..., 'ApplyFilter', false)`.
  Expect a domain shift, because phone placement and axes will differ from UCI HAR.
- **Live streaming.** A rolling buffer from `mobiledev` that calls
  `preprocessAndPredict` is not implemented.
- **`imuSensor` path.** It has not been executed, because the toolbox is
  absent. The synthetic walking model is too idealized: deep learning
  recognition of synthetic walking is 15–30 %.
- **Statistical robustness.** The results come from one seed and one split.
  Subject-wise cross-validation would strengthen the comparison.
- **ML models and new data.** They cannot run on MATLAB Mobile data unless
  the official 561-feature extraction is reimplemented.
