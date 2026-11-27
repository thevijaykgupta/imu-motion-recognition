# CHANGELOG - Human Motion Recognition Using IMUs

All notable changes to this project are documented in this file.
This project has been upgraded to a technically correct, MATLAB-first, reproducible implementation addressing the technical review feedback.

---

## [Completion pass] - 2026-11-27 (after the Antigravity handover)

### Verified
- Run 1 (`main.m`) had trained and saved SVM, RF, Boosting, LSTM and CNN-LSTM. The 1-D CNN failed (infinite recursion in its sequence helper, already renamed by Antigravity).
- Resume run: the 1-D CNN trained successfully (92.47 % test accuracy); all six models evaluated; unit tests 10/10 pass.

### Fixed
- `predictActivity.m`: AdaBoostM2 scores are normalized to a [0,1] vote share (previously "confidence" could be 5.2); flagged as uncalibrated.
- `prepareMATLABMobileData.m`: converts m/s² to g (UCI HAR unit) through a new `AccelUnits` option; documents `'ApplyFilter', false` for its pre-filtered windows.
- `simulateAdvancedIMU.m`: uses UCI units and device frame (gravity on +x when upright, from training-set class means); evaluates all saved DL models over 20 windows per scenario; writes `results/simulation/synthetic_imu_results.csv`.
- `demoInference.m`: uses real UCI HAR test windows (`demoInference(model, k)`) and prints the true label.

### Added
- `main.m`: opt-in resume mode (`setenv('IMU_REUSE_MODELS','1')`) with a check that the saved preprocessing statistics match; `Status` column with FAILED rows; `model_comparison.xlsx`, `per_class_metrics.csv`, `results/experiment_summary.txt`, `results/console.log`, `models/training_times.mat`, `models/<dl>_training_info.mat`.
- `tests/PipelineUnitTest.m`: stratified-split, train-only raw normalization, bounded boosting confidence, and saved-model load + inference tests.
- `tests/validateExtras.m`: demo for all models + IMU simulation + Mobile adapter check.
- `FINAL_RESULTS.md`, `PROJECT_STATUS.md` rewritten with measured results; the pre-execution versions are archived in `docs_history/`.
- `README.md`: MATLAB-first section (requirements, commands, measured results); Python is marked as a secondary prototype; unsupported ~96 % claims removed; license line points to MIT `LICENSE`.

---

## [Unreleased] - 2026-11-27

### Summary of Changes
- Established full pristine baseline backup of all existing MATLAB and report assets in persistent scratch storage.
- Upgraded repository structure so MATLAB is the primary, production-ready implementation, preserving all Python implementations and trained models.
- Resolved all reviewer defects: CNN-LSTM MinLength, ECOC SVM posterior probabilities, AdaBoostM2 learner accounting and configuration, stratified train/validation partitioning, unified toSequenceFormat, robust model dispatch, fault-tolerant evaluation, and inference demo.

### Modified Files & Fixes
- `trainCNNLSTM.m`: Added `'MinLength', min(8, seqLen)` to `sequenceInputLayer`. Reused consolidated `toSequenceFormat`.
- `trainCNN.m` & `trainLSTM.m`: Consolidated to shared `toSequenceFormat`.
- `trainSVM.m`: Configured `FitPosterior=true` in `fitcecoc` to allow genuine calibrated posterior probability calculation.
- `trainXGBoostEquivalent.m`: Validated AdaBoostM2 multi-class boosting and added honest reporting of requested vs. actually fitted learners.
- `preprocessData.m`: Implemented stratified holdout splitting using `cvpartition(dataset.y_train, 'Holdout', opt.ValSplit, 'Stratify', true)`.
- `evaluateModels.m`: Corrected model-type dispatch for `TreeBagger`, `ClassificationModel`, `SeriesNetwork`, `DAGNetwork`, `dlnetwork`. Corrected classification metric extraction.
- `predictActivity.m`: Fixed probability extraction for SVM (`ClassificationECOC` 4th output `Posterior`), Random Forest (`TreeBagger`), and Deep Learning models. Only apply `MinConfidence` when genuine posterior probabilities exist.
- `main.m`: Wrapped each model evaluation in individual `try/catch` to ensure evaluation fault tolerance. Auto-detected dataset paths (`data/UCI_HAR_Dataset` or `data/UCI HAR Dataset`). Preallocated comparison tables. Reused preprocessing parameters.
- `demoInference.m`: Created standalone script to load saved models and preprocessing parameters and run single-window inference without retraining.
