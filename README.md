# Human Motion Recognition Using IMU Data

Human activity recognition from smartphone IMU (accelerometer + gyroscope) data
on the UCI HAR dataset, comparing three classical ML models and three deep
learning models.

> **Primary implementation: MATLAB** (`matlab_simulation/`) — this is the
> submission for the MATLAB/Simulink Challenge Project Hub. The Python code in
> the repository root is a **secondary prototype / reference implementation**
> kept for comparison; its numbers are not the reported results.

## MATLAB implementation (primary)

### Requirements

- **MATLAB R2025b** (tested; developed against R2021b+ APIs)
- Statistics and Machine Learning Toolbox — SVM, Random Forest, Boosting
- Deep Learning Toolbox — 1-D CNN, LSTM, CNN-LSTM
- Signal Processing Toolbox — Butterworth filtering (`butter`, `filtfilt`)
- Optional: Navigation / Sensor Fusion Toolbox (`imuSensor` noise model in
  `simulateAdvancedIMU.m`; a parametric noise model is used when absent)

### Dataset

UCI Human Activity Recognition Using Smartphones (Anguita et al., 2012).
Place the extracted dataset at `data/UCI HAR Dataset/` (repository root) with
`train/`, `test/` and both `Inertial Signals/` folders. `main.m` also accepts
`matlab_simulation/data/UCI HAR Dataset` or `.../UCI_HAR_Dataset`.

- ML models use the official 561-d engineered features (`X_train.txt`).
- DL models use the raw 9-channel × 128-sample `Inertial Signals` windows.
- 15 % of the official training set is held out (stratified) for validation;
  the official test set (2947 windows) is used only for final evaluation.
  Normalization statistics are fit on the training split only.

### Run

```matlab
cd matlab_simulation
main                                   % full pipeline: trains + evaluates all 6 models
```

Resume mode — reuse models already saved in `models/` and train only the
missing ones (saved preprocessing statistics are checked against the
current run first):

```matlab
setenv('IMU_REUSE_MODELS','1'); main
```

Unit tests:

```matlab
cd matlab_simulation
addpath(genpath(pwd)); results = runPipelineTests();
```

Inference with a saved model (no retraining):

```matlab
demoInference('svm')        % or 'rf','boosting','cnn','lstm','cnn_lstm'
demoInference('cnn', 42)    % window #42 of the official UCI HAR test set
[models, params] = loadModels('models');
[act, conf] = preprocessAndPredict(models.lstm, 'lstm', rawWindow128x9, params);
```

Synthetic IMU simulation (advanced variation):

```matlab
simulateAdvancedIMU()       % evaluates every saved DL model on synthetic windows
```

### Measured results (official UCI HAR test set, 2947 windows)

| Model | Input | Accuracy | Macro F1 | Training time (s) |
|---|---|---|---|---|
| SVM (RBF, ECOC) | 561-d features | **0.9437** | **0.9421** | 15.8 |
| Random Forest (200 trees) | 561-d features | 0.9274 | 0.9254 | 354.7 |
| Boosting (AdaBoostM2, 150 learners) | 561-d features | 0.9206 | 0.9189 | 82.0 |
| 1-D CNN | raw 9×128 IMU | 0.9247 | 0.9244 | 333.6 |
| LSTM | raw 9×128 IMU | 0.9121 | 0.9129 | 423.2 |
| CNN-LSTM | raw 9×128 IMU | 0.9152 | 0.9149 | 250.3 |

MATLAB R2025b, single CPU, seed 42; source: `matlab_simulation/results/metrics/model_comparison.csv`.
Unit tests: 10/10 passed. The MATLAB Mobile adapter has been checked on synthetic data only, not on a real phone recording.

Full details: [`matlab_simulation/FINAL_RESULTS.md`](matlab_simulation/FINAL_RESULTS.md),
[`matlab_simulation/PROJECT_STATUS.md`](matlab_simulation/PROJECT_STATUS.md).

### Outputs

| Path (under `matlab_simulation/`) | Content |
|---|---|
| `models/*_model.mat`, `models/preprocessing_params.mat` | Trained models (variable `model`) and preprocessing statistics |
| `results/metrics/model_comparison.csv` / `.xlsx` | Accuracy, macro precision/recall/F1, training & inference time, status |
| `results/metrics/per_class_metrics.csv` | Per-activity precision / recall / F1 / support |
| `results/figures/` | Confusion matrices, accuracy comparison, class distribution, training curves |
| `results/predictions/` | Per-model test-set predictions, inference smoke test |
| `results/experiment_summary.txt`, `results/console.log` | Run summary and full console log |

---

# Python prototype (secondary reference)

The sections below describe the original Python prototype. Its accuracy
figures were never reproduced in this repository and are not reported
results; see the MATLAB results above.

## 🚀 Quick Start (Python prototype)

### 1. Installation

```bash
# Clone or download the codebase
cd imu-motion-recognition

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# Execute end-to-end pipeline
python run_complete_pipeline.py
```

This will:
1. Download UCI HAR Dataset
2. Preprocess and normalize data
3. Train all ML models (SVM, XGBoost, Random Forest)
4. Train all DL models (CNN-LSTM, LSTM, CNN)
5. Evaluate and compare models
6. Generate visualizations
7. Test real-time inference
8. Generate comprehensive report

**Execution Time**: ~30-45 minutes (GPU recommended)

## 📁 Project Structure

```
imu-motion-recognition/
├── run_complete_pipeline.py      # Main execution script
├── imu_motion_recognition.py     # Core pipeline (data → training)
├── realtime_inference.py         # Real-time prediction engine
├── analysis_visualization.py     # Visualizations & analysis
├── requirements.txt              # Python dependencies
├── README.md                     # This file
│
├── models/                       # Trained model artifacts
│   ├── cnn_lstm_model.h5        # CNN-LSTM (best accuracy)
│   ├── lstm_model.h5            # LSTM model
│   ├── cnn_model.h5             # CNN model
│   ├── xgb_model.pkl            # XGBoost (fastest)
│   ├── svm_model.pkl            # SVM model
│   └── rf_model.pkl             # Random Forest model
│
├── visualizations/               # Generated plots & reports
│   ├── training_history_accuracy.png
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   ├── class_distribution.png
│   ├── raw_signals.png
│   ├── frequency_analysis.png
│   ├── per_class_metrics.png
│   └── report/
│       └── analysis_report.txt
│
└── UCI_HAR_Dataset/             # Downloaded dataset
    ├── train/
    ├── test/
    └── Inertial\ Signals/
```

## 🏗️ Architecture

### Data Pipeline
```
Raw IMU Data (561 features)
    ↓
Normalization (StandardScaler)
    ↓
Train-Test Split (80-20)
    ↓
ML Models ──→ Feature Input (561 dims)
DL Models ──→ Sequence Input (128 timesteps × features)
```

### Models Comparison

Measured accuracies are reported only for the MATLAB implementation (see the top of this README). The earlier approximate figures listed here were not backed by a reproducible run and have been removed.

### CNN-LSTM (Hybrid) Architecture

```
Input: (None, 128, 1)  # Sequences of 128 samples
    ↓
Conv2D(64, 3) + BatchNorm + MaxPool → Extract spatial features
Conv2D(128, 3) + BatchNorm + MaxPool
    ↓
LSTM(256) + Dropout(0.3) → Capture temporal dependencies
LSTM(128) + Dropout(0.3)
    ↓
Dense(256) → Feature learning
Dense(128) → Classification
Dense(6) → Activity prediction (softmax)
```

## 💻 Core Components

### 1. Data Loading & Preprocessing (`imu_motion_recognition.py`)

```python
from imu_motion_recognition import IMUDataLoader, SignalPreprocessor

# Download and load data
loader = IMUDataLoader()
loader.download_dataset()
X_train, y_train, X_test, y_test = loader.load_data()

# Preprocess
preprocessor = SignalPreprocessor()
X_train_norm, X_test_norm = preprocessor.normalize_signal(X_train, X_test)
```

### 2. Machine Learning Models

```python
from imu_motion_recognition import MLModels

ml = MLModels()
ml.train_models(X_train_norm, y_train)

# Predict
y_pred = ml.predict(X_test_norm, model_name='xgb')
confidence = ml.get_probabilities(X_test_norm, model_name='xgb')
```

### 3. Deep Learning Models

```python
from imu_motion_recognition import DLModels

# Build hybrid CNN-LSTM model
model = DLModels.build_cnn_lstm(input_shape=(128, 1), num_classes=6)

# Or pure LSTM
model = DLModels.build_lstm(input_shape=(128, 1), num_classes=6)

# Or 1D-CNN
model = DLModels.build_cnn(input_shape=(128, 1), num_classes=6)
```

### 4. Real-Time Inference

```python
from realtime_inference import RealTimeIMUPredictor

# Load trained model
predictor = RealTimeIMUPredictor('./models/cnn_lstm_model.h5')

# Stream IMU data
for imu_sample in imu_stream:
    accel_x, accel_y, accel_z = imu_sample[:3]
    gyro_x, gyro_y, gyro_z = imu_sample[3:6]
    
    predictor.add_imu_sample(accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z)
    
    if predictor.is_buffer_ready():
        activity, confidence = predictor.predict()
        print(f"{activity}: {confidence:.2%}")
        predictor.reset_buffer()
```

### 5. Visualization & Analysis

```python
from analysis_visualization import VisualizationEngine

viz = VisualizationEngine('./visualizations')

# Generate plots
viz.plot_training_history(histories, model_names)
viz.plot_confusion_matrices(y_true, predictions, labels)
viz.plot_model_comparison(results_df)
viz.plot_raw_signals(X_data, y_labels, activity_labels)
```

## 📊 Results Summary

After pipeline execution, you'll get:

No measured Python results are included in this repository. For measured results, see **Measured results** in the MATLAB section above.

### Visualizations Generated
1. **training_history_accuracy.png** - Training/validation curves
2. **confusion_matrices.png** - Per-model confusion matrices
3. **model_comparison.png** - Accuracy comparison bar chart
4. **class_distribution.png** - Train/test class balance
5. **raw_signals.png** - Sample IMU signals
6. **frequency_analysis.png** - FFT analysis
7. **per_class_metrics.png** - Per-activity accuracy

## 🔧 Customization

### Change Dataset
```python
# Use your own data
X_train = np.load('your_data.npy')  # Shape: (N, 561)
y_train = np.load('your_labels.npy')  # Shape: (N,)

# Or use WISDM, PAMAP2 datasets
loader = IMUDataLoader('./path/to/dataset')
```

### Adjust Model Parameters

```python
# Hyperparameters for XGBoost
ml.build_xgb(n_estimators=300, max_depth=10, learning_rate=0.05)

# Hyperparameters for SVM
ml.build_svm(kernel='rbf', C=500)

# DL model configuration
model = DLModels.build_cnn_lstm(
    input_shape=(256, 1),  # Longer sequences
    num_classes=6,
    sequence_length=256
)
```

### Real-Time Configuration

```python
predictor = RealTimeIMUPredictor(
    model_path='./models/lstm_model.h5',
    model_type='lstm',
    window_size=256,      # Larger window for more context
    sampling_rate=100     # Higher sampling rate
)

# Enable smoothing
activity, confidence = predictor.predict_smoothed()  # Temporal smoothing
```

## 📈 Performance Optimization

### For Maximum Accuracy
1. Use CNN-LSTM model
2. Increase window size to 256
3. Apply data augmentation
4. Use ensemble methods

### For Fast Inference
1. Use XGBoost (fastest)
2. Deploy on edge devices
3. Use quantized models
4. Reduce input dimensions

### For Memory Efficiency
1. Use LSTM (lower memory)
2. Deploy on mobile
3. Use model compression
4. Implement streaming inference

## 🔍 Troubleshooting

### Out of Memory
```python
# Reduce batch size
batch_size = 16  # Instead of 32

# Use model checkpoint
model.save_weights('checkpoint.h5')
```

### Slow Training
```python
# Use GPU
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))

# Reduce epochs
epochs = 50  # Instead of 100

# Use larger batch size
batch_size = 64
```

### Poor Accuracy
```python
# Check data quality
print(f"Mean: {X_train.mean()}, Std: {X_train.std()}")

# Increase model complexity
model = DLModels.build_cnn_lstm(..., sequence_length=256)

# Add more training data
# Implement data augmentation
```

## 🎯 Use Cases

1. **Fitness Tracking** - Activity monitoring in smartwatches
2. **Healthcare** - Patient movement analysis and fall detection
3. **Sports Analytics** - Performance monitoring
4. **Mobile Apps** - Built-in activity recognition
5. **Research** - Human behavior analysis

## 📚 References

### Papers
- Ordóñez & Roggen (2016) - Deep Convolutional and LSTM RNNs for Multimodal Wearable Activity Recognition
- Anguita et al. (2013) - Human Activity Recognition on Smartphones using a Multiclass Hardware-Friendly SVM

### Dataset
- UCI Machine Learning Repository: Human Activity Recognition Using Smartphones
- https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones

## 📝 Implementation Notes

### Feature Engineering
- 561 features extracted from raw accelerometer and gyroscope data
- Includes: mean, std, max, min, correlation, entropy, energy
- Time-domain and frequency-domain features

### Model Selection Strategy
1. Start with SVM (baseline, fast)
2. Try XGBoost (better accuracy)
3. Deploy LSTM (temporal modeling)
4. Use CNN-LSTM (best performance)

### Production Deployment
```python
# Load best model
import keras
model = keras.models.load_model('./models/cnn_lstm_model.h5')

# Create inference pipeline
predictor = RealTimeIMUPredictor('./models/cnn_lstm_model.h5')

# Integrate with mobile/IoT app
activity, confidence = predictor.predict()
```

## 🤝 Contributing

To extend this project:
1. Add new activity classes
2. Implement attention mechanisms
3. Add transfer learning support
4. Create mobile deployment module
5. Live MATLAB Mobile streaming (batch adapter exists, see `prepareMATLABMobileData.m`)

## 📄 License

MIT License — see [LICENSE](LICENSE).

## ✉️ Contact & Support

For questions or issues:
1. Check troubleshooting section
2. Review code comments
3. Examine example usage in main scripts

---

**Happy Activity Recognition! 🎉**

For the latest updates and more projects, visit:
- GitHub: (Your repository)
- Paper: (If published)
