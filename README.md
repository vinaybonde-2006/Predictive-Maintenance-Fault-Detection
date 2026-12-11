# Predictive-Maintenance-Fault-Detection
Machine Learning-based motor fault detection using vibration data and Random Forest.

## Project Overview
This project presents an offline vibration-based machine fault classification system using Machine Learning. It analyses motor vibration signals and classifies operating conditions into three categories: Healthy, Bearing Fault, and Rotor Imbalance.

The system uses statistical feature extraction and a Random Forest classifier to identify motor conditions.

## Objectives
- Analyse vibration signals from electric motors.
- Extract meaningful statistical features.
- Classify motor conditions using Machine Learning.
- Evaluate model performance using cross-validation.
- Explore the future possibility of deploying the system on an ESP32 microcontroller.

## Dataset
**University of Ottawa Electric Motor Dataset – Vibration and Acoustic Faults under Constant and Variable Speed Conditions (UOEMD-VAFCVS).**

- Signal source: Accelerometer 1
- Source recordings: 24
- Total segments: 2,448
- Window size: 4,096 samples
- Sampling frequency: 42 kHz

## Methodology

1. Vibration data acquisition from the public dataset.
2. Signal preprocessing and segmentation into non-overlapping windows.
3. Extraction of four statistical features.
4. Classification using a Random Forest model.
5. Evaluation using six-fold GroupKFold cross-validation, grouped by source recording.

### Features Used

|       Feature      |                  Purpose                 |
|--------------------|------------------------------------------|
|         Mean       | Average vibration value                  |
| Standard Deviation | Measures signal variation                |
|          RMS       | Represents effective vibration magnitude |
| Peak Deviation     | Measures maximum deviation from the mean |

FFT was also used for separate frequency-domain analysis but was not used as an input to the classifier.

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Number of estimators: 300
- Random state: 42
- Validation: 6-fold GroupKFold
- Grouping: Source recording

## Results

The final paper reports the following pooled out-of-fold classification results:

| Evaluation Metric | Result |
|-------------------|--------|
| Accuracy          | 65.32% |
| Macro Precision   | 64.47% |
| Macro Recall      | 65.32% |
| Macro F1-score    | 64.75% |

The model performed better at identifying Healthy motor conditions, while Bearing Fault and Rotor Imbalance were more frequently confused.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Random Forest
- Signal Processing
- FFT Analysis

## Repository Structure

```text
Predictive-Maintenance-Fault-Detection/
│
├── run_classification.py
├── README.md
├── dataset/
│   └── Dataset CSV files
│
├── results.json
├── recordings_used.csv
└── window_predictions.csv
```

The result files are generated when the Python script is executed.

## Future Scope

- Implementation on ESP32 microcontroller.
- Real-time vibration monitoring.
- Embedded Machine Learning deployment.
- Adaptive resource management.
- Optimization of memory usage and inference time.

**Note:** The current work focuses on offline classification using Python. ESP32 deployment and adaptive resource management are proposed future developments and have not yet been experimentally implemented or tested.
