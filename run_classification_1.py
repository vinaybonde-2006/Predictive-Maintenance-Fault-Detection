#!/usr/bin/env python3
"""Offline vibration-based motor fault classification.

This script follows the methodology reported in the final paper:
- Dataset: University of Ottawa Electric Motor Dataset (UOEMD-VAFCVS)
- Signal: Accelerometer 1
- Classes: Healthy (H_H), Bearing Fault (F_B), Rotor Imbalance (R_U)
- Window size: 4,096 samples; non-overlapping windows
- Classifier inputs: Mean, Standard Deviation, RMS, Peak Deviation
- Classifier: Random Forest with 300 trees and random_state=42
- Validation: 6-fold GroupKFold grouped by source recording

FFT is not used as a classifier input in this experiment. ESP32 deployment
and adaptive resource management are proposed future work, not implemented
or tested by this offline script.

Expected input layout:
    project_folder/
        run_classification.py
        dataset/
            H_H_*_0.csv
            F_B_*_0.csv
            R_U_*_0.csv

The CSV files must contain a column whose name includes "Accelerometer 1".
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

DATA_DIR = Path(__file__).resolve().parent / "dataset"
WINDOW_SIZE = 4096
N_SPLITS = 6
RANDOM_STATE = 42
CLASS_MAP = {
    "H_H": "Healthy",
    "F_B": "Bearing Fault",
    "R_U": "Rotor Imbalance",
}
CLASS_ORDER = ["Healthy", "Bearing Fault", "Rotor Imbalance"]
FEATURE_NAMES = ["mean", "standard_deviation", "rms", "peak_deviation"]


def extract_features(segment):
    """Extract the four statistical features used by the final paper."""
    x = np.asarray(segment, dtype=np.float64)
    mean_value = float(np.mean(x))
    standard_deviation = float(np.std(x, ddof=0))
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak_deviation = float(np.max(np.abs(x - mean_value)))
    return [mean_value, standard_deviation, rms, peak_deviation]


def read_accelerometer_1(csv_path):
    """Read the Accelerometer 1 signal from a dataset CSV file."""
    dataframe = pd.read_csv(csv_path)
    matching_columns = [
        column for column in dataframe.columns
        if "Accelerometer 1" in str(column)
    ]
    if not matching_columns:
        raise ValueError(
            f'Could not find an "Accelerometer 1" column in {csv_path.name}. '
            f"Available columns: {list(dataframe.columns)}"
        )
    signal = pd.to_numeric(dataframe[matching_columns[0]], errors="coerce")
    return signal.dropna().to_numpy(dtype=np.float64)


def main():
    if not DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_DIR}. Create a 'dataset' folder "
            "next to this script and place the dataset CSV files inside it."
        )

    features, labels, recording_groups = [], [], []
    recordings_summary = []

    for class_code, class_label in CLASS_MAP.items():
        csv_files = sorted(DATA_DIR.glob(f"{class_code}_*_0.csv"))
        # Avoid duplicate copies carrying the suffix _2.
        csv_files = [path for path in csv_files if not path.stem.endswith("_2")]
        if not csv_files:
            raise FileNotFoundError(
                f"No recordings found for {class_label} ({class_code}) in {DATA_DIR}"
            )

        for csv_path in csv_files:
            signal = read_accelerometer_1(csv_path)
            number_of_windows = len(signal) // WINDOW_SIZE
            if number_of_windows == 0:
                print(f"Skipping {csv_path.name}: fewer than {WINDOW_SIZE} samples")
                continue

            recordings_summary.append({
                "file": csv_path.name,
                "class": class_label,
                "samples": int(len(signal)),
                "windows": int(number_of_windows),
            })

            for window_index in range(number_of_windows):
                start = window_index * WINDOW_SIZE
                segment = signal[start:start + WINDOW_SIZE]
                features.append(extract_features(segment))
                labels.append(class_label)
                recording_groups.append(csv_path.name)

    if not features:
        raise RuntimeError("No complete vibration windows were extracted.")

    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    groups = np.asarray(recording_groups)

    unique_recordings = np.unique(groups)
    if len(unique_recordings) < N_SPLITS:
        raise ValueError(
            f"6-fold GroupKFold requires at least {N_SPLITS} source recordings; "
            f"found {len(unique_recordings)}."
        )

    # The paper reports equal class weighting. The dataset contains equal
    # numbers of windows per class; no extra class reweighting is applied.
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    cross_validator = GroupKFold(n_splits=N_SPLITS)
    predictions = cross_val_predict(
        model, X, y, groups=groups, cv=cross_validator, n_jobs=1
    )

    matrix = confusion_matrix(y, predictions, labels=CLASS_ORDER)
    report = classification_report(
        y, predictions, labels=CLASS_ORDER,
        output_dict=True, zero_division=0
    )

    results = {
        "experiment": "Offline vibration-based Random Forest classification",
        "dataset": "UOEMD-VAFCVS (University of Ottawa Electric Motor Dataset)",
        "signal_channel": "Accelerometer 1",
        "class_order": CLASS_ORDER,
        "n_recordings": len(recordings_summary),
        "recordings": recordings_summary,
        "window_size_samples": WINDOW_SIZE,
        "windowing": "Non-overlapping; trailing incomplete samples discarded",
        "n_windows": int(len(y)),
        "n_features": int(X.shape[1]),
        "feature_names": FEATURE_NAMES,
        "classifier": "RandomForestClassifier(n_estimators=300, random_state=42)",
        "validation": "6-fold GroupKFold grouped by source recording",
        "accuracy": float(accuracy_score(y, predictions)),
        "macro_precision": float(precision_score(
            y, predictions, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y, predictions, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y, predictions, average="macro", zero_division=0
        )),
        "confusion_matrix_rows_actual_cols_predicted": matrix.tolist(),
        "classification_report": report,
        "notes": [
            "FFT was analysed separately and was not used as a classifier input.",
            "ESP32 deployment and adaptive resource management are future work.",
            "This script calculates metrics from the CSV files supplied locally.",
        ],
    }

    output_dir = Path(__file__).resolve().parent
    (output_dir / "results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(recordings_summary).to_csv(
        output_dir / "recordings_used.csv", index=False
    )
    pd.DataFrame({
        "actual": y,
        "predicted": predictions,
        "recording": groups,
    }).to_csv(output_dir / "window_predictions.csv", index=False)

    print(json.dumps({
        key: results[key]
        for key in [
            "n_recordings", "n_windows", "n_features", "feature_names",
            "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "confusion_matrix_rows_actual_cols_predicted",
        ]
    }, indent=2))
    print(f"\nSaved results to: {output_dir}")


if __name__ == "__main__":
    main()
