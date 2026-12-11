#!/usr/bin/env python3
"""
Reproducible offline baseline for motor fault classification.
Classes: Healthy (H_H), Bearing Fault (F_B), Rotor Imbalance (R_U).
Input: Accelerometer 1 (m/s^2) from public dataset CSV files.
Validation: GroupKFold by source recording; windows from one recording never
appear in both train and test folds.

This is an offline Random Forest baseline, NOT an ESP32 deployment or a test
of the proposed adaptive resource manager.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

DATA_DIR = Path(__file__).resolve().parent / "dataset"
WINDOW_SIZE = 4096
N_SPLITS = 6
RANDOM_STATE = 42
CLASS_MAP = {"H_H": "Healthy", "F_B": "Bearing Fault", "R_U": "Rotor Imbalance"}
CLASS_ORDER = ["Healthy", "Bearing Fault", "Rotor Imbalance"]

def features(x, fs=None):
    x = np.asarray(x, dtype=np.float64)
    centered = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x**2)))
    std = float(np.std(x, ddof=0))
    peak_dev = float(np.max(np.abs(centered)))
    peak_to_peak = float(np.ptp(x))
    abs_mean = float(np.mean(np.abs(x)))
    crest_factor = float(np.max(np.abs(centered)) / (np.sqrt(np.mean(centered**2)) + 1e-12))
    skewness = float(skew(centered, bias=False)) if std > 0 else 0.0
    excess_kurtosis = float(kurtosis(centered, fisher=True, bias=False)) if std > 0 else 0.0
    zero_crossings = float(np.mean(np.diff(np.signbit(centered)) != 0))

    # Hann-windowed one-sided spectrum of the mean-centered segment.
    win = np.hanning(len(centered))
    spec = np.abs(np.fft.rfft(centered * win))
    power = spec**2
    total_power = float(np.sum(power)) + 1e-12
    p = power / total_power
    # Normalized spectral descriptors; fs omitted because exact nominal sampling rate
    # must be verified before physical frequency values are claimed.
    bins = np.arange(len(spec), dtype=np.float64)
    dominant_bin = float(np.argmax(spec[1:]) + 1) if len(spec) > 1 else 0.0
    spectral_centroid_bin = float(np.sum(bins * spec) / (np.sum(spec) + 1e-12))
    spectral_bandwidth_bin = float(np.sqrt(np.sum(((bins - spectral_centroid_bin)**2) * spec) / (np.sum(spec) + 1e-12)))
    spectral_entropy = float(-np.sum(p * np.log2(p + 1e-12)) / np.log2(len(p)))
    geometric_mean = float(np.exp(np.mean(np.log(spec + 1e-12))))
    arithmetic_mean = float(np.mean(spec)) + 1e-12
    spectral_flatness = geometric_mean / arithmetic_mean

    return [
        float(np.mean(x)), std, rms, peak_dev, peak_to_peak, abs_mean,
        crest_factor, skewness, excess_kurtosis, zero_crossings,
        dominant_bin, spectral_centroid_bin, spectral_bandwidth_bin,
        spectral_entropy, spectral_flatness
    ]

def read_accel1(path):
    # Dataset header may contain units and punctuation; match the Accelerometer 1 column.
    df = pd.read_csv(path)
    candidates = [c for c in df.columns if "Accelerometer 1" in str(c)]
    if not candidates:
        raise ValueError(f"Could not find Accelerometer 1 column in {path.name}: {list(df.columns)}")
    return pd.to_numeric(df[candidates[0]], errors="coerce").dropna().to_numpy(dtype=np.float64)

def main():
    X, y, groups = [], [], []
    recordings = []
    for code, label in CLASS_MAP.items():
        paths = sorted(DATA_DIR.glob(f"{code}_*_0.csv"))
        # Exclude duplicate copies with suffix _2 if any are present.
        paths = [p for p in paths if not p.stem.endswith("_2")]
        if not paths:
            raise FileNotFoundError(f"No {code} recordings found in {DATA_DIR}")
        for path in paths:
            signal = read_accel1(path)
            n_windows = len(signal) // WINDOW_SIZE
            if n_windows == 0:
                continue
            recordings.append({"file": path.name, "class": label, "samples": int(len(signal)),
                               "windows": int(n_windows)})
            for k in range(n_windows):
                segment = signal[k*WINDOW_SIZE:(k+1)*WINDOW_SIZE]
                X.append(features(segment))
                y.append(label)
                groups.append(path.name)

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    groups = np.asarray(groups)
    model = RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE,
        class_weight="balanced", n_jobs=-1
    )
    cv = GroupKFold(n_splits=N_SPLITS)
    pred = cross_val_predict(model, X, y, groups=groups, cv=cv, n_jobs=1)

    cm = confusion_matrix(y, pred, labels=CLASS_ORDER)
    report = classification_report(y, pred, labels=CLASS_ORDER, output_dict=True, zero_division=0)
    results = {
        "experiment": "Offline Random Forest baseline; not TinyML deployment",
        "class_order": CLASS_ORDER,
        "n_recordings": len(recordings),
        "recordings": recordings,
        "window_size_samples": WINDOW_SIZE,
        "windowing": "non-overlapping; trailing incomplete samples discarded",
        "n_windows": int(len(y)),
        "n_features": int(X.shape[1]),
        "feature_names": [
            "mean", "population_std", "raw_rms", "peak_deviation",
            "peak_to_peak", "mean_absolute_value", "crest_factor",
            "skewness", "excess_kurtosis", "zero_crossing_rate",
            "dominant_frequency_bin", "spectral_centroid_bin",
            "spectral_bandwidth_bin", "normalized_spectral_entropy",
            "spectral_flatness"
        ],
        "classifier": "RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=42)",
        "validation": f"{N_SPLITS}-fold GroupKFold grouped by source recording",
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(precision_score(y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "confusion_matrix_rows_actual_cols_predicted": cm.tolist(),
        "classification_report": report,
        "caveat": "These results apply only to this offline baseline and dataset split; they do not validate the proposed adaptive manager or ESP32 deployment."
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    pd.DataFrame(recordings).to_csv("recordings_used.csv", index=False)
    pd.DataFrame({"actual": y, "predicted": pred, "recording": groups}).to_csv("window_predictions.csv", index=False)
    print(json.dumps({k: results[k] for k in [
        "n_recordings", "n_windows", "n_features", "accuracy",
        "macro_precision", "macro_recall", "macro_f1",
        "confusion_matrix_rows_actual_cols_predicted"
    ]}, indent=2))

if __name__ == "__main__":
    main()
