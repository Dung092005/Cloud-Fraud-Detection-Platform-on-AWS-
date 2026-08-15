#!/usr/bin/env python3
"""LightGBM CPU benchmark on Kaggle Credit Card Fraud Detection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parent / "creditcard.csv"
RESULT_PATH = Path(__file__).resolve().parent / "benchmark_result.json"


def to_python(value):
    """Convert NumPy / pandas scalars to JSON-serializable Python types."""
    if value is None:
        return None
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    return value


def main() -> None:
    print("=" * 72)
    print("LightGBM CPU Benchmark — Credit Card Fraud Detection")
    print("=" * 72)

    load_start = time.perf_counter()
    df = pd.read_csv(DATA_PATH)
    data_load_time_seconds = time.perf_counter() - load_start

    dataset_rows, dataset_columns = df.shape
    print(f"Loaded {DATA_PATH}")
    print(f"  rows={dataset_rows}, columns={dataset_columns}")
    print(f"  data_load_time_seconds={data_load_time_seconds:.4f}")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    class_counts = y.value_counts().sort_index()
    print(f"  class_counts={class_counts.to_dict()} (0=normal, 1=fraud)")

    # Hold out a stratified test set. Fraud is ~0.17%, so stratify keeps
    # the rare positive class in both splits.
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    # A separate validation split is kept from TRAIN only (not the test set)
    # so it can be used for monitoring / early stopping without leakage.
    # LightGBM 4.7 sklearn early-stopping stopped after 2 trees on this node
    # and produced a useless model (AUC ~0.10), so we train a fixed number
    # of trees on CPU instead of using early stopping.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        stratify=y_train_full,
        random_state=42,
    )
    _ = X_val, y_val  # reserved; not used for early stopping on this runtime

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    # scale_pos_weight = n_neg / n_pos is LightGBM's recommended imbalance
    # handling for binary classification. We do NOT resample (no SMOTE) so
    # the original transaction distribution is preserved for the lab.
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"  train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
    print(f"  train fraud={n_pos}, normal={n_neg}, scale_pos_weight={scale_pos_weight:.4f}")

    model = lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        device="cpu",
        verbosity=-1,
        scale_pos_weight=scale_pos_weight,
    )

    train_start = time.perf_counter()
    model.fit(X_train, y_train)
    training_time_seconds = time.perf_counter() - train_start

    booster = getattr(model, "booster_", None)
    best_iteration = None
    if booster is not None:
        best_iteration = booster.current_iteration()
    if not best_iteration:
        best_iteration = int(getattr(model, "n_estimators_", model.n_estimators))

    print(f"  training_time_seconds={training_time_seconds:.4f}")
    print(f"  best_iteration={best_iteration}")

    y_true = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.asarray(y_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    # Accuracy is reported for completeness but is a weak signal here:
    # predicting all-normal would already exceed ~99.8% accuracy.
    auc_roc = roc_auc_score(y_true, y_proba)
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

    print(f"  mean_proba_fraud={float(y_proba[y_true == 1].mean()):.6f}")
    print(f"  mean_proba_normal={float(y_proba[y_true == 0].mean()):.6f}")

    # --- Inference benchmark ---
    one_row = X_test.iloc[[0]]
    batch_n = min(1000, len(X_test))
    batch = X_test.iloc[:batch_n]

    # Warm up: compile/load trees into CPU cache before timing.
    for _ in range(10):
        model.predict(one_row)
        model.predict_proba(one_row)
    _ = model.predict(batch)

    latency_start = time.perf_counter()
    _ = model.predict(one_row)
    inference_latency_1_row_ms = (time.perf_counter() - latency_start) * 1000.0

    throughput_start = time.perf_counter()
    _ = model.predict(batch)
    throughput_elapsed = time.perf_counter() - throughput_start
    inference_throughput_1000_rows_per_second = (
        batch_n / throughput_elapsed if throughput_elapsed > 0 else 0.0
    )

    result = {
        "dataset_rows": to_python(dataset_rows),
        "dataset_columns": to_python(dataset_columns),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "data_load_time_seconds": float(data_load_time_seconds),
        "training_time_seconds": float(training_time_seconds),
        "best_iteration": to_python(best_iteration),
        "auc_roc": float(auc_roc),
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "inference_latency_1_row_ms": float(inference_latency_1_row_ms),
        "inference_throughput_1000_rows_per_second": float(
            inference_throughput_1000_rows_per_second
        ),
        "model": {
            "type": "LGBMClassifier",
            "device": "cpu",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "scale_pos_weight": float(scale_pos_weight),
            "early_stopping_rounds": None,
            "random_state": 42,
        },
    }

    with RESULT_PATH.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")

    print("-" * 72)
    print("RESULTS")
    print("-" * 72)
    print(f"dataset_rows                              : {result['dataset_rows']}")
    print(f"dataset_columns                           : {result['dataset_columns']}")
    print(f"train_samples                             : {result['train_samples']}")
    print(f"test_samples                              : {result['test_samples']}")
    print(f"data_load_time_seconds                    : {result['data_load_time_seconds']:.4f}")
    print(f"training_time_seconds                     : {result['training_time_seconds']:.4f}")
    print(f"best_iteration                            : {result['best_iteration']}")
    print(f"auc_roc                                   : {result['auc_roc']:.6f}")
    print(f"accuracy                                  : {result['accuracy']:.6f}")
    print(f"f1_score                                  : {result['f1_score']:.6f}")
    print(f"precision                                 : {result['precision']:.6f}")
    print(f"recall                                    : {result['recall']:.6f}")
    print(f"inference_latency_1_row_ms                : {result['inference_latency_1_row_ms']:.4f}")
    print(
        "inference_throughput_1000_rows_per_second : "
        f"{result['inference_throughput_1000_rows_per_second']:.2f}"
    )
    print("-" * 72)
    print(f"Wrote {RESULT_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
