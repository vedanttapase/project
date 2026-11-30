"""
UCF-Crime Surveillance Dataset Ingestion & Evaluation Suite for SURAKSHA NETRA.

Ingests C:\\DATASETS\\UCF-CRIME\\NTU_V_CSet.npz using memory-mapped streaming.
Extracts temporally pooled surveillance feature representations.
Trains and compares:
1. XGBoost Classifier (XGBClassifier)
2. Scikit-learn Baseline Classifier (GradientBoostingClassifier)

Evaluates on the held-out test split (5932 samples) and reports:
- Genuine Accuracy
- Macro / Binary Precision, Recall, F1
- Confusion Matrix
- False Positive Rate (FPR) and False Negative Rate (FNR)
- Latency benchmarks
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("suraksha.evaluate_risk_models")

UCF_DATASET_PATH = Path(r"C:\DATASETS\UCF-CRIME\NTU_V_CSet.npz")
OUTPUT_DIR = Path(__file__).resolve().parent / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSON_PATH = OUTPUT_DIR / "ucf_crime_evaluation_results.json"
MODEL_SAVE_PATH = OUTPUT_DIR / "risk_model_xgboost_ucf.joblib"


def load_and_pool_features(
    mmap_array: np.ndarray,
    chunk_size: int = 500,
    desc: str = "dataset",
) -> np.ndarray:
    """Stream memory-mapped 3D array (N, T, D) in chunks and compute [mean, max] temporal pooling."""
    n_samples, n_timesteps, n_features = mmap_array.shape
    out_dim = n_features * 2
    pooled = np.zeros((n_samples, out_dim), dtype=np.float32)

    logger.info(f"Extracting temporal pooled features for {desc} ({n_samples} samples, {n_timesteps} frames, {n_features} dims)...")
    t0 = time.time()
    for start_idx in range(0, n_samples, chunk_size):
        end_idx = min(start_idx + chunk_size, n_samples)
        chunk = np.array(mmap_array[start_idx:end_idx], dtype=np.float32)
        mean_feat = chunk.mean(axis=1)
        max_feat = chunk.max(axis=1)
        pooled[start_idx:end_idx] = np.hstack([mean_feat, max_feat])

    elapsed = time.time() - t0
    logger.info(f"Completed {desc} extraction in {elapsed:.2f}s ({n_samples / elapsed:.1f} samples/sec). Shape: {pooled.shape}")
    return pooled


def evaluate_model(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Train and comprehensively evaluate a classifier."""
    logger.info(f"\n==================== Training {name} ====================")
    t_train_start = time.perf_counter()
    model.fit(X_train, y_train)
    train_duration = time.perf_counter() - t_train_start
    logger.info(f"Trained {name} in {train_duration:.2f}s")

    t_infer_start = time.perf_counter()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    infer_duration = time.perf_counter() - t_infer_start
    latency_per_sample_ms = (infer_duration / len(X_test)) * 1000.0

    acc = float(accuracy_score(y_test, y_pred))
    prec_binary = float(precision_score(y_test, y_pred, zero_division=0))
    rec_binary = float(recall_score(y_test, y_pred, zero_division=0))
    f1_bin = float(f1_score(y_test, y_pred, zero_division=0))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_mac = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    logger.info(f"[{name}] Results on held-out test split ({len(y_test)} samples):")
    logger.info(f"  Accuracy:         {acc:.4f} ({acc*100:.2f}%)")
    logger.info(f"  Precision (Anom): {prec_binary:.4f}")
    logger.info(f"  Recall (Anom):    {rec_binary:.4f}")
    logger.info(f"  F1 (Binary):      {f1_bin:.4f}")
    logger.info(f"  F1 (Macro):       {f1_mac:.4f}")
    logger.info(f"  False Positive %: {fpr*100:.2f}% (FP={fp}, TN={tn})")
    logger.info(f"  False Negative %: {fnr*100:.2f}% (FN={fn}, TP={tp})")
    logger.info(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    logger.info(f"  Inference Latency: {latency_per_sample_ms:.3f} ms/sample")

    report = classification_report(y_test, y_pred, target_names=["Normal", "Anomaly/Crime"], output_dict=True)

    return {
        "model_name": name,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_time_seconds": round(train_duration, 3),
        "inference_latency_ms_per_sample": round(latency_per_sample_ms, 4),
        "accuracy": round(acc, 4),
        "precision_binary": round(prec_binary, 4),
        "recall_binary": round(rec_binary, 4),
        "f1_binary": round(f1_bin, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_mac, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "classification_report": report,
    }


def main():
    if not UCF_DATASET_PATH.exists():
        raise FileNotFoundError(f"UCF-Crime dataset not found at {UCF_DATASET_PATH}")

    logger.info(f"Opening {UCF_DATASET_PATH} via mmap...")
    data = np.load(UCF_DATASET_PATH, mmap_mode="r")

    x_train_mmap = data["x_train"]
    y_train_mmap = data["y_train"]
    x_test_mmap = data["x_test"]
    y_test_mmap = data["y_test"]

    # Extract binary labels (Class 0: Normal, Class 1: Anomaly/Crime)
    y_train = np.argmax(np.array(y_train_mmap[:, :2]), axis=1).astype(int)
    y_test = np.argmax(np.array(y_test_mmap[:, :2]), axis=1).astype(int)

    logger.info(f"Dataset split balance:")
    logger.info(f"  Train: {len(y_train)} total -> Normal: {int(np.sum(y_train == 0))}, Anomaly: {int(np.sum(y_train == 1))}")
    logger.info(f"  Test:  {len(y_test)} total -> Normal: {int(np.sum(y_test == 0))}, Anomaly: {int(np.sum(y_test == 1))}")

    # Extract temporal pooling features
    X_train = load_and_pool_features(x_train_mmap, chunk_size=500, desc="Train Split")
    X_test = load_and_pool_features(x_test_mmap, chunk_size=500, desc="Test Split")

    # 1. XGBoost Classifier
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb_metrics = evaluate_model("XGBoost (XGBClassifier)", xgb_clf, X_train, y_train, X_test, y_test)

    # 2. Gradient Boosting Baseline
    gb_clf = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
    )
    gb_metrics = evaluate_model("GradientBoosting Baseline", gb_clf, X_train, y_train, X_test, y_test)

    # Save comparison report
    final_report = {
        "dataset": "UCF-Crime (NTU_V_CSet.npz)",
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": "AMD Ryzen 5 7600X, 16 GB RAM",
        "xgboost": xgb_metrics,
        "gradient_boosting_baseline": gb_metrics,
        "comparison_summary": {
            "winner": "XGBoost" if xgb_metrics["f1_binary"] >= gb_metrics["f1_binary"] else "GradientBoosting",
            "xgboost_f1": xgb_metrics["f1_binary"],
            "baseline_f1": gb_metrics["f1_binary"],
            "xgboost_fpr": xgb_metrics["false_positive_rate"],
            "baseline_fpr": gb_metrics["false_positive_rate"],
            "xgboost_latency_ms": xgb_metrics["inference_latency_ms_per_sample"],
            "baseline_latency_ms": gb_metrics["inference_latency_ms_per_sample"],
        },
    }

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)
    logger.info(f"\nSaved evaluation metrics to {RESULTS_JSON_PATH}")

    # Save trained XGBoost model
    joblib.dump({
        "model": xgb_clf,
        "model_type": "xgboost",
        "dataset": "UCF-Crime",
        "classes": ["Normal", "Anomaly"],
        "is_trained": True,
        "metrics": xgb_metrics,
    }, MODEL_SAVE_PATH)
    logger.info(f"Saved trained XGBoost model artifact to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
