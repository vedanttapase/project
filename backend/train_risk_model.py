"""Training Pipeline for SURAKSHA NETRA Risk Classification Model.

Generates realistic labeled surveillance risk scenarios covering:
- LOW: Routine pedestrian activity, stationary standing, low velocity
- MEDIUM: Suspicious loitering, sudden running, anomalous trajectory
- HIGH: Physical altercation, sudden fall / medical collapse, rapid crowd rush
- CRITICAL: Severe violence, multi-person brawl, stampede / mass panic

Persists model to `backend/models/risk_model.joblib` with metadata in
`backend/models/risk_model_metadata.json`. Uses XGBoost if installed,
falling back cleanly to Scikit-learn's GradientBoostingClassifier.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import joblib

from risk_engine import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_PATH,
    FEATURE_NAMES,
    HAS_XGBOOST,
    RISK_LEVELS,
    xgb,
    GradientBoostingClassifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("suraksha.train_risk_model")


def generate_synthetic_dataset(
    n_samples_per_class: int = 350,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate calibrated synthetic surveillance feature vectors and class labels."""
    rng = np.random.default_rng(random_seed)

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    # Class 0: LOW (routine walking, standing, sitting, idle)
    for i in range(n_samples_per_class):
        if i == 0:
            feat = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        elif i == 1:
            feat = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        elif i == 2:
            feat = [0.02, 0.04, 0.0, 0.05, 1.2, 0.4, 1.0, 1.5, 0.0]
        else:
            feat = [
                rng.uniform(0.0, 0.15),            # violence_probability
                rng.uniform(0.0, 0.20),            # abnormal_activity_score
                0.0,                               # fall_detected
                rng.uniform(0.0, 0.25),            # pose_distortion_score
                rng.uniform(0.0, 6.0),             # movement_velocity_max
                rng.uniform(0.0, 3.5),             # movement_acceleration_max
                rng.integers(0, 4),                # person_count (0 to 3)
                rng.uniform(0.0, 25.0),            # event_duration_seconds
                rng.integers(0, 2),                # tracking_interaction_count
            ]
        X_list.append(feat)
        y_list.append(0)

    # Class 1: MEDIUM (loitering, fast walking, anomalous path, moderate crowd)
    for _ in range(n_samples_per_class):
        feat = [
            rng.uniform(0.12, 0.45),           # violence_probability
            rng.uniform(0.28, 0.60),           # abnormal_activity_score
            0.0,                               # fall_detected
            rng.uniform(0.10, 0.45),           # pose_distortion_score
            rng.uniform(1.0, 15.0),            # movement_velocity_max
            rng.uniform(0.5, 9.0),             # movement_acceleration_max
            rng.integers(1, 5),                # person_count
            rng.uniform(20.0, 180.0),          # event_duration_seconds
            rng.integers(0, 3),                # tracking_interaction_count
        ]
        X_list.append(feat)
        y_list.append(1)

    # Class 2: HIGH (physical altercation, fall, sudden panic, high aggression)
    for _ in range(n_samples_per_class):
        scenario = rng.choice(["violence", "fall", "rush"])
        if scenario == "violence":
            feat = [
                rng.uniform(0.55, 0.80),       # violence_probability
                rng.uniform(0.50, 0.78),       # abnormal_activity_score
                0.0,                           # fall_detected
                rng.uniform(0.25, 0.65),       # pose_distortion_score
                rng.uniform(3.0, 18.0),        # movement_velocity_max
                rng.uniform(2.0, 14.0),        # movement_acceleration_max
                rng.integers(2, 5),            # person_count
                rng.uniform(3.0, 60.0),        # event_duration_seconds
                rng.integers(2, 5),            # tracking_interaction_count
            ]
        elif scenario == "fall":
            feat = [
                rng.uniform(0.05, 0.35),       # violence_probability
                rng.uniform(0.40, 0.80),       # abnormal_activity_score
                1.0,                           # fall_detected
                rng.uniform(0.65, 0.95),       # pose_distortion_score
                rng.uniform(0.0, 12.0),        # movement_velocity_max (collapse can be static)
                rng.uniform(0.0, 15.0),        # movement_acceleration_max
                rng.integers(1, 3),            # person_count
                rng.uniform(5.0, 90.0),        # event_duration_seconds
                rng.integers(0, 2),            # tracking_interaction_count
            ]
        else: # rush
            feat = [
                rng.uniform(0.35, 0.65),       # violence_probability
                rng.uniform(0.65, 0.90),       # abnormal_activity_score
                0.0,                           # fall_detected
                rng.uniform(0.20, 0.60),       # pose_distortion_score
                rng.uniform(14.0, 28.0),       # movement_velocity_max
                rng.uniform(10.0, 22.0),       # movement_acceleration_max
                rng.integers(3, 8),            # person_count
                rng.uniform(3.0, 45.0),        # event_duration_seconds
                rng.integers(2, 7),            # tracking_interaction_count
            ]
        X_list.append(feat)
        y_list.append(2)

    # Class 3: CRITICAL (severe weapon violence, mass altercation, stampede)
    for _ in range(n_samples_per_class):
        feat = [
            rng.uniform(0.85, 1.0),            # violence_probability
            rng.uniform(0.80, 1.0),            # abnormal_activity_score
            float(rng.choice([0, 1], p=[0.75, 0.25])), # fall_detected
            rng.uniform(0.60, 1.0),            # pose_distortion_score
            rng.uniform(8.0, 35.0),            # movement_velocity_max
            rng.uniform(8.0, 32.0),            # movement_acceleration_max
            rng.integers(2, 12),               # person_count
            rng.uniform(10.0, 240.0),          # event_duration_seconds
            rng.integers(4, 15),               # tracking_interaction_count
        ]
        X_list.append(feat)
        y_list.append(3)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int64)

    # Feature dropout / partial observation augmentation:
    # 20% of samples have some auxiliary features (e.g. abnormal_activity, velocity, duration) masked to zero
    mask_indices = rng.choice(len(X), size=int(len(X) * 0.25), replace=False)
    for idx in mask_indices:
        # Never mask the primary ground-truth defining feature for that class
        cls_idx = y[idx]
        if cls_idx in (2, 3):
            # Mask auxiliary kinematics or abnormal score randomly
            cols_to_mask = rng.choice([1, 4, 5, 7], size=rng.integers(1, 3), replace=False)
            X[idx, cols_to_mask] = 0.0

    # Shuffle dataset
    indices = rng.permutation(len(X))
    return X[indices], y[indices]


def train(
    save_path: Path = DEFAULT_MODEL_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
    test_size: float = 0.2,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """Train risk classifier, evaluate performance, and persist model weights and metadata."""
    logger.info("Generating synthetic risk classification training dataset...")
    X, y = generate_synthetic_dataset(n_samples_per_class=350, random_seed=random_seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=y
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)

    if HAS_XGBOOST:
        logger.info("Training XGBoost Classifier...")
        model = xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="multi:softprob",
            num_class=4,
            random_state=random_seed,
            eval_metric="mlogloss",
        )
        model_type = "xgboost"
    else:
        logger.info("XGBoost not available; training scikit-learn GradientBoostingClassifier...")
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.85,
            random_state=random_seed,
        )
        model_type = "gradient_boosting"

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, target_names=RISK_LEVELS, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()

    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    per_class_metrics = {}
    for i, cls_name in enumerate(RISK_LEVELS):
        per_class_metrics[cls_name] = {
            "precision": round(float(report[cls_name]["precision"]), 4),
            "recall": round(float(report[cls_name]["recall"]), 4),
            "f1_score": round(float(report[cls_name]["f1-score"]), 4),
            "support": int(report[cls_name]["support"]),
        }

    logger.info("Model Training Complete. Test Accuracy (Synthetic Benchmark): %.4f", accuracy)
    logger.info("Precision (macro): %.4f | Recall (macro): %.4f | F1 (macro): %.4f",
                precision_macro, recall_macro, f1_macro)
    for cls_name in RISK_LEVELS:
        logger.info("Class %s - Precision: %.3f, Recall: %.3f, F1: %.3f",
                    cls_name,
                    per_class_metrics[cls_name]["precision"],
                    per_class_metrics[cls_name]["recall"],
                    per_class_metrics[cls_name]["f1_score"])

    # Persist JSON metadata with evaluation scores and transparent baseline markings
    metadata = {
        "model_status": "experimental/baseline",
        "model_tier": "experimental/baseline",
        "dataset_type": "synthetic",
        "synthetic_baseline": True,
        "transparency_notice": (
            "Model was trained and evaluated on calibrated synthetic surveillance scenarios. "
            "Evaluation metrics reflect synthetic hold-out validation and must not be claimed "
            "as 100% real-world accuracy. Real-world operational deployment requires domain "
            "adaptation and continuous human-in-the-loop verification."
        ),
        "is_trained": True,
        "model_type": model_type,
        "classes": RISK_LEVELS,
        "features": FEATURE_NAMES,
        "accuracy": accuracy,
        "synthetic_test_accuracy": accuracy,
        "precision_macro": round(precision_macro, 4),
        "recall_macro": round(recall_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "confusion_matrix": conf_matrix,
        "evaluation_metrics": {
            "accuracy": accuracy,
            "precision_macro": round(precision_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "confusion_matrix": conf_matrix,
            "per_class": per_class_metrics,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "classification_report": report,
    }

    # Persist model
    payload = {
        "model": model,
        "classes": RISK_LEVELS,
        "model_type": model_type,
        "is_trained": True,
        "model_status": "experimental/baseline",
        "synthetic_baseline": True,
        "features": FEATURE_NAMES,
        "metadata": metadata,
    }
    joblib.dump(payload, save_path)
    logger.info("Model saved to %s", save_path)

    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Metadata saved to %s", metadata_path)

    return metadata


if __name__ == "__main__":
    train()
