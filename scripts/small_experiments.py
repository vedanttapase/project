import os
import sys
import zipfile
import time
import numpy as np
import psutil

# Add backend and CV paths
ROOT = os.path.abspath(r"C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra\backend")
sys.path.insert(0, os.path.join(ROOT, "suraksha_netra_cv"))
sys.path.insert(0, ROOT)

import cv2
from suraksha_netra_cv.videomae import ActionRecognizer

def run_small_videomae_experiment():
    print("\n=== EXPERIMENT 1: VIDEOMAE / TEMPORAL ACTION INFERENCE EXPERIMENT ===")
    archive_path = r"C:\Users\Vedant Tapase\Downloads\archive.zip"
    
    # Extract 16 frames from a real fighting/abuse video in the archive
    print(f"Reading 16 real sample frames from: {archive_path} (Test/Fighting/)...")
    frames = []
    with zipfile.ZipFile(archive_path, "r") as z:
        # Find 16 consecutive frames of a fighting video
        fighting_frames = [n for n in z.namelist() if n.startswith("Test/Fighting/Fighting001_x264") and n.endswith(".png")]
        fighting_frames = sorted(fighting_frames)[:16]
        if not fighting_frames:
            # Fallback to any 16 fighting frames
            fighting_frames = [n for n in z.namelist() if "Fighting" in n and n.endswith(".png")][:16]
            
        print(f"Loaded frame sequence: {len(fighting_frames)} frames")
        for fname in fighting_frames:
            data = z.read(fname)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                frames.append(img)
                
    print(f"Successfully decoded {len(frames)} frames. Frame shape: {frames[0].shape}")
    
    # Initialize ActionRecognizer (CPU optimized)
    recognizer = ActionRecognizer(device="cpu", use_deep_learning=True)
    print(f"ActionRecognizer initialized. is_dl_loaded: {recognizer.is_dl_loaded}")
    
    # Benchmark inference
    t0 = time.time()
    mem_before = psutil.virtual_memory().used / (1024*1024)
    result = recognizer.predict(frames)
    t1 = time.time()
    mem_after = psutil.virtual_memory().used / (1024*1024)
    
    duration_ms = (t1 - t0) * 1000
    print(f"\nInference Result:")
    print(f"  Method: {result.method}")
    print(f"  Action Label: {result.action_label}")
    print(f"  Violence Probability: {result.violence_probability:.4f}")
    print(f"  Confidence: {result.confidence:.4f}")
    print(f"  Is Violence: {result.is_violence}")
    print(f"  Inference Latency: {duration_ms:.2f} ms")
    print(f"  RAM Delta: {mem_after - mem_before:.2f} MB")
    return result

def run_small_training_experiment():
    print("\n=== EXPERIMENT 2: NTU RGB+D ACTION FEATURE TRAINING EXPERIMENT ===")
    print("NOTE: This trains an XGBoost classifier on NTU RGB+D 120-action kinematic features.")
    print("CRITICAL: NTU action classes (e.g. punching, walking) are NOT UCF-Crime surveillance anomalies.")
    print("This experiment demonstrates feature learning; it is NOT certified 100% production crime detection.")
    from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
    import xgboost as xgb
    from sklearn.ensemble import GradientBoostingClassifier
    
    npz_path = r"C:\DATASETS\UCF-CRIME\NTU_V_CSet.npz"
    print(f"Loading feature slice from: {npz_path}...")
    data = np.load(npz_path)
    
    # Subsample 1,000 samples for training and 500 for testing to run fast on CPU
    x_train_raw = data['x_train'][:1000] # shape (1000, 269, 150)
    y_train_raw = data['y_train'][:1000] # one-hot (1000, 120)
    x_test_raw = data['x_test'][:500]
    y_test_raw = data['y_test'][:500]
    
    # Mean-pool temporal dimension to extract 150-D feature vectors
    X_tr = np.mean(x_train_raw, axis=1) # (1000, 150)
    X_te = np.mean(x_test_raw, axis=1)  # (500, 150)
    
    # Binary classification experiment: Physical Altercation (Classes 49-56 in NTU) vs Other Routine Actions
    y_tr_labels = np.argmax(y_train_raw, axis=1)
    y_te_labels = np.argmax(y_test_raw, axis=1)
    
    # 1 if physical altercation (punching, kicking, pushing, etc.), 0 otherwise
    altercation_classes = {49, 50, 51, 52, 53, 54, 55, 56}
    y_tr = np.array([1 if c in altercation_classes else 0 for c in y_tr_labels], dtype=int)
    y_te = np.array([1 if c in altercation_classes else 0 for c in y_te_labels], dtype=int)
    
    print(f"Training set: X={X_tr.shape}, altercation/routine distribution: {np.bincount(y_tr)}")
    print(f"Testing set:  X={X_te.shape}, altercation/routine distribution: {np.bincount(y_te)}")
    
    # Train genuine XGBoost
    print("\nTraining XGBoost Classifier (CPU)...")
    clf = xgb.XGBClassifier(n_estimators=50, max_depth=4, learning_rate=0.1, n_jobs=4, eval_metric="logloss")
    
    t0 = time.time()
    clf.fit(X_tr, y_tr)
    t1 = time.time()
    fit_time = t1 - t0
    print(f"XGBoost fit completed in {fit_time:.2f} seconds!")
    
    # Evaluate
    y_pred = clf.predict(X_te)
    prec = precision_score(y_te, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_te, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_te, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_te, y_pred)
    
    print(f"\nEvaluation Results on Independent Test Data:")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    
    # Save small experiment artifact
    exp_dir = os.path.join(ROOT, "models")
    os.makedirs(exp_dir, exist_ok=True)
    import joblib, json
    model_out = os.path.join(exp_dir, "small_experiment_xgb.joblib")
    meta_out = os.path.join(exp_dir, "small_experiment_metadata.json")
    joblib.dump(clf, model_out)
    
    meta = {
        "experiment": "ntu_action_feature_experiment",
        "model_type": "xgboost.XGBClassifier",
        "dataset": "NTU RGB+D (Cross-Setup feature slice: NTU_V_CSet.npz)",
        "dataset_domain": "120 human action classes (kinematic skeleton motion representations)",
        "distinction_notice": "CRITICAL DISTINCTION: This model was trained on a 150-D mean-pooled feature slice of NTU RGB+D human action recognition data (e.g. punching, kicking, walking). It is an experimental action-feature classifier, NOT a UCF-Crime anomaly detector. NTU action classes must NEVER be conflated with real-world surveillance crime categories (Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, RoadAccidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism). Neither synthetic baselines nor NTU action experiments represent certified 100% real-world crime detection.",
        "training_time_seconds": round(fit_time, 2),
        "train_samples": len(X_tr),
        "test_samples": len(X_te),
        "feature_dimension": 150,
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": "CPU (PyTorch CPU, XGBoost CPU)",
        "production_certified": false
    }
    with open(meta_out, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nExperiment artifacts saved to: {model_out} and {meta_out}")
    print("SMALL EXPERIMENT SUCCEEDED!")

if __name__ == "__main__":
    run_small_videomae_experiment()
    run_small_training_experiment()
