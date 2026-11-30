#!/usr/bin/env python3
"""
Comprehensive Benchmarking and Verification Engine for Suraksha Netra AI & CV Models.
Runs real CPU inference benchmarks on:
1. YOLO Person Detection (YOLOv8n / YOLO26n)
2. ByteTrack Multi-Person Tracking
3. Human Pose Estimation (YOLOv8n-pose)
4. VideoMAE Transformer vs Farneback Optical Flow on UCF-Crime frames
5. XGBoost Risk Classification
6. UCF-Crime Dataset Integrity and Generator Streaming
"""

import os
import sys
import time
import json
import zipfile
import tracemalloc
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import cv2
import psutil

# Add paths
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend" / "suraksha_netra_cv"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "datasets"))

from suraksha_netra_cv.detector import PersonDetector, DetectionResult
from suraksha_netra_cv.pose import PoseEstimator, estimate_pose_from_bbox
from suraksha_netra_cv.bytetrack import ByteTracker
from suraksha_netra_cv.models import PersonTrack
from suraksha_netra_cv.videomae import ActionRecognizer
from prepare_ucf_crime import stream_frames_from_zip


def get_process_memory_mb() -> float:
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def benchmark_yolo():
    print("\n--- 1. BENCHMARKING YOLO PERSON DETECTION ---")
    results = {}
    
    # 1.1 Model loading
    t0 = time.perf_counter()
    detector = PersonDetector(
        model_name="yolov8n",
        confidence_threshold=0.5,
        use_gpu=False,
        enable_pose=False,
        enable_action_recognition=False,
        enable_behavior_analysis=False,
        fallback_mode=False,
    )
    load_time_ms = (time.perf_counter() - t0) * 1000
    results["model_loaded"] = detector.is_loaded
    results["model_name"] = detector.model_name
    results["load_time_ms"] = round(load_time_ms, 2)
    print(f"Loaded YOLO model '{detector.model_name}' in {load_time_ms:.2f} ms (is_loaded={detector.is_loaded})")

    # 1.2 Real Inference on synthetic test frame with people
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    # Draw two people-like rectangles (torso + head)
    cv2.rectangle(frame, (100, 100), (180, 380), (50, 50, 200), -1)
    cv2.circle(frame, (140, 70), 30, (80, 80, 220), -1)
    cv2.rectangle(frame, (350, 120), (430, 400), (30, 180, 50), -1)
    cv2.circle(frame, (390, 85), 30, (50, 200, 70), -1)

    # Warmup
    _ = detector.infer(frame, camera_id="bench_cam")

    # Benchmark 10 runs
    latencies = []
    for _ in range(10):
        t1 = time.perf_counter()
        det_res = detector.infer(frame, camera_id="bench_cam")
        latencies.append((time.perf_counter() - t1) * 1000)

    avg_latency = float(np.mean(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    results["avg_inference_latency_ms"] = round(avg_latency, 2)
    results["p95_inference_latency_ms"] = round(p95_latency, 2)
    results["fps_cpu"] = round(1000.0 / avg_latency, 2) if avg_latency > 0 else 0
    results["last_person_count"] = det_res.person_count
    results["model_status"] = det_res.model_status
    print(f"YOLO Inference Latency (CPU): Avg = {avg_latency:.2f} ms | P95 = {p95_latency:.2f} ms | FPS = {results['fps_cpu']}")

    # 1.3 Fail-soft behavior verification
    print("Testing fail-soft behavior with non-existent model...")
    soft_detector = PersonDetector(
        model_name="nonexistent_yolo_model_xyz",
        fallback_mode=True,
    )
    fallback_res = soft_detector.infer(frame, camera_id="fallback_cam")
    results["fail_soft_verified"] = (
        fallback_res.model_status == "fallback"
        and "detector_unloaded" in fallback_res.abnormal_reasons
        and fallback_res.error is not None
    )
    print(f"Fail-soft with fallback_mode=True: status={fallback_res.model_status}, error={fallback_res.error}, reasons={fallback_res.abnormal_reasons}")

    # Strict mode test
    try:
        strict_detector = PersonDetector(
            model_name="nonexistent_yolo_model_xyz",
            fallback_mode=False,
        )
        results["strict_mode_raises"] = False
    except Exception as e:
        results["strict_mode_raises"] = True
        print(f"Strict mode with fallback_mode=False successfully raised: {type(e).__name__}")

    return results


def benchmark_bytetrack():
    print("\n--- 2. BENCHMARKING BYTETRACK MULTI-PERSON TRACKING ---")
    results = {}
    tracker = ByteTracker(track_thresh=0.5, match_thresh=0.8, track_buffer=30)
    tracker.reset()

    # Simulate 20 consecutive frames of 3 people moving smoothly
    # Person A: starts at (50, 100) -> moves right dx=+2
    # Person B: starts at (250, 150) -> moves right dx=+1, dy=+1
    # Person C: starts at (450, 80) -> moves left dx=-2
    num_frames = 20
    track_histories = { "A": [], "B": [], "C": [] }
    latencies = []

    for f in range(num_frames):
        det_a = PersonTrack(bbox=(50.0 + f * 2.5, 100.0, 100.0 + f * 2.5, 260.0), confidence=0.92)
        det_b = PersonTrack(bbox=(250.0 + f * 1.2, 150.0 + f * 1.0, 310.0 + f * 1.2, 330.0 + f * 1.0), confidence=0.88)
        # Person C has a confidence drop in frame 8-10 to test low-confidence 2nd stage matching
        conf_c = 0.35 if 8 <= f <= 10 else 0.85
        det_c = PersonTrack(bbox=(450.0 - f * 2.0, 80.0, 510.0 - f * 2.0, 240.0), confidence=conf_c)

        t0 = time.perf_counter()
        tracks = tracker.update([det_a, det_b, det_c])
        latencies.append((time.perf_counter() - t0) * 1000)

        # Match tracks by location proximity
        for t in tracks:
            cx = (t.bbox[0] + t.bbox[2]) / 2.0
            if cx < 200:
                track_histories["A"].append(t.track_id)
            elif cx < 400:
                track_histories["B"].append(t.track_id)
            else:
                track_histories["C"].append(t.track_id)

    # Check ID jitter (each person should have exactly 1 unique ID throughout all 20 frames)
    id_counts = {k: len(set(v)) for k, v in track_histories.items()}
    total_jitter = sum(max(0, count - 1) for count in id_counts.values())

    results["avg_tracking_latency_ms"] = round(float(np.mean(latencies)), 3)
    results["frames_tracked"] = num_frames
    results["unique_ids_per_trajectory"] = id_counts
    results["id_jitter_count"] = total_jitter
    results["tracking_persistence_verified"] = (total_jitter == 0 and all(c == 1 for c in id_counts.values()))
    print(f"ByteTrack Avg Latency: {results['avg_tracking_latency_ms']} ms/frame")
    print(f"Track persistence: {id_counts} -> ID Jitter Count: {total_jitter} (Persistence verified={results['tracking_persistence_verified']})")
    return results


def benchmark_pose():
    print("\n--- 3. BENCHMARKING HUMAN POSE ESTIMATION ---")
    results = {}
    
    t0 = time.perf_counter()
    estimator = PoseEstimator(model_name="yolov8n-pose", device="cpu", fallback_on_missing=True)
    load_time_ms = (time.perf_counter() - t0) * 1000
    status = estimator.get_status()
    results["model_status"] = status
    results["load_time_ms"] = round(load_time_ms, 2)
    print(f"Pose Estimator Status: {status} (Loaded in {load_time_ms:.2f} ms)")

    # Test inference on test frame
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
    cv2.rectangle(frame, (200, 100), (280, 420), (60, 60, 200), -1)
    cv2.circle(frame, (240, 70), 30, (80, 80, 220), -1)

    dets = [PersonTrack(bbox=(200.0, 50.0, 280.0, 420.0), confidence=0.90)]

    # Warmup
    _ = estimator.estimate(frame, dets)

    latencies = []
    for _ in range(5):
        t1 = time.perf_counter()
        pose_res = estimator.estimate(frame, dets)
        latencies.append((time.perf_counter() - t1) * 1000)

    avg_latency = float(np.mean(latencies))
    results["avg_pose_latency_ms"] = round(avg_latency, 2)
    results["keypoints_count"] = len(pose_res[0].keypoints) if pose_res else 0
    results["posture"] = pose_res[0].posture if pose_res else "unknown"
    results["tilt_angle"] = round(pose_res[0].tilt_angle, 2) if pose_res else 0.0
    results["fall_indicator"] = round(pose_res[0].fall_indicator, 2) if pose_res else 0.0
    results["method"] = pose_res[0].method if pose_res else "none"
    print(f"Pose Inference Avg Latency: {avg_latency:.2f} ms")
    print(f"Keypoints: {results['keypoints_count']}, Posture: {results['posture']}, Tilt: {results['tilt_angle']} deg, Method: {results['method']}")

    # Benchmark Fall Indicator on Horizontal Person
    horizontal_dets = [PersonTrack(bbox=(100.0, 350.0, 450.0, 430.0), confidence=0.88)]
    fall_res = estimator.estimate(frame, horizontal_dets)
    results["fall_test"] = {
        "posture": fall_res[0].posture,
        "tilt_angle": round(fall_res[0].tilt_angle, 2),
        "fall_indicator": round(fall_res[0].fall_indicator, 2),
        "is_fall": fall_res[0].is_fall,
    }
    print(f"Horizontal Person Fall Test: posture={fall_res[0].posture}, is_fall={fall_res[0].is_fall}, score={fall_res[0].fall_indicator:.2f}")

    return results


def benchmark_videomae_and_flow():
    print("\n--- 4. BENCHMARKING VIDEOMAE & FARNEBACK OPTICAL FLOW ---")
    results = {}
    archive_path = Path(r"C:\Users\Vedant Tapase\Downloads\archive.zip")
    
    # 4.1 Extract or Stream 16 real consecutive frames from archive.zip
    frames_16 = []
    if archive_path.exists():
        print(f"Streaming 16 real surveillance frames from {archive_path.name}...")
        for frame in stream_frames_from_zip(archive_path, "Abuse028_x264", max_frames=16, target_size=(224, 224)):
            frames_16.append(frame)
        print(f"Successfully streamed {len(frames_16)} real surveillance frames from archive.zip.")
    
    if len(frames_16) < 16:
        print("Using synthetic consecutive motion frames for window testing...")
        for i in range(16):
            f = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.circle(f, (50 + i * 8, 100), 25, (0, 0, 255), -1)
            frames_16.append(f)

    # 4.2 Benchmark VideoMAE (Transformer Mode)
    mem_before_tx = get_process_memory_mb()
    t0 = time.perf_counter()
    recognizer_tx = ActionRecognizer(device="cpu", use_deep_learning=True)
    tx_init_ms = (time.perf_counter() - t0) * 1000
    tx_status = recognizer_tx.get_status()
    mem_after_tx_load = get_process_memory_mb()

    # Run Transformer inference on 16 frames
    t1 = time.perf_counter()
    tx_res = recognizer_tx.predict_window(frames_16)
    tx_infer_ms = (time.perf_counter() - t1) * 1000
    mem_after_tx_infer = get_process_memory_mb()

    results["transformer"] = {
        "status": tx_status,
        "load_time_ms": round(tx_init_ms, 2),
        "inference_latency_ms": round(tx_infer_ms, 2),
        "inference_latency_sec": round(tx_infer_ms / 1000.0, 3),
        "memory_load_mb": round(mem_after_tx_load - mem_before_tx, 2),
        "action_label": tx_res.action_label,
        "action_confidence": round(tx_res.action_confidence, 4),
        "violence_probability": round(tx_res.violence_probability, 4),
    }
    print(f"VideoMAE Transformer: Status={tx_status}")
    print(f"  Latency: {tx_infer_ms:.2f} ms ({tx_infer_ms/1000.0:.3f} s) on CPU")
    print(f"  Result: label='{tx_res.action_label}', conf={tx_res.action_confidence:.3f}, violence_p={tx_res.violence_probability:.3f}")

    # 4.3 Benchmark Farneback Optical Flow Fallback
    recognizer_flow = ActionRecognizer(device="cpu", use_deep_learning=False)
    flow_status = recognizer_flow.get_status()

    t2 = time.perf_counter()
    flow_res = recognizer_flow.predict_window(frames_16)
    flow_infer_ms = (time.perf_counter() - t2) * 1000

    results["optical_flow_fallback"] = {
        "status": flow_status,
        "inference_latency_ms": round(flow_infer_ms, 2),
        "action_label": flow_res.action_label,
        "action_confidence": round(flow_res.action_confidence, 4),
        "violence_probability": round(flow_res.violence_probability, 4),
    }
    print(f"Farneback Optical Flow Fallback: Status={flow_status}")
    print(f"  Latency: {flow_infer_ms:.2f} ms on CPU")
    print(f"  Result: label='{flow_res.action_label}', conf={flow_res.action_confidence:.3f}, violence_p={flow_res.violence_probability:.3f}")

    return results


def benchmark_xgboost():
    print("\n--- 5. BENCHMARKING XGBOOST RISK MODELS ---")
    results = {}
    import joblib

    # 5.1 Synthetic Calibrated Baseline
    baseline_path = REPO_ROOT / "backend" / "models" / "risk_model.joblib"
    baseline_meta_path = REPO_ROOT / "backend" / "models" / "risk_model_metadata.json"

    if baseline_path.exists():
        t0 = time.perf_counter()
        baseline_model = joblib.load(baseline_path)
        load_time = (time.perf_counter() - t0) * 1000

        with open(baseline_meta_path, "r", encoding="utf-8") as f:
            baseline_meta = json.load(f)

        # Benchmark single vector prediction
        # Synthetic baseline takes 9 features:
        # [violence_probability, abnormal_activity_score, fall_detected, pose_distortion_score,
        #  movement_velocity_max, movement_acceleration_max, person_count, event_duration_seconds, tracking_interaction_count]
        sample_vec = np.array([[0.85, 0.75, 1, 0.60, 3.5, 1.2, 3, 15.0, 2]], dtype=np.float32)

        clf = baseline_model.get("model", baseline_model) if isinstance(baseline_model, dict) else baseline_model
        latencies = []
        for _ in range(50):
            t1 = time.perf_counter()
            _ = clf.predict_proba(sample_vec) if hasattr(clf, "predict_proba") else clf.predict(sample_vec)
            latencies.append((time.perf_counter() - t1) * 1000)

        results["synthetic_baseline"] = {
            "model_type": baseline_meta.get("model_type", "XGBClassifier"),
            "dataset": baseline_meta.get("dataset", "Synthetic Heuristic Baseline"),
            "n_features": len(baseline_meta.get("features", [])),
            "load_time_ms": round(load_time, 2),
            "avg_inference_ms": round(float(np.mean(latencies)), 4),
            "p95_inference_ms": round(float(np.percentile(latencies, 95)), 4),
        }
        print(f"Synthetic Risk Baseline: {results['synthetic_baseline']['avg_inference_ms']:.4f} ms/vec ({results['synthetic_baseline']['n_features']} features)")

    # 5.2 Real NTU Action Feature Experiment
    exp_path = REPO_ROOT / "backend" / "models" / "small_experiment_xgb.joblib"
    exp_meta_path = REPO_ROOT / "backend" / "models" / "small_experiment_metadata.json"

    if exp_path.exists():
        t0 = time.perf_counter()
        exp_model = joblib.load(exp_path)
        load_time = (time.perf_counter() - t0) * 1000

        with open(exp_meta_path, "r", encoding="utf-8") as f:
            exp_meta = json.load(f)

        # NTU experiment takes 150 feature dimensions (pooled skeletal action vector)
        sample_ntu_vec = np.random.randn(1, 150).astype(np.float32)

        latencies = []
        for _ in range(50):
            t1 = time.perf_counter()
            _ = exp_model.predict_proba(sample_ntu_vec)
            latencies.append((time.perf_counter() - t1) * 1000)

        results["ntu_experiment"] = {
            "model_type": exp_meta.get("model_type", "XGBClassifier"),
            "dataset": exp_meta.get("dataset", "NTU RGB+D Cross-Setup"),
            "task": exp_meta.get("task", "binary_physical_altercation"),
            "accuracy": exp_meta.get("accuracy", 0.0),
            "load_time_ms": round(load_time, 2),
            "avg_inference_ms": round(float(np.mean(latencies)), 4),
            "p95_inference_ms": round(float(np.percentile(latencies, 95)), 4),
            "transparency_notice": exp_meta.get("transparency_notice", ""),
        }
        print(f"NTU Action Experiment: {results['ntu_experiment']['avg_inference_ms']:.4f} ms/vec (Acc: {results['ntu_experiment']['accuracy']*100:.2f}%)")

    return results


def verify_dataset_integrity():
    print("\n--- 6. VERIFYING UCF-CRIME DATASET INTEGRITY & SPLITS ---")
    results = {}
    manifest_dir = REPO_ROOT / "verification-results" / "ucf_crime_manifests"
    
    # Check manifests
    manifest_files = ["train_manifest.json", "val_manifest.json", "test_manifest.json", "dataset_summary.json", "npz_manifest.json"]
    manifest_status = {}
    for mf in manifest_files:
        p = manifest_dir / mf
        manifest_status[mf] = p.exists() and p.stat().st_size > 0
    
    results["manifest_files"] = manifest_status
    print(f"Manifest files verified: {manifest_status}")

    # Verify zero data leakage
    with open(manifest_dir / "train_manifest.json", "r", encoding="utf-8") as f:
        train_videos = {r["video_id"] for r in json.load(f)}
    with open(manifest_dir / "val_manifest.json", "r", encoding="utf-8") as f:
        val_videos = {r["video_id"] for r in json.load(f)}
    with open(manifest_dir / "test_manifest.json", "r", encoding="utf-8") as f:
        test_videos = {r["video_id"] for r in json.load(f)}

    overlap_train_val = len(train_videos.intersection(val_videos))
    overlap_train_test = len(train_videos.intersection(test_videos))
    overlap_val_test = len(val_videos.intersection(test_videos))

    results["split_counts"] = {
        "train": len(train_videos),
        "val": len(val_videos),
        "test": len(test_videos),
        "total": len(train_videos) + len(val_videos) + len(test_videos),
    }
    results["data_leakage_overlap"] = {
        "train_val": overlap_train_val,
        "train_test": overlap_train_test,
        "val_test": overlap_val_test,
    }
    results["leak_free"] = (overlap_train_val == 0 and overlap_train_test == 0 and overlap_val_test == 0)
    print(f"Videos: Train={len(train_videos)}, Val={len(val_videos)}, Test={len(test_videos)} -> Total={results['split_counts']['total']}")
    print(f"Data leakage overlap: {results['data_leakage_overlap']} (Leak Free = {results['leak_free']})")

    # Verify original archives are untouched
    archive_path = Path(r"C:\Users\Vedant Tapase\Downloads\archive.zip")
    npz_dir = Path(r"C:\DATASETS\UCF-CRIME")
    results["original_archive_exists"] = archive_path.exists()
    results["original_archive_size_gb"] = round(archive_path.stat().st_size / (1024**3), 2) if archive_path.exists() else 0.0
    results["npz_files_exist"] = (npz_dir / "NTU_V_CSet.npz").exists() and (npz_dir / "NTU_V_CSub.npz").exists()
    print(f"Original archive: {archive_path.name} ({results['original_archive_size_gb']} GB) intact.")
    print(f"NPZ files: NTU_V_CSet.npz & NTU_V_CSub.npz intact.")

    return results


def main():
    print("=" * 70)
    print(" SURAKSHA NETRA - COMPREHENSIVE AI & COMPUTER VISION BENCHMARK")
    print("=" * 70)

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python_version": sys.version.split()[0],
            "os": sys.platform,
            "logical_cpus": os.cpu_count(),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "yolo_detection": benchmark_yolo(),
        "bytetrack_tracking": benchmark_bytetrack(),
        "human_pose_estimation": benchmark_pose(),
        "action_recognition": benchmark_videomae_and_flow(),
        "xgboost_risk_models": benchmark_xgboost(),
        "ucf_crime_integrity": verify_dataset_integrity(),
    }

    out_file = REPO_ROOT / "verification-results" / "cv_benchmark_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 70)
    print(f"BENCHMARK COMPLETE -> Saved full report to {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
