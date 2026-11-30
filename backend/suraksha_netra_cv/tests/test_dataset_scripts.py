"""
Unit tests for dataset preparation scripts:
- prepare_ucf_crime.py
- prepare_ntu_cctv_fights.py
- prepare_ubnormal.py
- prepare_virat.py
"""

import unittest
import tempfile
import shutil
import json
from pathlib import Path
import cv2
import numpy as np

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "datasets"))

from prepare_ucf_crime import process_ucf_crime, parse_temporal_annotations, stream_frames_from_zip
from prepare_ntu_cctv_fights import process_ntu_cctv_fights, parse_cctv_fight_annotations
from prepare_ubnormal import process_ubnormal
from prepare_virat import process_virat, parse_virat_events


def create_dummy_video(path: Path, num_frames: int = 15, width: int = 160, height: int = 120, fps: float = 10.0):
    """Generate a small synthetic mp4 video file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.ones((height, width, 3), dtype=np.uint8) * (i * 15 % 255)
        writer.write(frame)
    writer.release()


class TestDatasetScripts(unittest.TestCase):
    """Test end-to-end dataset preparation workflows."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="suraksha_test_datasets_"))

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_ucf_crime_pipeline(self):
        raw_dir = self.temp_dir / "ucf_raw"
        out_dir = self.temp_dir / "ucf_out"

        # Create 3 dummy videos (2 Anomaly, 1 Normal)
        create_dummy_video(raw_dir / "Fighting" / "Fighting001_x264.mp4")
        create_dummy_video(raw_dir / "Robbery" / "Robbery001_x264.mp4")
        create_dummy_video(raw_dir / "Normal" / "Normal_Videos001_x264.mp4")

        # Create annotation file
        ann_file = raw_dir / "temporal_annotations.txt"
        with open(ann_file, "w", encoding="utf-8") as f:
            f.write("Fighting001_x264 Fighting 5 12\n")

        summary = process_ucf_crime(
            input_dir=raw_dir,
            output_dir=out_dir,
            annotation_file=ann_file,
            target_fps=5.0,
            val_ratio=0.2,
            test_ratio=0.2,
        )

        self.assertEqual(summary["total_videos"], 3)
        self.assertTrue((out_dir / "train_manifest.json").exists())
        self.assertTrue((out_dir / "dataset_summary.json").exists())

        with open(out_dir / "train_manifest.json", "r", encoding="utf-8") as f:
            train_data = json.load(f)
            self.assertIsInstance(train_data, list)

    def test_ucf_crime_archive_zip_pipeline(self):
        import zipfile
        out_dir = self.temp_dir / "ucf_zip_out"
        zip_path = self.temp_dir / "test_archive.zip"

        # Create a mock archive.zip with UCF-Crime folder structure
        _, png_bytes = cv2.imencode(".png", np.zeros((30, 40, 3), dtype=np.uint8))
        png_data = png_bytes.tobytes()
        with zipfile.ZipFile(zip_path, "w") as z:
            # Train Abuse video
            z.writestr("Train/Abuse/Abuse001_x264_0.png", png_data)
            z.writestr("Train/Abuse/Abuse001_x264_10.png", png_data)
            # Train Normal video
            z.writestr("Train/NormalVideos/Normal_Videos001_x264_0.png", png_data)
            z.writestr("Train/NormalVideos/Normal_Videos001_x264_10.png", png_data)
            # Test Robbery video
            z.writestr("Test/Robbery/Robbery001_x264_0.png", png_data)

        # Create dummy NPZ features in same or separate directory
        npz_dir = self.temp_dir / "npz_features"
        npz_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            npz_dir / "NTU_V_CSet.npz",
            x_train=np.zeros((10, 20, 150), dtype=np.float32),
            y_train=np.zeros((10, 120), dtype=np.float64),
            x_test=np.zeros((5, 20, 150), dtype=np.float32),
            y_test=np.zeros((5, 120), dtype=np.float64),
        )

        summary = process_ucf_crime(
            input_dir=zip_path,
            output_dir=out_dir,
            npz_dir=npz_dir,
            val_ratio=0.5,
        )

        self.assertEqual(summary["total_videos"], 3)
        self.assertEqual(summary["total_frames"], 5)
        self.assertEqual(summary["source_type"], "archive_zip")
        self.assertIn("NTU_V_CSet.npz", summary["npz_features"])

        # Check manifest files exist
        self.assertTrue((out_dir / "train_manifest.json").exists())
        self.assertTrue((out_dir / "val_manifest.json").exists())
        self.assertTrue((out_dir / "test_manifest.json").exists())
        self.assertTrue((out_dir / "dataset_summary.json").exists())
        self.assertTrue((out_dir / "npz_manifest.json").exists())

        # Verify zero leakage: video IDs in train, val, and test are mutually exclusive
        with open(out_dir / "train_manifest.json") as f:
            train_ids = {r["video_id"] for r in json.load(f)}
        with open(out_dir / "val_manifest.json") as f:
            val_ids = {r["video_id"] for r in json.load(f)}
        with open(out_dir / "test_manifest.json") as f:
            test_ids = {r["video_id"] for r in json.load(f)}

        self.assertEqual(len(train_ids.intersection(val_ids)), 0)
        self.assertEqual(len(train_ids.intersection(test_ids)), 0)
        self.assertEqual(len(val_ids.intersection(test_ids)), 0)

        # Test stream_frames_from_zip generator without writing to disk
        streamed = list(stream_frames_from_zip(zip_path, "Abuse001_x264", max_frames=2))
        self.assertEqual(len(streamed), 2)
        self.assertEqual(streamed[0].shape, (30, 40, 3))

    def test_ucf_crime_extracted_frames_pipeline(self):
        frames_dir = self.temp_dir / "extracted_ucf"
        out_dir = self.temp_dir / "ucf_extracted_out"

        # Create dummy extracted frame structure: Train/Fighting/Fighting002_x264_0.png
        p1 = frames_dir / "Train" / "Fighting" / "Fighting002_x264_0.png"
        p2 = frames_dir / "Train" / "Fighting" / "Fighting002_x264_10.png"
        p3 = frames_dir / "Test" / "NormalVideos" / "Normal002_x264_0.png"
        for p in [p1, p2, p3]:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as f:
                f.write(b"dummy")

        summary = process_ucf_crime(
            input_dir=frames_dir,
            output_dir=out_dir,
        )

        self.assertEqual(summary["total_videos"], 2)
        self.assertEqual(summary["total_frames"], 3)
        self.assertEqual(summary["source_type"], "extracted_frames")
        self.assertTrue((out_dir / "train_manifest.json").exists())

    def test_ntu_cctv_fights_pipeline(self):
        raw_dir = self.temp_dir / "cctv_raw"
        out_dir = self.temp_dir / "cctv_out"

        create_dummy_video(raw_dir / "cam01_fight_01.mp4")
        create_dummy_video(raw_dir / "cam02_normal_01.mp4")

        ann_file = raw_dir / "fight_intervals.csv"
        with open(ann_file, "w", encoding="utf-8") as f:
            f.write("video_name,start_sec,end_sec\n")
            f.write("cam01_fight_01,0.5,1.5\n")

        summary = process_ntu_cctv_fights(
            input_dir=raw_dir,
            output_dir=out_dir,
            annotation_file=ann_file,
            target_fps=5.0,
        )

        self.assertEqual(summary["total_videos"], 2)
        self.assertEqual(summary["fights_count"], 1)
        self.assertTrue((out_dir / "train_manifest.json").exists())

    def test_ubnormal_pipeline(self):
        raw_dir = self.temp_dir / "ubnormal_raw"
        out_dir = self.temp_dir / "ubnormal_out"

        create_dummy_video(raw_dir / "Scene1_running_01.mp4")
        create_dummy_video(raw_dir / "Scene2_normal_01.mp4")

        summary = process_ubnormal(
            input_dir=raw_dir,
            output_dir=out_dir,
            target_fps=5.0,
        )

        self.assertEqual(summary["total_videos"], 2)
        self.assertEqual(summary["total_scenes"], 2)
        self.assertTrue((out_dir / "train_manifest.json").exists())

    def test_virat_pipeline(self):
        raw_dir = self.temp_dir / "virat_raw"
        out_dir = self.temp_dir / "virat_out"

        create_dummy_video(raw_dir / "VIRAT_S_000100.mp4")
        create_dummy_video(raw_dir / "VIRAT_S_000200.mp4")

        # Create dummy event file
        ann_dir = raw_dir / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        with open(ann_dir / "VIRAT_S_000100.viratdata.events.txt", "w", encoding="utf-8") as f:
            f.write("1 10 30 0 10 10 10 20 20\n")

        summary = process_virat(
            input_dir=raw_dir,
            output_dir=out_dir,
            annotation_dir=ann_dir,
            target_fps=5.0,
        )

        self.assertEqual(summary["total_videos"], 2)
        self.assertEqual(summary["total_scenes"], 2)
        self.assertTrue((out_dir / "train_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
